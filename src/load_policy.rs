//! Checkpoint load policy shared by the prompt, batch and server entry points.
//!
//! One resolver turns the checkpoint, the caller's explicit choices and the environment into
//! the loader (long indexed NAX prefill, MTP head), the default Metal wired budget and the
//! default MLX buffer-cache limit. Every entry point keeps its explicit flags; the policy only
//! fills what the caller left open.

use std::{
    ffi::{OsStr, OsString},
    fs::File,
    io::BufReader,
    path::Path,
    time::Duration,
};

use serde_json::Value;

use crate::{
    precision::{ModelKind, PrecisionMode},
    text::{TextError, TextModel},
};

const GIB: u64 = 1 << 30;
/// Host memory kept free on top of a wired budget.
const HOST_RESERVE_BYTES: u64 = 16 * GIB;
/// MLX buffer-cache limit for GLM-5.3.
pub const GLM_CACHE_LIMIT_BYTES: u64 = 2 * GIB;
/// MLX buffer-cache limit for the other text families outside the Flash batch pool.
pub const TEXT_CACHE_LIMIT_BYTES: u64 = 4 * GIB;
/// Wired budgets (GiB, best first) for GLM with its NextN head loaded.
pub const GLM_NEXTN_WIRED_GIB: &[u64] = &[192, 188, 184];
/// Wired budgets (GiB, best first) for GLM without NextN.
pub const GLM_WIRED_GIB: &[u64] = &[188, 184];
/// Wired budgets (GiB, best first) for Flash-Next.
pub const FLASH_NEXT_WIRED_GIB: &[u64] = &[188, 184, 176];

/// What the checkpoint directory declares.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Checkpoint {
    /// `model_type == "glm5_next"`.
    pub glm: bool,
    /// `model_type == "qwen4_exp"`.
    pub flash_next: bool,
    /// GLM with the NextN (`layers.45.eh_proj`) head in its weight index.
    pub glm_nextn: bool,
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
        let model_type = read("config.json").and_then(|config| config["model_type"].as_str().map(str::to_owned));
        let glm = model_type.as_deref() == Some("glm5_next");
        let glm_nextn = glm
            && read("model.safetensors.index.json").is_some_and(|index| {
                [
                    "model.language_model.layers.45.eh_proj.weight",
                    "language_model.model.layers.45.eh_proj.weight",
                    "model.layers.45.eh_proj.weight",
                ]
                .iter()
                .any(|name| index["weight_map"].get(*name).is_some_and(Value::is_string))
            });
        Self { glm, flash_next: model_type.as_deref() == Some("qwen4_exp"), glm_nextn }
    }

    pub fn from_gguf(checkpoint: &crate::gguf::Checkpoint) -> Self {
        let glm = checkpoint.is_glm();
        Self {
            glm,
            flash_next: checkpoint.is_flash_next(),
            glm_nextn: glm && checkpoint.has_mtp(),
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
    /// `VESPERFORGE_GLM_SPARSE_NAX`.
    pub glm_sparse_nax: Option<OsString>,
    /// `VESPERFORGE_GLM_PREFILL_CHUNK` (UTF-8 only, as the GLM loader reads it).
    pub glm_prefill_chunk: Option<String>,
    /// `VESPERFORGE_CANDIDATE_PLAN` is set.
    pub candidate_plan: bool,
}

impl EnvKnobs {
    pub fn from_env() -> Self {
        Self {
            mtp: std::env::var_os("VESPERFORGE_MTP"),
            flash_mtp: std::env::var_os("VESPERFORGE_FLASH_MTP"),
            glm_mtp: std::env::var_os("VESPERFORGE_GLM_MTP"),
            glm_sparse_nax: std::env::var_os("VESPERFORGE_GLM_SPARSE_NAX"),
            glm_prefill_chunk: std::env::var("VESPERFORGE_GLM_PREFILL_CHUNK").ok(),
            candidate_plan: std::env::var_os("VESPERFORGE_CANDIDATE_PLAN").is_some(),
        }
    }

    fn mtp_disabled(&self) -> bool {
        self.mtp.as_deref() == Some(OsStr::new("0"))
    }

    /// Long indexed NAX prefill needs a GLM prefill chunk of 1024 or 2048 (the default).
    fn sparse_nax_chunk(&self) -> bool {
        self.glm_prefill_chunk.as_deref().is_none_or(|v| v == "1024" || v == "2048")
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
    /// `--mtp` (or `--mtp-probe` / `VESPERFORGE_MTP` for a prompt run).
    pub mtp: bool,
    /// `--glm-sparse-nax`.
    pub glm_sparse_nax: bool,
    /// A token-comparison harness is attached (batch only): no opportunistic defaults.
    pub comparison: bool,
}

impl LoadPolicyInput {
    /// Server load policy for `precision`.
    pub fn serve_with_precision(precision: PrecisionMode) -> Self {
        Self {
            entry: Entry::Serve,
            precision,
            mtp: false,
            glm_sparse_nax: false,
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
    /// GLM with long indexed NAX prefill, optionally with its NextN head.
    GlmSparseNax { mtp: bool },
    /// The checkpoint's MTP head is required.
    Mtp,
    /// Load the MTP head whenever the checkpoint ships one (batch only).
    AutoMtp { dense: bool, flash: bool },
    Plain,
}

impl ModelLoad {
    /// Load for a batch run with `streams` slots. `before_weights` sets the allocator.
    pub fn load_batch(
        self,
        path: &Path,
        streams: usize,
        before_weights: impl FnOnce(bool) -> std::io::Result<()>,
    ) -> Result<TextModel, TextError> {
        match self {
            Self::GlmSparseNax { mtp: true } => TextModel::load_glm_sparse_nax_mtp_with(path, before_weights),
            Self::GlmSparseNax { mtp: false } => TextModel::load_glm_sparse_nax_with(path, before_weights),
            Self::Mtp => TextModel::load_batch_streams_mtp(path, streams, before_weights),
            Self::AutoMtp { dense, flash } => {
                TextModel::load_batch_streams_auto_mtp_with(path, streams, dense, flash, before_weights)
            }
            Self::Plain => TextModel::load_batch_streams_with(path, streams, before_weights),
        }
    }

    /// Load for one session at a time (prompt runs and the server).
    pub fn load_single(self, path: &Path) -> Result<TextModel, TextError> {
        match self {
            Self::GlmSparseNax { mtp: true } => TextModel::load_glm_sparse_nax_mtp(path),
            Self::GlmSparseNax { mtp: false } => TextModel::load_glm_sparse_nax(path),
            Self::Mtp => TextModel::load_mtp(path),
            Self::AutoMtp { .. } | Self::Plain => TextModel::load(path),
        }
    }

    /// The next weaker loader to try when this one fails: drop the head, then the NAX route.
    pub fn degrade(self) -> Option<Self> {
        match self {
            Self::GlmSparseNax { mtp: true } => Some(Self::GlmSparseNax { mtp: false }),
            Self::GlmSparseNax { mtp: false } | Self::Mtp | Self::AutoMtp { .. } => Some(Self::Plain),
            Self::Plain => None,
        }
    }

    /// [`Self::load_single`], degrading step by step until a loader succeeds.
    pub fn load_single_with_fallback(self, path: &Path) -> Result<(Self, TextModel), TextError> {
        let mut load = self;
        loop {
            match load.load_single(path) {
                Ok(model) => return Ok((load, model)),
                Err(error) => match load.degrade() {
                    Some(next) => {
                        eprintln!("vesperforge: {load:?} load failed ({error}); trying {next:?}");
                        load = next;
                    }
                    None => return Err(error),
                },
            }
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
    /// GLM long indexed NAX prefill.
    pub glm_sparse_nax: bool,
    pub load: ModelLoad,
    /// Default Metal wired budgets in GiB, best first (empty: leave the limit alone).
    pub wired_candidates_gib: &'static [u64],
    /// Default MLX buffer-cache limit (`None`: leave the limit alone). Batch Flash runs may
    /// still switch to their phase-aware prefill/decode pool.
    pub cache_limit_bytes: Option<u64>,
}

pub fn resolve(input: &LoadPolicyInput, checkpoint: &Checkpoint, env: &EnvKnobs) -> ResolvedLoadPolicy {
    let auto = input.precision == PrecisionMode::Auto && !env.candidate_plan;
    let (defaults, auto_mtp, flash_mtp, glm_mtp, load_mtp) = match input.entry {
        Entry::Batch { streams } => {
            let auto_mtp = auto && !input.comparison && !env.mtp_disabled();
            let lanes = (1..=4).contains(&streams);
            let flash_mtp = switch(env.flash_mtp.as_deref()).unwrap_or(auto_mtp && lanes);
            let glm_mtp = switch(env.glm_mtp.as_deref())
                .unwrap_or_else(|| auto_mtp && lanes && checkpoint.glm_nextn);
            (auto_mtp, auto_mtp, flash_mtp, glm_mtp, input.mtp || glm_mtp)
        }
        // A prompt run loads the head only when asked (`--mtp`, `--mtp-probe`, `VESPERFORGE_MTP`).
        Entry::Prompt => (auto, false, false, input.mtp && checkpoint.glm, input.mtp),
        // The server always tries the head; GLM only when NextN ships and is not switched off.
        Entry::Serve => {
            let glm_mtp = checkpoint.glm
                && switch(env.glm_mtp.as_deref())
                    .unwrap_or_else(|| checkpoint.glm_nextn && !env.mtp_disabled());
            (auto, false, false, glm_mtp, !checkpoint.glm || glm_mtp)
        }
    };
    let glm_sparse_nax = switch(env.glm_sparse_nax.as_deref())
        .unwrap_or_else(|| input.glm_sparse_nax || (checkpoint.glm && defaults && env.sparse_nax_chunk()));
    let load = if glm_sparse_nax {
        ModelLoad::GlmSparseNax { mtp: load_mtp }
    } else if load_mtp {
        ModelLoad::Mtp
    } else if auto_mtp || flash_mtp {
        ModelLoad::AutoMtp { dense: auto_mtp, flash: flash_mtp }
    } else {
        ModelLoad::Plain
    };
    // Batch runs always size the wired pool; prompt runs under `auto`; the server when its
    // configuration leaves the limit open (the caller decides that).
    let wired_defaults = matches!(input.entry, Entry::Batch { .. } | Entry::Serve) || defaults;
    let wired_candidates_gib: &'static [u64] = if !wired_defaults {
        &[]
    } else if checkpoint.glm && load_mtp && checkpoint.glm_nextn {
        GLM_NEXTN_WIRED_GIB
    } else if checkpoint.glm {
        GLM_WIRED_GIB
    } else if checkpoint.flash_next {
        FLASH_NEXT_WIRED_GIB
    } else {
        &[]
    };
    let family_cache = if checkpoint.glm { GLM_CACHE_LIMIT_BYTES } else { TEXT_CACHE_LIMIT_BYTES };
    let cache_limit_bytes = match input.entry {
        Entry::Batch { .. } | Entry::Serve => Some(family_cache),
        // Prompt runs keep the MLX default outside GLM.
        Entry::Prompt => (defaults && checkpoint.glm).then_some(GLM_CACHE_LIMIT_BYTES),
    };
    ResolvedLoadPolicy {
        auto_mtp,
        flash_mtp,
        glm_mtp,
        glm_sparse_nax,
        load,
        wired_candidates_gib,
        cache_limit_bytes,
    }
}

/// Auto lanes of a Qwen3.8-27B model with its MTP head run the exact plan so they verify
/// MTP pairs losslessly. `--precision fast` and a candidate plan keep their plan.
pub fn prefers_lossless_mtp(kind: ModelKind, mtp_loaded: bool, mode: PrecisionMode, candidate_plan: bool) -> bool {
    kind == ModelKind::Qwen27 && mtp_loaded && mode == PrecisionMode::Auto && !candidate_plan
}

/// Whether Metal admits a wired budget of `requested` bytes, given
/// `[recommended, reclaimable, pressure, iogpu override]` from
/// [`crate::bench_memory::wired_limits`]: below Metal's recommended working set and the
/// system override, normal pressure, and the budget plus a 16 GiB reserve reclaimable.
pub fn wired_admits(requested: u64, limits: [u64; 4]) -> bool {
    let [recommended, reclaimable, pressure, wired_override] = limits;
    requested < recommended
        && (wired_override == 0 || requested < wired_override)
        && pressure == 1
        && requested.saturating_add(HOST_RESERVE_BYTES) <= reclaimable
}

/// The first candidate (GiB) that covers the checkpoint and that Metal admits, in bytes.
pub fn select_wired_bytes(candidates_gib: &[u64], limits: [u64; 4], checkpoint_bytes: u64) -> Option<u64> {
    candidates_gib
        .iter()
        .filter_map(|gib| gib.checked_mul(GIB))
        .find(|&requested| checkpoint_bytes <= requested && wired_admits(requested, limits))
}

/// Default wired budget for `path` in bytes, or `None` when no candidate fits this host.
/// Filters against Metal/system static caps first so smaller hosts return immediately, then
/// waits up to 30 s for the GPU driver to unpin a previous large process's pool.
pub fn default_wired_for_checkpoint(
    path: &Path,
    candidates_gib: &[u64],
) -> Result<Option<(u64, u64)>, TextError> {
    let Some(mut limits) = crate::bench_memory::wired_limits() else {
        return Ok(None);
    };
    let top = candidates_gib
        .iter()
        .filter_map(|gib| gib.checked_mul(GIB))
        .find(|&req| req < limits[0] && (limits[3] == 0 || req < limits[3]));
    let Some(top) = top else {
        return Ok(None);
    };
    let top_needed = top.saturating_add(HOST_RESERVE_BYTES);
    for _ in 0..120 {
        if limits[1] >= top_needed && limits[2] == 1 {
            break;
        }
        std::thread::sleep(Duration::from_millis(250));
        if let Some(updated) = crate::bench_memory::wired_limits() {
            limits = updated;
        }
    }
    let checkpoint = if crate::gguf::is_gguf(path) {
        let checkpoint = crate::gguf::Checkpoint::open(path)?;
        checkpoint.file_bytes()?.max(checkpoint.resident_bytes())
    } else {
        crate::text::indexed_checkpoint_bytes(path)?
    };
    Ok(select_wired_bytes(candidates_gib, limits, checkpoint).map(|req| (req, checkpoint)))
}

/// Default wired budget for `path` in bytes, or `None` when no candidate fits this host.
pub fn default_wired_bytes(path: &Path, candidates_gib: &[u64]) -> Option<u64> {
    default_wired_for_checkpoint(path, candidates_gib)
        .ok()
        .flatten()
        .map(|(requested, _)| requested)
}

unsafe extern "C" {
    fn vf_bench_exchange_cache_limit(bytes: u64, previous: *mut u64) -> bool;
}

/// Set the MLX buffer-cache limit and return the previous one.
pub fn exchange_cache_limit(bytes: u64) -> Result<u64, TextError> {
    let mut previous = 0;
    if unsafe { vf_bench_exchange_cache_limit(bytes, &mut previous) } {
        Ok(previous)
    } else {
        Err(TextError("MLX rejected the buffer-cache limit".into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GLM: Checkpoint = Checkpoint { glm: true, flash_next: false, glm_nextn: true };
    const GLM_NO_NEXTN: Checkpoint = Checkpoint { glm: true, flash_next: false, glm_nextn: false };
    const FLASH: Checkpoint = Checkpoint { glm: false, flash_next: true, glm_nextn: false };
    const DENSE: Checkpoint = Checkpoint { glm: false, flash_next: false, glm_nextn: false };

    fn input(entry: Entry) -> LoadPolicyInput {
        LoadPolicyInput { entry, precision: PrecisionMode::Auto, mtp: false, glm_sparse_nax: false, comparison: false }
    }

    fn os(value: &str) -> Option<OsString> {
        Some(value.into())
    }

    #[test]
    fn checkpoint_probe_reads_model_type_and_nextn_index() {
        let dir = std::env::temp_dir().join(format!("vf-load-policy-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(Checkpoint::probe(&dir), Checkpoint::default());
        std::fs::write(dir.join("config.json"), r#"{"model_type":"glm5_next"}"#).unwrap();
        assert_eq!(Checkpoint::probe(&dir), GLM_NO_NEXTN);
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"model.layers.45.eh_proj.weight":"a.safetensors"}}"#,
        )
        .unwrap();
        assert_eq!(Checkpoint::probe(&dir), GLM);
        std::fs::write(dir.join("config.json"), r#"{"model_type":"qwen4_exp"}"#).unwrap();
        assert_eq!(Checkpoint::probe(&dir), FLASH);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn batch_defaults_keep_flags_and_env_precedence() {
        let env = EnvKnobs::default();
        let quad = input(Entry::Batch { streams: 4 });
        // GLM auto: NAX prefill and NextN MTP for one to four streams.
        let glm = resolve(&quad, &GLM, &env);
        assert!(glm.auto_mtp && glm.glm_mtp && glm.glm_sparse_nax);
        assert_eq!(glm.load, ModelLoad::GlmSparseNax { mtp: true });
        assert_eq!(glm.wired_candidates_gib, GLM_NEXTN_WIRED_GIB);
        assert_eq!(glm.cache_limit_bytes, Some(GLM_CACHE_LIMIT_BYTES));
        let single = resolve(&input(Entry::Batch { streams: 1 }), &GLM, &env);
        assert!(single.glm_mtp);
        // No NextN head: NAX without MTP and the smaller wired list.
        let plain = resolve(&quad, &GLM_NO_NEXTN, &env);
        assert!(!plain.glm_mtp && plain.glm_sparse_nax);
        assert_eq!(plain.load, ModelLoad::GlmSparseNax { mtp: false });
        assert_eq!(plain.wired_candidates_gib, GLM_WIRED_GIB);
        // Exact precision, a comparison harness or a candidate plan turn the defaults off;
        // the wired budget stays.
        for (precision, comparison, candidate_plan) in
            [(PrecisionMode::Exact, false, false), (PrecisionMode::Auto, true, false), (PrecisionMode::Auto, false, true)]
        {
            let env = EnvKnobs { candidate_plan, ..EnvKnobs::default() };
            let off = resolve(&LoadPolicyInput { precision, comparison, ..quad }, &GLM, &env);
            assert!(!off.auto_mtp && !off.glm_mtp && !off.glm_sparse_nax && !off.flash_mtp);
            assert_eq!(off.load, ModelLoad::Plain);
            assert_eq!(off.wired_candidates_gib, GLM_WIRED_GIB);
        }
        // Explicit flags still apply under exact.
        let explicit = resolve(
            &LoadPolicyInput { precision: PrecisionMode::Exact, mtp: true, glm_sparse_nax: true, ..quad },
            &GLM,
            &env,
        );
        assert_eq!(explicit.load, ModelLoad::GlmSparseNax { mtp: true });
        assert_eq!(explicit.wired_candidates_gib, GLM_NEXTN_WIRED_GIB);
        // Environment switches win over defaults.
        let env_off = EnvKnobs { glm_mtp: os("0"), glm_sparse_nax: os("0"), ..EnvKnobs::default() };
        assert_eq!(resolve(&quad, &GLM, &env_off).load, ModelLoad::AutoMtp { dense: true, flash: true });
        let mtp_off = EnvKnobs { mtp: os("0"), ..EnvKnobs::default() };
        assert_eq!(resolve(&quad, &GLM, &mtp_off).load, ModelLoad::Plain);
        let chunk = EnvKnobs { glm_prefill_chunk: Some("512".into()), ..EnvKnobs::default() };
        assert_eq!(resolve(&quad, &GLM, &chunk).load, ModelLoad::Mtp);
        let chunk = EnvKnobs { glm_prefill_chunk: Some("1024".into()), ..EnvKnobs::default() };
        assert!(resolve(&quad, &GLM, &chunk).glm_sparse_nax);
        let forced = EnvKnobs { glm_mtp: os("1"), ..EnvKnobs::default() };
        assert_eq!(resolve(&quad, &DENSE, &forced).load, ModelLoad::Mtp);
    }

    #[test]
    fn batch_flash_and_dense_load_their_heads_opportunistically() {
        let env = EnvKnobs::default();
        for streams in [1, 2, 4] {
            let flash = resolve(&input(Entry::Batch { streams }), &FLASH, &env);
            assert_eq!(flash.load, ModelLoad::AutoMtp { dense: true, flash: true });
            assert_eq!(flash.wired_candidates_gib, FLASH_NEXT_WIRED_GIB);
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
        assert!(dense.wired_candidates_gib.is_empty());
        assert_eq!(resolve(&LoadPolicyInput { mtp: true, ..exact }, &DENSE, &env).load, ModelLoad::Mtp);
    }

    #[test]
    fn prompt_defaults_apply_under_auto_only() {
        let env = EnvKnobs::default();
        let auto = resolve(&input(Entry::Prompt), &GLM, &env);
        assert_eq!(auto.load, ModelLoad::GlmSparseNax { mtp: false });
        assert_eq!(auto.wired_candidates_gib, GLM_WIRED_GIB);
        assert_eq!(auto.cache_limit_bytes, Some(GLM_CACHE_LIMIT_BYTES));
        let draft = resolve(&LoadPolicyInput { mtp: true, ..input(Entry::Prompt) }, &GLM, &env);
        assert_eq!(draft.load, ModelLoad::GlmSparseNax { mtp: true });
        assert_eq!(draft.wired_candidates_gib, GLM_NEXTN_WIRED_GIB);
        let exact = resolve(&LoadPolicyInput { precision: PrecisionMode::Exact, ..input(Entry::Prompt) }, &GLM, &env);
        assert_eq!(exact.load, ModelLoad::Plain);
        assert!(exact.wired_candidates_gib.is_empty());
        assert_eq!(exact.cache_limit_bytes, None);
        let exact_nax = LoadPolicyInput { precision: PrecisionMode::Exact, glm_sparse_nax: true, ..input(Entry::Prompt) };
        assert_eq!(resolve(&exact_nax, &GLM, &env).load, ModelLoad::GlmSparseNax { mtp: false });
        // Other families keep their prompt loaders and the MLX cache default.
        let flash = resolve(&input(Entry::Prompt), &FLASH, &env);
        assert_eq!(flash.load, ModelLoad::Plain);
        assert_eq!(flash.cache_limit_bytes, None);
        assert_eq!(flash.wired_candidates_gib, FLASH_NEXT_WIRED_GIB);
        let mtp = resolve(&LoadPolicyInput { mtp: true, ..input(Entry::Prompt) }, &DENSE, &env);
        assert_eq!(mtp.load, ModelLoad::Mtp);
    }

    #[test]
    fn serve_defaults_follow_the_checkpoint() {
        let env = EnvKnobs::default();
        let glm = resolve(&LoadPolicyInput::serve(), &GLM, &env);
        assert_eq!(glm.load, ModelLoad::GlmSparseNax { mtp: true });
        assert_eq!(glm.wired_candidates_gib, GLM_NEXTN_WIRED_GIB);
        assert_eq!(glm.cache_limit_bytes, Some(GLM_CACHE_LIMIT_BYTES));
        let no_head = resolve(&LoadPolicyInput::serve(), &GLM_NO_NEXTN, &env);
        assert_eq!(no_head.load, ModelLoad::GlmSparseNax { mtp: false });
        let off = EnvKnobs { glm_mtp: os("0"), glm_sparse_nax: os("0"), ..EnvKnobs::default() };
        assert_eq!(resolve(&LoadPolicyInput::serve(), &GLM, &off).load, ModelLoad::Plain);
        let flash = resolve(&LoadPolicyInput::serve(), &FLASH, &env);
        assert_eq!(flash.load, ModelLoad::Mtp);
        assert_eq!(flash.cache_limit_bytes, Some(TEXT_CACHE_LIMIT_BYTES));
        assert_eq!(flash.wired_candidates_gib, FLASH_NEXT_WIRED_GIB);
        let dense = resolve(&LoadPolicyInput::serve(), &DENSE, &env);
        assert_eq!(dense.load, ModelLoad::Mtp);
        assert!(dense.wired_candidates_gib.is_empty());
    }

    #[test]
    fn loaders_degrade_to_plain() {
        assert_eq!(ModelLoad::GlmSparseNax { mtp: true }.degrade(), Some(ModelLoad::GlmSparseNax { mtp: false }));
        assert_eq!(ModelLoad::GlmSparseNax { mtp: false }.degrade(), Some(ModelLoad::Plain));
        assert_eq!(ModelLoad::Mtp.degrade(), Some(ModelLoad::Plain));
        assert_eq!(ModelLoad::Plain.degrade(), None);
    }

    #[test]
    fn qwen_auto_lanes_with_a_head_prefer_the_exact_plan() {
        assert!(prefers_lossless_mtp(ModelKind::Qwen27, true, PrecisionMode::Auto, false));
        assert!(!prefers_lossless_mtp(ModelKind::Qwen27, false, PrecisionMode::Auto, false));
        assert!(!prefers_lossless_mtp(ModelKind::Qwen27, true, PrecisionMode::Fast, false));
        assert!(!prefers_lossless_mtp(ModelKind::Qwen27, true, PrecisionMode::Auto, true));
        assert!(!prefers_lossless_mtp(ModelKind::FlashNext, true, PrecisionMode::Auto, false));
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
}
