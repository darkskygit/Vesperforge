//! In-process Qwen text inference with MLX.

use std::{
    collections::BTreeMap,
    os::fd::AsRawFd,
    env,
    ffi::{CString, OsStr, c_char, c_int, c_void},
    fmt, fs,
    os::unix::ffi::OsStrExt,
    path::{Component, Path, PathBuf},
    num::NonZeroU64,
    ptr::NonNull,
};

use serde::{Deserialize, Serialize};

#[path = "bailing_runtime.rs"]
mod bailing_runtime;
#[path = "ernie55_runtime.rs"]
mod ernie55_runtime;
#[path = "nemochonk_runtime.rs"]
mod nemochonk_runtime;
#[path = "inkling2_runtime.rs"]
mod inkling2_runtime;

use crate::{
    context_store::{BlockKey, segment::CELL_BYTES},
    deepseek41_engram::DeepSeek41EngramHasher,
    deepseek41_loader::{DeepSeek41Config, DeepSeek41Manifest, EngramFormat, PinnedShard, RowTableReader},
    engram_stream::{self, EmbedEncoding, EngramStreamEngine, GlmStreamEmbed, StreamEmbed, StreamGuard, StreamMode},
    gguf,
    glm_embed, load_policy,
    mapped_safetensors::{Entry as StEntry, Header as StHeader},
    oqh,
    ple,
    quant_config::{QuantSpec, Quantization},
    quant_convert, reclaim_telemetry,
    session_cache::{
        CacheScope, PagedFaultContext, PinnedSource, drop_snapshot_context, fault_snapshot_cells,
    },
    precision::{KernelRouting, ModelKind, Plan, PrecisionMode, VfHealth},
    protocol::SamplingSpec,
    sampling::{FLAG_MASK, FLAG_SEEN, SampleParams},
    scheduler::MAX_PREFILL_LANES,
    vision::ImageEmbedding,
};
use std::sync::{Arc, atomic::{AtomicBool, AtomicU64, Ordering}};

/// An incremental weight load driven from the thread that owns the device.
pub struct TextModelLoader<'a> {
    load: std::pin::Pin<Box<dyn std::future::Future<Output = Result<TextModel, TextError>> + 'a>>,
}

thread_local! {
    // Collect bytes only while this thread polls a cooperative text load.
    static LOAD_STEP_BYTES: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
    static LOAD_WAITING_IO: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static LOAD_IO_WAKE: std::cell::RefCell<Option<Arc<dyn Fn() + Send + Sync>>> =
        const { std::cell::RefCell::new(None) };
}

pub(crate) fn record_loaded_bytes(bytes: u64) {
    LOAD_STEP_BYTES.with(|step| {
        if let Some(previous) = step.get() {
            step.set(Some(previous.saturating_add(bytes)));
        }
    });
}

/// Poll a text load and report whether it is waiting on a background digest.
pub fn poll_load_io<T>(poll: impl FnOnce() -> std::task::Poll<T>) -> (std::task::Poll<T>, bool) {
    struct Restore(Option<bool>);

    impl Drop for Restore {
        fn drop(&mut self) {
            LOAD_WAITING_IO.set(self.0);
        }
    }

    let _restore = Restore(LOAD_WAITING_IO.replace(Some(false)));
    let result = poll();
    (result, LOAD_WAITING_IO.get() == Some(true))
}

/// Poll a cooperative load with an optional wakeup callback fired when a
/// background digest worker exits, and report whether it is waiting on IO.
pub fn poll_load_io_with_wake<T>(
    wake: Option<Arc<dyn Fn() + Send + Sync>>,
    poll: impl FnOnce() -> std::task::Poll<T>,
) -> (std::task::Poll<T>, bool) {
    struct RestoreWake(Option<Arc<dyn Fn() + Send + Sync>>);

    impl Drop for RestoreWake {
        fn drop(&mut self) {
            LOAD_IO_WAKE.with(|slot| *slot.borrow_mut() = self.0.take());
        }
    }

    let _restore_wake = RestoreWake(LOAD_IO_WAKE.with(|slot| {
        std::mem::replace(&mut *slot.borrow_mut(), wake)
    }));
    poll_load_io(poll)
}

impl<'a> TextModelLoader<'a> {
    fn new(load: impl std::future::Future<Output = Result<TextModel, TextError>> + 'a) -> Self {
        Self { load: Box::pin(load) }
    }

    #[cfg(test)]
    pub(crate) fn new_for_test(
        load: impl std::future::Future<Output = Result<TextModel, TextError>> + 'a,
    ) -> Self {
        Self::new(load)
    }

    /// Complete a synchronous load on the device owner.
    pub fn finish(self) -> Result<TextModel, TextError> {
        finish_steps(self.load)
    }

    /// Poll one unit of work. Pending means the caller can run other device work now.
    pub fn step(&mut self) -> std::task::Poll<Result<TextModel, TextError>> {
        self.step_with_progress().0
    }

    /// Poll once and return the bytes materialized in that step.
    pub fn step_with_progress(&mut self) -> (std::task::Poll<Result<TextModel, TextError>>, u64) {
        struct Restore(Option<u64>);

        impl Drop for Restore {
            fn drop(&mut self) {
                LOAD_STEP_BYTES.set(self.0);
            }
        }

        let _restore = Restore(LOAD_STEP_BYTES.replace(Some(0)));
        let result = self.load
            .as_mut()
            .poll(&mut std::task::Context::from_waker(std::task::Waker::noop()));
        (result, LOAD_STEP_BYTES.get().unwrap_or_default())
    }
}

pub(crate) fn finish_steps<T>(load: impl std::future::Future<Output = T>) -> T {
    let mut load = std::pin::pin!(load);
    let mut context = std::task::Context::from_waker(std::task::Waker::noop());
    loop {
        if let std::task::Poll::Ready(result) = load.as_mut().poll(&mut context) {
            return result;
        }
    }
}

pub(crate) async fn yield_load_step() {
    let mut yielded = false;
    std::future::poll_fn(|_| {
        if std::mem::replace(&mut yielded, true) {
            std::task::Poll::Ready(())
        } else {
            std::task::Poll::Pending
        }
    })
    .await;
}

/// Bounded MLX buffer-cache ceiling held while loading non-GLM text checkpoints.
const NON_GLM_LOAD_CACHE_CEILING_BYTES: u64 = 512 << 20;

fn non_glm_load_cache_lease<B: crate::governor::LimitBackend>(
    arbiter: &crate::governor::WiredLimitArbiter<B>,
    glm: bool,
) -> Result<Option<crate::governor::WiredLease<'_, B>>, TextError> {
    if glm {
        return Ok(None);
    }
    arbiter
        .cache_ceiling_lease(NON_GLM_LOAD_CACHE_CEILING_BYTES)
        .map(Some)
        .map_err(TextError::other)
}

fn finish_load_cache_lease<B: crate::governor::LimitBackend>(
    cache: &mut Option<crate::governor::WiredLease<'_, B>>,
) -> Result<(), TextError> {
    if let Some(lease) = cache.as_mut() {
        lease.finish().map_err(TextError::other)?;
        *cache = None;
    }
    Ok(())
}

async fn yield_with_load_cache<'a, B: crate::governor::LimitBackend>(
    arbiter: &'a crate::governor::WiredLimitArbiter<B>,
    cache: &mut Option<crate::governor::WiredLease<'a, B>>,
    cooperative: bool,
) -> Result<(), TextError> {
    if cooperative && cache.is_some() {
        finish_load_cache_lease(cache)?;
        yield_load_step().await;
        *cache = Some(
            arbiter
                .cache_ceiling_lease(NON_GLM_LOAD_CACHE_CEILING_BYTES)
                .map_err(TextError::other)?,
        );
    } else {
        yield_load_step().await;
    }
    Ok(())
}

// An abandoned load leaves only a CPU worker with owned descriptors. It stops at the next
// chunk boundary and closes the descriptors without making the device thread wait.
pub(crate) async fn load_io<T: Send + 'static>(
    cooperative: bool,
    work: impl FnOnce(Option<&AtomicBool>) -> std::io::Result<T> + Send + 'static,
) -> std::io::Result<T> {
    if !cooperative {
        return work(None);
    }

    struct CancelOnDrop(Arc<AtomicBool>);
    impl Drop for CancelOnDrop {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Relaxed);
        }
    }

    let wake = LOAD_IO_WAKE.with(|slot| slot.borrow().clone());
    let done = Arc::new(AtomicBool::new(false));
    let worker_done = done.clone();
    let cancel = CancelOnDrop(Arc::new(AtomicBool::new(false)));
    let flag = cancel.0.clone();
    let worker = std::thread::Builder::new()
        .name("vf-weight-digest".into())
        .spawn(move || {
            struct NotifyOnExit {
                done: Arc<AtomicBool>,
                wake: Option<Arc<dyn Fn() + Send + Sync>>,
            }
            impl Drop for NotifyOnExit {
                fn drop(&mut self) {
                    self.done.store(true, Ordering::Release);
                    if let Some(wake) = self.wake.take() {
                        wake();
                    }
                }
            }
            let _notify = NotifyOnExit {
                done: worker_done,
                wake,
            };
            work(Some(&flag))
        })?;
    let mut first_poll = true;
    std::future::poll_fn(|_| {
        if std::mem::take(&mut first_poll) || !done.load(Ordering::Acquire) {
            if LOAD_WAITING_IO.get().is_some() {
                LOAD_WAITING_IO.set(Some(true));
            }
            std::task::Poll::Pending
        } else {
            std::task::Poll::Ready(())
        }
    })
    .await;
    worker.join().map_err(|_| std::io::Error::other("weight digest worker panicked"))?
}

pub(crate) fn cooperative_load() -> bool {
    LOAD_STEP_BYTES.get().is_some()
}

pub(crate) const LOAD_TENSORS_PER_STEP: usize = 64;

const PREFILL_CHUNK: usize = 256;
const DEEPSEEK_PREFILL_CHUNK_MIN: usize = 1024;
/// Version of the DeepSeek prefill that shapes snapshot state. Version 1 could store state of
/// shared `exact` chunks under the canonical keys. Raise it when equal keys would mix state
/// from different prefill arithmetic or chunk geometry.
/// DeepSeek snapshot identity version covering prefill arithmetic, chunk geometry, and DB42/DA42 format.
const DEEPSEEK_PREFILL_VERSION: u8 = 6;
const INKLING2_SNAPSHOT_VERSION: u8 = 5;
const BAILING_SNAPSHOT_VERSION: u8 = 2;
const ERNIE55_SNAPSHOT_VERSION: u8 = 1;
const NEMOCHONK_SNAPSHOT_VERSION: u8 = 1;

// An explicit bounded schedule (`512` / `1024`) narrows chunks after this prefix.
const FLASH_WIDE_PREFILL_PREFIX: usize = 8 * 1024;
const FLASH_GROUPED_PREFILL_MIN: usize = 1024;
// `VESPERFORGE_FLASH_PREFILL_GROUP8_LONG=0` restores the original grouped range.
const FLASH_GROUPED_PREFILL_LIMIT: usize = 16 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PrefillChunks {
    Bounded(usize),
    Full(usize),
}

impl PrefillChunks {
    fn max_chunk_rows(self) -> usize {
        match self {
            Self::Bounded(rows) | Self::Full(rows) => rows,
        }
    }

    fn forward_mode(self, prompt_tokens: usize, flash_text: bool) -> ForwardMode {
        let setting = if prompt_tokens > FLASH_GROUPED_PREFILL_LIMIT {
            env::var_os("VESPERFORGE_FLASH_PREFILL_GROUP8_LONG")
        } else {
            None
        };
        self.forward_mode_with_long_group8(prompt_tokens, flash_text, setting.as_deref())
    }

    fn forward_mode_with_long_group8(
        self, prompt_tokens: usize, flash_text: bool, setting: Option<&OsStr>,
    ) -> ForwardMode {
        // Full chunks keep the grouped schedule at every prompt length up to the model's
        // whole context (no length cliff); only the explicit off switch restores 16K.
        let limit = if setting.is_none_or(|value| value != "0") {
            usize::MAX
        } else {
            FLASH_GROUPED_PREFILL_LIMIT
        };
        if flash_text
            && self == Self::Full(1024)
            && (FLASH_GROUPED_PREFILL_MIN..=limit).contains(&prompt_tokens)
        {
            ForwardMode::GroupedPrefill
        } else {
            ForwardMode::Prefill
        }
    }

    /// Qwen4-35B-A3B and Flash-Next run wide full chunks (2048..8192 rows) on the
    /// grouped schedule (the layer-group pipeline takes up to 8192 rows per chunk).
    fn qwen4_grouped(self) -> bool {
        matches!(self, Self::Full(2048) | Self::Full(4096) | Self::Full(8192))
    }

    fn end(self, start: usize, len: usize) -> usize {
        match self {
            Self::Bounded(width) if start < FLASH_WIDE_PREFILL_PREFIX => {
                (start + width).min(FLASH_WIDE_PREFILL_PREFIX)
            }
            Self::Bounded(_) => start + PREFILL_CHUNK,
            Self::Full(width) => start + width,
        }
        .min(len)
    }
}

fn resolve_decode_batch_plan(plans: &[Plan], guard_nax: impl Fn(usize) -> bool) -> Result<Plan, TextError> {
    let effective = crate::precision::effective_decode_plans_with_nax_guard(plans, guard_nax);
    let Some(&first) = effective.first() else {
        return Err(TextError::other("decode lanes must share one precision plan".into()));
    };
    if effective.iter().all(|&plan| plan == first) {
        Ok(first)
    } else {
        Err(TextError::other("decode lanes must share one precision plan".into()))
    }
}

fn single_decode_plan(plan: Plan, guard_nax: bool, sampled: bool) -> Plan {
    let plan = plan.for_active_decode_width(1, guard_nax);
    if sampled { plan.for_sampled_decode() } else { plan }
}

fn resolve_sampled_decode_batch_plan(
    plans: &mut [Plan],
    sampling: &[(&SamplingSpec, Option<&[u32]>)],
    guard_nax: impl Fn(usize) -> bool,
) -> Result<Plan, TextError> {
    for (plan, &(spec, mask)) in plans.iter_mut().zip(sampling) {
        if spec.uses_sampled_readout(mask.is_some()) {
            *plan = plan.for_sampled_decode();
        }
    }
    resolve_decode_batch_plan(plans, guard_nax)
}

#[cfg(test)]
fn flash_prefill_chunk(
    kind: ModelKind,
    setting: Option<&OsStr>,
    host_memory: Option<u64>,
    streams: usize,
) -> PrefillChunks {
    flash_prefill_chunk_for_cores(kind, setting, host_memory, streams, 0)
}

fn flash_prefill_chunk_for_cores(
    kind: ModelKind,
    setting: Option<&OsStr>,
    host_memory: Option<u64>,
    streams: usize,
    gpu_cores: usize,
) -> PrefillChunks {
    let memory = host_memory.unwrap_or(0);
    match setting {
        None => PrefillChunks::Full(match kind {
            ModelKind::Qwen4Moe35B if gpu_cores > 0 && gpu_cores < 60 => 1024,
            ModelKind::Qwen4Moe35B => 4096,
            ModelKind::FlashNext if memory >= WIDE_FLASH_NEXT_PREFILL_HOST_MEMORY && streams == 1 => 8192,
            ModelKind::FlashNext if memory >= WIDE_FLASH_NEXT_PREFILL_HOST_MEMORY => 4096,
            _ if memory >= LARGE_FLASH_HOST_MEMORY => 2048,
            _ => 1024,
        }),
        Some(value) if value == "512" => PrefillChunks::Bounded(512),
        Some(value) if value == "1024" => PrefillChunks::Bounded(1024),
        Some(value) if value == "512-full" => PrefillChunks::Full(512),
        Some(value) if value == "1024-full" => PrefillChunks::Full(1024),
        Some(value) if value == "2048" => PrefillChunks::Full(2048),
        Some(value) if value == "4096" => PrefillChunks::Full(4096),
        Some(value) if value == "8192" || value == "8192-wide" => PrefillChunks::Full(8192),
        _ => PrefillChunks::Full(PREFILL_CHUNK),
    }
}

fn nemochonk_prefill_chunk(host_bytes: Option<u64>) -> usize {
    const GIB_96: u64 = 96 << 30;
    if host_bytes.is_some_and(|total| total < GIB_96) {
        1024
    } else {
        2048
    }
}

fn prefill_schedule_for_cores(kind: ModelKind, gpu_cores: usize) -> PrefillChunks {
    match kind {
        ModelKind::Qwen4Moe35B | ModelKind::FlashNext => {
            flash_prefill_chunk_for_cores(kind, None, host_memory_bytes(), 1, gpu_cores)
        }
        ModelKind::Qwen27 | ModelKind::Ernie55 => PrefillChunks::Full(1024),
        ModelKind::Inkling2 => PrefillChunks::Full(inkling2_prefill_chunk()),
        ModelKind::Bailing => PrefillChunks::Full(bailing_prefill_chunk(host_memory_bytes())),
        ModelKind::NemoChonk => PrefillChunks::Full(nemochonk_prefill_chunk(host_memory_bytes())),
        _ => PrefillChunks::Full(PREFILL_CHUNK),
    }
}

/// The selected Metal device's reported GPU core count, or zero when unavailable.
pub fn device_gpu_cores() -> usize {
    static CORES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CORES.get_or_init(|| {
        let cores = unsafe { vf_device_gpu_cores() };
        usize::try_from(cores).unwrap_or(0)
    })
}

pub(crate) fn mlx_synchronize_and_clear_cache() {
    reclaim_telemetry::measure(|| unsafe { vf_mlx_synchronize_and_clear_cache() });
}

fn flash_cohort_limits(
    schedule: PrefillChunks,
    rows_setting: Option<&OsStr>,
    segment_setting: Option<&OsStr>,
) -> (usize, usize, usize) {
    let width = match schedule {
        PrefillChunks::Full(width) | PrefillChunks::Bounded(width) => width,
    };
    let segment = segment_setting
        .and_then(OsStr::to_str)
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|segment| matches!(segment, 1024 | 2048 | 4096 | 8192))
        .unwrap_or(width);
    let rows = flash_cohort_rows(rows_setting, segment.max(2048));
    let segment = segment.min(rows);
    (rows.div_ceil(segment).clamp(1, 8), rows, segment)
}

fn cohort_rows(setting: Option<&OsStr>, default: usize) -> usize {
    setting
        .and_then(OsStr::to_str)
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|rows| (64..=4096).contains(rows) && rows % 64 == 0)
        .unwrap_or(default)
}

fn flash_cohort_rows(setting: Option<&OsStr>, default: usize) -> usize {
    setting
        .and_then(OsStr::to_str)
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|rows| (64..=8192).contains(rows) && rows % 64 == 0)
        .unwrap_or(default)
}

const QWEN_DEFAULT_COHORT_ROWS: usize = 1024;

fn qwen_cohort_rows(setting: Option<&OsStr>) -> usize {
    cohort_rows(setting, QWEN_DEFAULT_COHORT_ROWS)
}

fn qwen27_prefill_chunk(setting: Option<&OsStr>) -> PrefillChunks {
    if setting.is_none_or(|value| value != "256") {
        PrefillChunks::Full(1024)
    } else {
        PrefillChunks::Full(PREFILL_CHUNK)
    }
}

fn inkling2_prefill_chunk_from_env(setting: Option<&OsStr>) -> usize {
    match setting.and_then(OsStr::to_str) {
        Some("1024") => 1024,
        Some("2048") => 2048,
        _ => 2048,
    }
}

/// Default Inkling 2 prefill chunk width (2048), overridable to 1024 or 2048 via
/// `VESPERFORGE_INKLING_PREFILL_CHUNK`.
pub fn inkling2_prefill_chunk() -> usize {
    inkling2_prefill_chunk_from_env(env::var_os("VESPERFORGE_INKLING_PREFILL_CHUNK").as_deref())
}

fn bailing_prefill_chunk(host_memory: Option<u64>) -> usize {
    if host_memory.unwrap_or(0) >= LARGE_FLASH_HOST_MEMORY {
        4096
    } else {
        1024
    }
}

fn ernie55_cohort_rows(host_memory: Option<u64>) -> usize {
    if host_memory.unwrap_or(0) >= LARGE_FLASH_HOST_MEMORY {
        4096
    } else {
        2048
    }
}

/// Larger hosts use wider prefill chunks.
const LARGE_FLASH_HOST_MEMORY: u64 = 128 << 30;
const WIDE_FLASH_NEXT_PREFILL_HOST_MEMORY: u64 = 192 << 30;

pub fn host_memory_bytes() -> Option<u64> {
    static MEMORY: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *MEMORY.get_or_init(|| {
        let mut bytes = 0_u64;
        let mut length = std::mem::size_of_val(&bytes);
        // SAFETY: hw.memsize writes at most `length` bytes into the provided u64.
        let status = unsafe {
            libc::sysctlbyname(
                c"hw.memsize".as_ptr(),
                (&mut bytes as *mut u64).cast(),
                &mut length,
                std::ptr::null_mut(),
                0,
            )
        };
        (status == 0 && length == std::mem::size_of_val(&bytes)).then_some(bytes)
    })
}

#[derive(Clone, Debug)]
pub struct TextError {
    kind: TextErrorKind,
    message: String,
    interrupted: bool,
    wired_admission: bool,
    copy_nonfinite_rows: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextErrorKind {
    ContextLimit,
    SnapshotFault,
    Other,
}

impl TextError {
    pub fn kind(&self) -> TextErrorKind {
        self.kind
    }

    pub fn is_interrupted(&self) -> bool {
        self.interrupted
    }

    /// A failed speculative readout leaves the verification frontier intact.
    pub fn is_nonfinite_mtp_logits(&self) -> bool {
        self.message == "non-finite MTP verification logits"
    }

    /// A DFlash2 step can fail in the verify trunk or its plain decode path.
    pub fn is_dflash2_nonfinite(&self) -> bool {
        self.is_nonfinite_mtp_logits()
            || self.message == "non-finite text logits"
            || self.message == "non-finite Inkling2 verification logits"
            || self.message == "non-finite Inkling2 DFlash2 decode logits"
    }

    /// Report non-finite copy verification after restoring the input frontier.
    pub fn copy_nonfinite(verify_rows: usize, message: &str) -> Self {
        Self { copy_nonfinite_rows: Some(verify_rows), ..Self::from(message) }
    }

    pub fn copy_nonfinite_rows(&self) -> Option<usize> {
        self.copy_nonfinite_rows
    }

    pub fn is_snapshot_fault(&self) -> bool {
        self.kind == TextErrorKind::SnapshotFault
    }

    pub fn snapshot_fault(message: String) -> Self {
        Self { kind: TextErrorKind::SnapshotFault, message, interrupted: false, wired_admission: false, copy_nonfinite_rows: None }
    }

    pub(crate) fn other(message: String) -> Self {
        Self { kind: TextErrorKind::Other, message, interrupted: false, wired_admission: false, copy_nonfinite_rows: None }
    }

    /// A wired-pool policy or exchange rejected the checkpoint.
    pub fn is_wired_admission(&self) -> bool {
        self.wired_admission
    }

    pub fn wired_admission(message: String) -> Self {
        Self { kind: TextErrorKind::Other, message, interrupted: false, wired_admission: true, copy_nonfinite_rows: None }
    }

    pub(crate) fn context_limit(message: String) -> Self {
        Self { kind: TextErrorKind::ContextLimit, message, interrupted: false, wired_admission: false, copy_nonfinite_rows: None }
    }

    pub(crate) fn interrupted() -> Self {
        Self {
            kind: TextErrorKind::Other,
            message: crate::signal::Interrupted.to_string(),
            interrupted: true,
            wired_admission: false,
            copy_nonfinite_rows: None,
        }
    }
}

impl fmt::Display for TextError {
    fn fmt(&self, output: &mut fmt::Formatter<'_>) -> fmt::Result {
        output.write_str(&self.message)
    }
}

impl std::error::Error for TextError {}

impl From<&str> for TextError {
    fn from(message: &str) -> Self {
        Self::other(message.into())
    }
}

#[derive(Debug)]
pub struct TextOutput {
    pub token_id: u32,
    pub logits: Vec<f32>,
}

/// Most trunk rows one MTP verification step checks: the head's draft pair plus copy rows
/// from the session's own history. A step commits at most this many tokens.
pub const MTP_VERIFY_ROWS: usize = 8;

/// Most trunk rows one single-lane DFlash2 verification step checks on Flash-Next and Qwen4.
pub const DFLASH2_SINGLE_VERIFY_ROWS: usize = 16;

fn dflash2_single_verify_rows(kind: ModelKind) -> usize {
    match kind {
        ModelKind::FlashNext | ModelKind::Qwen4Moe35B => DFLASH2_SINGLE_VERIFY_ROWS,
        _ => MTP_VERIFY_ROWS,
    }
}

fn validate_dflash2_lane_plan(
    kind: ModelKind,
    plan: Plan,
    width: usize,
    sampled: bool,
    constrained: bool,
    label: &str,
) -> Result<(), TextError> {
    let allowed = plan.allows_dflash2(kind)
        || (width == 1 && plan.allows_single_dflash2(kind));
    if !allowed {
        return Err(TextError::other(format!(
            "unsupported precision plan for {label}"
        )));
    }
    if sampled && plan.intersects(Plan::DFLASH2_NAX_VERIFY) {
        return Err(TextError::other(format!(
            "unsupported precision plan for sampled {label}"
        )));
    }
    if constrained && plan.contains(Plan::C_VERIFY_NAX_QMV) {
        return Err(TextError::other(format!(
            "unsupported precision plan for constrained {label}"
        )));
    }
    Ok(())
}

/// Result of one MTP verification step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MtpStep {
    /// Committed tokens in output order. Only the first `count` are valid.
    pub tokens: [u32; MTP_VERIFY_ROWS],
    pub count: usize,
    /// Head proposal for the token after the last committed one.
    pub draft: u32,
}

impl MtpStep {
    pub fn committed(&self) -> &[u32] {
        &self.tokens[..self.count]
    }

    pub fn proposal(&self) -> Option<u32> {
        (self.draft != u32::MAX).then_some(self.draft)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct MtpStats {
    pub drafts: u64,
    pub verify_steps: u64,
    pub accepted: u64,
    pub committed: u64,
    pub folded_rows: u64,
    pub draft_rows: u64,
    pub valid: bool,
    pub norm_repairs: u64,
}

// Mirrors MAX_SINGLE_VERIFY_ROWS in native/deepseek41_state.hpp.
const DEEPSEEK_COPY_ROWS: usize = 16;

/// Output of one lossless speculative verification step (copy or DSpark).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopyStep<const N: usize = 8> {
    pub tokens: [u32; N],
    pub count: usize,
}

impl<const N: usize> CopyStep<N> {
    pub fn committed(&self) -> &[u32] {
        &self.tokens[..self.count]
    }
}

type CopyStepFn = unsafe extern "C" fn(
    *mut c_void, u32, i32, u32, *mut u32, *mut usize, *mut c_char, usize,
) -> i32;

/// Output buffer for the full DeepSeek single-lane verify width.
pub type DeepSeekCopyStep = CopyStep<DEEPSEEK_COPY_ROWS>;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct DeepSeekCopyStats {
    pub steps: u64,
    pub draft_steps: u64,
    pub draft_tokens: u64,
    pub accepted: u64,
    pub committed: u64,
}

/// Counters of the Inkling 2 or ERNIE 5.5 steps that verified tokens copied from the session history.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct HistoryCopyStats {
    pub steps: u64,
    pub draft_tokens: u64,
    pub accepted: u64,
    pub committed: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct DeepSeekDsparkStats {
    pub steps: u64,
    pub draft_tokens: u64,
    pub accepted: u64,
    pub committed: u64,
    pub copy_short_circuits: u64,
    pub dspark_loaded: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct DFlash2Stats {
    pub verify_steps: u64,
    pub draft_tokens: u64,
    pub accepted: u64,
    pub committed: u64,
    pub sentinel_disabled_steps: u64,
}

/// Output of one lossless DFlash2 verification step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DFlash2Step {
    pub tokens: [u32; DFLASH2_SINGLE_VERIFY_ROWS],
    pub count: usize,
    pub next_armed: bool,
    pub stopped: bool,
    pub nonfinite: bool,
}

impl DFlash2Step {
    pub fn committed(&self) -> &[u32] {
        &self.tokens[..self.count]
    }
}

#[derive(Clone, Debug)]
pub struct LoadedDFlash2 {
    pub manifest: crate::dflash2::DFlash2Manifest,
    pub quant: crate::dflash2::DraftQuant,
    pub tap_adapter: crate::dflash2::TapAdapter,
    pub resident_bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NativeMtpStep {
    tokens: [u32; MTP_VERIFY_ROWS],
    count: u32,
    draft: u32,
}

/// Native entry point of a batched two-row MTP verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MtpBatchRoute {
    Flash,
    Qwen27,
    Glm { flags: u32 },
    Bailing,
}

/// Native entry point of a batched DFlash2 verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DFlash2BatchRoute {
    Qwen27,
    Flash,
    Inkling2,
}

/// Session state that decides whether a lane can join a batched MTP verification.
#[derive(Clone, Copy, Debug)]
struct MtpLaneFacts {
    ready: bool,
    plan: Plan,
    consumed: usize,
    context_len: usize,
    next_position: i32,
    glm_schedule: Option<u32>,
}

/// Pick the native route and each lane's verify position. GLM and Ling-3.2 NextN address
/// their caches by the consumed count (as `TextSession::mtp_verify` does), while the Qwen
/// families use the next position.
fn mtp_batch_route(kind: ModelKind, lanes: &[MtpLaneFacts]) -> Result<(MtpBatchRoute, Plan, Vec<i32>), TextError> {
    if !(1..=4).contains(&lanes.len()) {
        return Err(TextError::other("batched MTP verification needs 1 to 4 sessions".into()));
    }
    let plan = lanes[0].plan.for_decode();
    if !plan.allows_mtp(kind) || lanes.iter().any(|lane| !lane.ready || lane.plan.for_decode() != plan) {
        return Err(TextError::other("MTP lanes must be ready and share a supported decode plan".into()));
    }
    let overflow = || TextError::context_limit("text position overflow".into());
    let route = match kind {
        ModelKind::FlashNext | ModelKind::Qwen4Moe35B => MtpBatchRoute::Flash,
        ModelKind::Qwen27 => MtpBatchRoute::Qwen27,
        ModelKind::Glm53 => {
            let flags = lanes[0].glm_schedule
                .ok_or_else(|| TextError::other("GLM NextN lanes need a decode schedule".into()))?;
            if lanes.iter().any(|lane| lane.glm_schedule != Some(flags)) {
                return Err(TextError::other("GLM NextN lanes must use one decode schedule".into()));
            }
            MtpBatchRoute::Glm { flags }
        }
        ModelKind::DeepSeek41 => return Err(TextError::other("DeepSeek has no draft head".into())),
        ModelKind::Bailing => MtpBatchRoute::Bailing,
        ModelKind::Inkling2 => return Err(TextError::other("Inkling 2 uses DSpark copy steps".into())),
        ModelKind::Ernie55 => return Err(TextError::other("ERNIE 5.5 uses DSpark copy steps".into())),
        ModelKind::Moss => return Err(TextError::other("MOSS has no text sessions".into())),
        ModelKind::NemoChonk => return Err(TextError::other("NemoChonk MTP is not wired yet".into())),
    };
    let positions = lanes.iter().map(|lane| match route {
        MtpBatchRoute::Glm { .. } | MtpBatchRoute::Bailing => {
            let end = lane.consumed.checked_add(2).ok_or_else(overflow)?;
            if end > lane.context_len {
                return Err(TextError::context_limit(format!(
                    "text input exceeds session context length {}",
                    lane.context_len
                )));
            }
            i32::try_from(lane.consumed).ok().filter(|p| p.checked_add(2).is_some()).ok_or_else(overflow)
        }
        MtpBatchRoute::Flash | MtpBatchRoute::Qwen27 => {
            lane.next_position.checked_add(2).ok_or_else(overflow)?;
            Ok(lane.next_position)
        }
    }).collect::<Result<_, _>>()?;
    Ok((route, plan, positions))
}

/// The memory half of [`TextModel::retired_due`], given `(reclaimable bytes, pressure level)`.
fn retired_memory_due(memory: Option<(u64, u64)>, low_watermark: u64) -> Option<&'static str> {
    memory
        .is_none_or(|(reclaimable, pressure)| {
            engram_stream::should_evict_at_runtime(StreamMode::Auto, reclaimable, pressure, low_watermark)
        })
        .then_some("memory")
}
pub struct VisionSpan<'a> {
    /// Index of the first image placeholder in the expanded token sequence.
    pub offset: usize,
    pub embedding: &'a ImageEmbedding,
}

/// Owned vision span retained on `TextPrefill` across incremental prefill chunks.
/// Each span's `Arc<ImageEmbedding>` is dropped as soon as its last chunk completes.
#[derive(Clone)]
pub struct OwnedVisionSpan {
    pub offset: usize,
    pub first_row: usize,
    pub rows: usize,
    pub grid_thw: [usize; 3],
    pub embedding: Arc<ImageEmbedding>,
}

/// Rows per lane for prefill steps of one to four lanes on a model loaded for `streams`. No step
/// goes below the snapshot grid of the load.
fn deepseek_step_rows(rows_for: impl Fn(usize) -> usize, streams: usize) -> [usize; MAX_PREFILL_LANES] {
    std::array::from_fn(|lane| rows_for(lane + 1).max(rows_for(streams)))
}

struct DeepSeekEngram {
    hasher: DeepSeek41EngramHasher,
    rows: RowTableReader,
    format: EngramFormat,
    generation: AtomicU64,
    decode_prefetch: AtomicBool,
    decode_prefetched_first: AtomicBool,
    row_counts: [u64; 2],
    /// Snapshot grid of the configured stream count.
    prefill_rows: usize,
    /// Rows each lane of a prefill step takes, indexed by the step's lane count minus one.
    step_rows: [usize; MAX_PREFILL_LANES],
}

struct DeepSeekEngramDecode<'a> {
    engram: &'a DeepSeekEngram,
    previous_generation: u64,
}

impl Drop for DeepSeekEngramDecode<'_> {
    fn drop(&mut self) {
        self.engram.decode_prefetch.store(false, Ordering::Relaxed);
        let prefetched_first = self.engram.decode_prefetched_first.swap(false, Ordering::Relaxed);
        let generation = self.engram.generation.load(Ordering::Relaxed);
        if generation != self.previous_generation {
            self.engram.rows.discard_prefetch(1, generation);
        } else if prefetched_first {
            self.engram.rows.discard_prefetch(0, generation + 1);
        }
    }
}

impl DeepSeekEngram {
    fn begin_decode(&self) -> DeepSeekEngramDecode<'_> {
        self.decode_prefetch.store(true, Ordering::Relaxed);
        DeepSeekEngramDecode {
            engram: self,
            previous_generation: self.generation.load(Ordering::Relaxed),
        }
    }

    fn affine_params(&self) -> (u32, u32) {
        match self.format {
            EngramFormat::Fp8 => (0, 0),
            EngramFormat::Affine { bits, group_size } => (bits, group_size),
        }
    }

    fn hash(&self, table: usize, tokens: &[u32], history: [Option<u32>; 3]) -> impl Iterator<Item = u64> {
        let rows = self.hasher.hash_rows(crate::deepseek41_engram::LAYER_IDS[table], tokens, history, &[]);
        let production = self.row_counts == crate::deepseek41_engram::TABLE_ROWS;
        rows.into_iter().flatten().map(move |row| {
            if production { row } else { row % self.row_counts[table] }
        })
    }

    fn cancel(&self) {
        let generation = self.generation.fetch_add(1, Ordering::Relaxed) + 1;
        for table in 0..2 {
            self.rows.cancel(table, generation);
        }
    }

    fn open_pinned_with_hasher(
        path: &Path,
        manifest: &DeepSeek41Manifest,
        pinned_files: &BTreeMap<PathBuf, PinnedShard>,
        hasher: DeepSeek41EngramHasher,
        streams: usize,
    ) -> Result<Self, TextError> {
        let budget = crate::load_policy::deepseek41_engram_cache_bytes(manifest);
        let rows = RowTableReader::with_cache_budget_with_opener(
            &manifest.engram_table_specs(),
            budget,
            |extent_path| {
                let shard = pinned_files.get(extent_path).ok_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::NotFound,
                        format!("unpinned DeepSeek Engram shard {}", extent_path.display()),
                    )
                })?;
                Ok(shard.clone())
            },
        )
        .map_err(|err| file_error(path, err))?;
        let geometry = manifest.config.geometry().map_err(|err| file_error(path, err))?;
        let prefill_rows = geometry.prefill_rows_for_streams(streams);
        let step_rows = deepseek_step_rows(|lanes| geometry.prefill_rows_for_streams(lanes), streams);
        Ok(Self {
            hasher,
            rows,
            format: manifest.engram_format(),
            generation: AtomicU64::new(0),
            decode_prefetch: AtomicBool::default(),
            decode_prefetched_first: AtomicBool::default(),
            row_counts: manifest.config.engram_num_embeddings,
            prefill_rows,
            step_rows,
        })
    }

    /// Rows that one lane takes in a prefill step of `lanes` lanes. The step divides its row
    /// budget among the lanes it runs, so a lone lane gets the chunk of a one-stream load.
    fn rows_per_lane(&self, lanes: usize) -> usize {
        self.step_rows[lanes.clamp(1, MAX_PREFILL_LANES) - 1]
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DeepSeekEngramLane {
    tokens: *const i32,
    rows: usize,
    history: *const i32,
    history_image: *const u8,
    next_tokens: *const u32,
    next_rows: usize,
}

impl DeepSeekEngramLane {
    // The native caller keeps the token span and three history entries alive for the callback.
    unsafe fn hash_input(&self) -> (&[u32], [Option<u32>; 3]) {
        let tokens = unsafe { std::slice::from_raw_parts(self.tokens.cast::<u32>(), self.rows) };
        let history: [i32; 3] = unsafe { *self.history.cast() };
        let images: [u8; 3] = unsafe { *self.history_image.cast() };
        let history = std::array::from_fn(|i| {
            (history[i] >= 0 && images[i] == 0).then_some(history[i] as u32)
        });
        (tokens, history)
    }
}

type DeepSeekEngramRead = unsafe extern "C" fn(
    *const c_void, u32, *const DeepSeekEngramLane, usize, bool, *mut u8, *mut u8, *mut u8,
    *mut u8, *mut c_char, usize,
) -> bool;

type DeepSeekEngramPrefetch =
    unsafe extern "C" fn(*const c_void, u32, *const DeepSeekEngramLane, usize, bool);

/// Queue the rows of `table`. Table 0 starts the next generation. Table 1 follows the read of
/// table 0, so it belongs to the current one.
unsafe extern "C" fn deepseek_engram_prefetch(
    reader: *const c_void, table: u32, lanes: *const DeepSeekEngramLane, count: usize, prefill: bool,
) {
    if reader.is_null() || lanes.is_null() || count == 0
        || count > isize::MAX as usize / std::mem::size_of::<DeepSeekEngramLane>()
    {
        return;
    }
    let engram = unsafe { &*reader.cast::<DeepSeekEngram>() };
    if !prefill && !engram.decode_prefetch.load(Ordering::Relaxed) {
        return;
    }
    // The first read advances the generation and consumes the slot in caller lane order.
    // The synchronous reader still owns error handling if speculation fails.
    let _ = std::panic::catch_unwind(|| {
        let lanes = unsafe { std::slice::from_raw_parts(lanes, count) };
        let mut total_rows = 0;
        for lane in lanes {
            if (!prefill && lane.next_rows != 0) || lane.rows == 0 || lane.rows > i32::MAX as usize - total_rows
                || lane.tokens.is_null() || lane.history.is_null() || lane.history_image.is_null()
            {
                return;
            }
            total_rows += lane.rows;
        }
        let generation = engram.generation.load(Ordering::Relaxed) + u64::from(table == 0);
        let queued = engram.rows.prefetch_if_idle(table, generation, || {
            lanes.iter().flat_map(|lane| {
                let (tokens, history) = unsafe { lane.hash_input() };
                engram.hash(table as usize, tokens, history)
            }).collect()
        });
        if queued && !prefill {
            engram.decode_prefetched_first.store(true, Ordering::Relaxed);
        }
    });
}

unsafe extern "C" fn deepseek_engram_read(
    reader: *const c_void, table: u32, lanes: *const DeepSeekEngramLane, count: usize, prefill: bool,
    weights: *mut u8, scales: *mut u8, biases: *mut u8, mask: *mut u8,
    error: *mut c_char, capacity: usize,
) -> bool {
    // The native graph consumes both tables in layer order on its device owner thread.
    let engram = unsafe { &*reader.cast::<DeepSeekEngram>() };
    let lanes = unsafe { std::slice::from_raw_parts(lanes, count) };
    let generation = if table == 0 {
        engram.generation.fetch_add(1, Ordering::Relaxed) + 1
    } else {
        engram.generation.load(Ordering::Relaxed)
    };
    let result = std::panic::catch_unwind(|| -> std::io::Result<()> {
        let mut rows = Vec::new();
        let mut next_rows = Vec::new();
        for lane in lanes {
            let (tokens, mut history) = unsafe { lane.hash_input() };
            rows.extend(engram.hash(table as usize, tokens, history));
            if lane.next_rows > 0 {
                let image_id = engram.hasher.image_token_id();
                for &token in &tokens[tokens.len().saturating_sub(3)..] {
                    history.rotate_left(1);
                    history[2] = (token != image_id).then_some(token);
                }
                let next = unsafe { std::slice::from_raw_parts(lane.next_tokens, lane.next_rows) };
                next_rows.extend(engram.hash(table as usize, next, history));
            }
        }
        let fetched = engram.rows.fetch_rows_ordered(table, generation, &rows)?;
        if table == 0 && (prefill || (engram.decode_prefetch.load(Ordering::Relaxed)
            && lanes.iter().all(|lane| lane.next_rows == 0))) {
            // Give the current chunk's second table priority over the next chunk's first.
            engram.rows.prefetch_if_idle(1, generation, || {
                lanes.iter().flat_map(|lane| {
                    let (tokens, history) = unsafe { lane.hash_input() };
                    engram.hash(1, tokens, history)
                }).collect()
            });
        }
        if !next_rows.is_empty() {
            // Fetch has transferred the current bytes to this callback. Only this table
            // may advance now since the other layer may still need the current generation.
            engram.rows.prefetch(table, generation + 1, &next_rows)?;
        }
        // SAFETY: The caller provides separate writable buffers for each extent of every
        // row. The source belongs to fetched and does not overlap the destination buffers.
        // Use raw writes because the MLX allocator leaves those buffers uninitialized.
        match engram.format {
            EngramFormat::Fp8 => {
                for (row, payload) in fetched.chunks_exact(264).enumerate() {
                    unsafe {
                        std::ptr::copy_nonoverlapping(payload.as_ptr(), weights.add(row * 256), 256);
                        std::ptr::copy_nonoverlapping(payload.as_ptr().add(256), scales.add(row * 8), 8);
                    }
                }
            }
            EngramFormat::Affine { bits, group_size } => {
                if biases.is_null() {
                    return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "missing DeepSeek Engram bias buffer"));
                }
                let w_bytes = 256 * bits as usize / 8;
                let s_bytes = 256 / group_size as usize * 2;
                for (row, payload) in fetched.chunks_exact(engram.format.row_bytes()).enumerate() {
                    unsafe {
                        std::ptr::copy_nonoverlapping(payload.as_ptr(), weights.add(row * w_bytes), w_bytes);
                        std::ptr::copy_nonoverlapping(payload.as_ptr().add(w_bytes), scales.add(row * s_bytes), s_bytes);
                        std::ptr::copy_nonoverlapping(payload.as_ptr().add(w_bytes + s_bytes), biases.add(row * s_bytes), s_bytes);
                    }
                }
            }
        }
        let image_id = engram.hasher.image_token_id() as i32;
        let mask = unsafe { std::slice::from_raw_parts_mut(mask, rows.len() / 24) };
        for (slot, token) in mask.iter_mut().zip(lanes.iter().flat_map(|lane| unsafe {
            std::slice::from_raw_parts(lane.tokens, lane.rows)
        })) {
            *slot = u8::from(*token != image_id);
        }
        Ok(())
    });
    match result {
        Ok(Ok(())) => true,
        failure => {
            engram.cancel();
            let message = match failure {
                Ok(Err(err)) => err.to_string(),
                _ => "DeepSeek Engram reader panicked".into(),
            };
            if capacity > 0 {
                let bytes = message.as_bytes();
                let len = bytes.len().min(capacity - 1);
                unsafe {
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), error.cast(), len);
                    *error.add(len) = 0;
                }
            }
            false
        }
    }
}

/// A DeepSeek-V4.1 model that holds the tensors the caller loads and no others, for the
/// layer by layer passes of `vesperforge quantize`. Engram reads go through the checkpoint's
/// own tables.
pub(crate) struct DeepSeekLayerHost {
    native: NonNull<c_void>,
    manifest: DeepSeek41Manifest,
    pinned_files: BTreeMap<PathBuf, PinnedShard>,
    _engram: Box<DeepSeekEngram>,
}

impl DeepSeekLayerHost {
    pub(crate) fn open(path: &Path) -> Result<Self, TextError> {
        let pinned = DeepSeek41Manifest::inspect_pinned(path, false).map_err(|err| file_error(path, err))?;
        let manifest = pinned.manifest;
        let pinned_files = pinned.files;
        manifest.config.validate_native_geometry().map_err(|err| file_error(path, err))?;
        let native_context = i32::try_from(manifest.config.max_position_embeddings)
            .map_err(|_| TextError::context_limit("DeepSeek context exceeds native index range".into()))?;
        let ratios: Vec<i32> = manifest.config.compress_ratios[..manifest.config.num_hidden_layers]
            .iter()
            .map(|&ratio| i32::try_from(ratio))
            .collect::<Result<_, _>>()
            .map_err(|err| file_error(path, err))?;
        let tokenizer_path = path.join("tokenizer.json");
        let image_token_id = manifest.config.image_token_id();
        let hasher = DeepSeek41EngramHasher::from_tokenizer_cancellable(
            &tokenizer_path,
            manifest.config.vocab_size,
            manifest.config.engram_compressed_vocab_size,
            None,
        )
        .map_err(|err| file_error(&tokenizer_path, err))?
        .with_image_token_id(image_token_id);
        let engram = Box::new(DeepSeekEngram::open_pinned_with_hasher(path, &manifest, &pinned_files, hasher, 1)?);
        let bos_token_id = manifest.config.bos_token_id.unwrap_or(0);
        let mut native = std::ptr::null_mut();
        native_call(|err, cap| unsafe {
            vf_dsv41_model_new(native_context, ratios.as_ptr(), ratios.len(), false, image_token_id as i32,
                               bos_token_id as i32, engram.rows_per_lane(1) as i32, &mut native, err, cap)
        })?;
        let host = Self {
            native: NonNull::new(native).expect("successful DeepSeek model creation"),
            manifest,
            pinned_files,
            _engram: engram,
        };
        for key in host.manifest.tensors().keys() {
            if let Some(projection) = key.strip_suffix(".scales")
                && let Some(spec) = host.manifest.quantization(projection)
            {
                let name = cstring(projection.as_bytes())?;
                native_call(|err, cap| unsafe {
                    vf_text_quantization(host.native.as_ptr(), name.as_ptr(), spec.group_size, spec.bits,
                                         spec.mode.code(), err, cap)
                })?;
            }
        }
        // Rotated banks (`"omlx_oqh"`) read their input rotation from these signs.
        for mask in host.manifest.oqh_masks() {
            let prefix = cstring(mask.prefix.as_bytes())?;
            native_call(|err, cap| unsafe {
                vf_text_oqh_mask(host.native.as_ptr(), prefix.as_ptr(), mask.block, mask.cols as i32,
                                 mask.words.as_ptr(), mask.words.len(), err, cap)
            })?;
        }
        let (bits, group_size) = host._engram.affine_params();
        unsafe {
            vf_dsv41_finish(host.native.as_ptr(), (&*host._engram as *const DeepSeekEngram).cast(),
                            deepseek_engram_read, None, 0, 0,
                            bits, group_size);
        }
        Ok(host)
    }

    pub(crate) fn manifest(&self) -> &DeepSeek41Manifest {
        &self.manifest
    }

    pub(crate) fn native(&self) -> *mut c_void {
        self.native.as_ptr()
    }

    /// Load the tensors whose keys `keep` accepts, with the MXFP8 attention output the
    /// engine adopts for each loaded layer.
    pub(crate) fn load(&self, keep: impl Fn(&str) -> bool) -> Result<(), TextError> {
        let mut shards = BTreeMap::<PathBuf, Vec<(String, String)>>::new();
        for (key, tensor) in self.manifest.tensors() {
            if keep(key) {
                shards.entry(tensor.path.clone()).or_default().push((key.clone(), tensor.name.clone()));
            }
        }
        // VESPERFORGE_DSV41_WOA8=0 keeps BF16 attention output projections, as in serving.
        let woa8_enabled = env::var_os("VESPERFORGE_DSV41_WOA8").is_none_or(|v| v != "0");
        for (file, tensors) in shards {
            let Some(shard) = self.pinned_files.get(&file) else {
                return Err(TextError::other(format!("unpinned DeepSeek shard {}", file.display())));
            };
            let filename = cstring(file.as_os_str().as_bytes())?;
            let names = tensors.iter().map(|(_, name)| cstring(name.as_bytes())).collect::<Result<Vec<_>, _>>()?;
            let keys = tensors.iter().map(|(key, _)| cstring(key.as_bytes())).collect::<Result<Vec<_>, _>>()?;
            let names_ptr: Vec<_> = names.iter().map(|v| v.as_ptr()).collect();
            let keys_ptr: Vec<_> = keys.iter().map(|v| v.as_ptr()).collect();
            native_call(|err, cap| unsafe {
                vf_dsv41_load_shard(self.native.as_ptr(), shard.file.as_raw_fd(), filename.as_ptr(),
                                    names_ptr.as_ptr(), keys_ptr.as_ptr(), keys.len(), err, cap)
            })?;
            if !woa8_enabled {
                continue;
            }
            for (key, _) in &tensors {
                let Some(target) = self.manifest.woa8_candidate(key) else {
                    continue;
                };
                let tensor = &self.manifest.tensors()[key];
                let mut bytes = vec![0; tensor.bytes() as usize];
                crate::weight_digest::read_exact_aligned_at(&shard.file, tensor.range.start, &mut bytes)
                    .map_err(|err| file_error(&tensor.path, err))?;
                let Some(encoded) = self.manifest.woa8_reencode(target, &bytes, tensor.shape[0], tensor.shape[1])
                else {
                    continue;
                };
                let mut adopted = false;
                native_call(|err, cap| unsafe {
                    match target {
                        crate::deepseek41_loader::Woa8Target::Layer(layer) => vf_dsv41_try_woa8(
                            self.native.as_ptr(), layer as i32, encoded.weight_codes().as_ptr(),
                            encoded.scale_codes().as_ptr(), &mut adopted, err, cap,
                        ),
                        crate::deepseek41_loader::Woa8Target::Mtp(stage) => vf_dsv41_try_dspark_woa8(
                            self.native.as_ptr(), stage as i32, encoded.weight_codes().as_ptr(),
                            encoded.scale_codes().as_ptr(), &mut adopted, err, cap,
                        ),
                    }
                })?;
            }
        }
        Ok(())
    }

    /// Drop the tensors whose keys start with `prefix` and release their memory.
    pub(crate) fn unload(&self, prefix: &str) -> Result<(), TextError> {
        let prefix = cstring(prefix.as_bytes())?;
        native_call(|err, cap| unsafe { vf_dsv41_calib_unload(self.native.as_ptr(), prefix.as_ptr(), err, cap) })
    }
}

impl Drop for DeepSeekLayerHost {
    fn drop(&mut self) {
        unsafe { vf_text_model_free(self.native.as_ptr()) }
    }
}

struct PleTableMeta {
    disk_bytes: u64,
    repacked_bytes: u64,
    streamable_repacked_bytes: u64,
}

#[derive(Serialize)]
pub struct PleStreamSummary {
    active: bool,
    mode: &'static str,
    disk_table_bytes: u64,
    streamed_table_bytes: u64,
    resident_table_bytes: u64,
    cache_limit_bytes: usize,
    cache_allocated_bytes: usize,
    hits: u64,
    misses: u64,
}

pub struct TextModel {
    native: NonNull<c_void>,
    routing: KernelRouting,
    vocab_size: usize,
    max_context: usize,
    spatial_merge_size: usize,
    kind: ModelKind,
    ple_tables: Option<Box<EngramStreamEngine>>,
    ple_table_meta: Option<PleTableMeta>,
    glm_embedding: Option<Box<GlmStreamEmbed>>,
    text_embedding: Option<Box<StreamEmbed>>,
    deepseek_engram: Option<Box<DeepSeekEngram>>,
    stream_mode: StreamMode,
    low_watermark_bytes: u64,
    #[cfg(test)]
    ignore_live_host_pressure: bool,
    has_standby_tables: bool,
    /// Set while the streamed tables serve reads. It is shared with [`StreamingWeights`].
    resident_tables_evicted: Arc<AtomicBool>,
    loaded_weight_bytes: u64,
    streamed_table_bytes: u64,
    evicted_table_bytes: AtomicU64,
    last_memory_probe_ns: AtomicU64,
    last_kv_probe_bucket: AtomicU64,
    glm_prefill_width: Option<usize>,
    streams: usize,
    mtp: bool,
    policy_cap_bytes: Option<u64>,
    /// The DeepSeek fingerprint, which the loader computes from its pinned shards.
    source_weight_fingerprint: Option<[u8; 32]>,
    /// The checkpoint files every other loader read, which name the source weights.
    source: Option<Arc<PinnedSource>>,
    effective_weight_fingerprint: [u8; 32],
    has_bos_sink_guard: bool,
    /// Prefill leaves the upper DeepSeek layers of the last chunks for a later replay.
    defers_prefill: bool,
    _allocator_lease: Option<crate::governor::WiredLease<'static>>,
}

pub(crate) const DENSE_MTP_ROOTS: [&str; 4] =
    ["language_model.mtp.", "mtp.", "model.mtp.", "model.language_model.mtp."];

/// Which families load their MTP head whenever the checkpoint ships one.
#[derive(Clone, Copy, PartialEq, Eq)]
struct AutoMtp {
    dense: bool,
    flash: bool,
}

impl AutoMtp {
    const OFF: Self = Self { dense: false, flash: false };
}

/// Optional controls for loading a text checkpoint.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TextLoadOptions {
    /// Tighter resident-weight cap from the caller policy or device wired limit.
    pub policy_cap_bytes: Option<u64>,
    /// Hard resident-weight byte budget enforced by the wired pool or caller cap.
    pub wired_model_limit_bytes: Option<u64>,
    /// Honor a preflight decision to stream streamable tables from disk even if host pressure
    /// relaxes before the load runs.
    pub force_stream_tables: bool,
}

#[derive(Clone, Copy)]
enum LoadMode {
    Any,
    Batch(usize),
}

impl LoadMode {
    fn streams(self) -> usize {
        match self {
            Self::Batch(n) => n.max(1),
            Self::Any => 1,
        }
    }
}

/// Checks the files behind the streamed tables of one model from any thread. The default
/// value has no streamed files and always passes.
#[derive(Clone, Default)]
pub struct StreamingWeights {
    engram: Option<Arc<StreamGuard>>,
    guards: Vec<Arc<StreamGuard>>,
    streaming: Arc<AtomicBool>,
}

impl StreamingWeights {
    /// Fail once a streamed weight file differs from the one the model loaded. The failure is
    /// permanent for the model. Tables that are still resident do not depend on their files.
    pub fn verify(&self) -> Result<(), TextError> {
        if let Some(engram) = &self.engram {
            engram.verify_all().map_err(|err| TextError::other(err.to_string()))?;
        }
        if !self.streaming.load(Ordering::Acquire) {
            return Ok(());
        }
        for guard in &self.guards {
            guard.verify_all().map_err(|err| TextError::other(err.to_string()))?;
        }
        Ok(())
    }
}

fn validate_dflash2_sampling(spec: &SamplingSpec, allow_greedy_constrained: bool) -> Result<(), TextError> {
    let greedy_constrained = allow_greedy_constrained
        && spec.temperature.is_finite()
        && spec.temperature == 0.0
        && spec.presence_penalty == 0.0;
    if !spec.supports_dflash2() && !greedy_constrained {
        return Err(TextError::other(
            "invalid or constrained DFlash2 sampling".into(),
        ));
    }
    Ok(())
}

#[repr(C)]
struct NativeGreedyGrammarOracle {
    ctx: *mut c_void,
    check_and_advance: extern "C" fn(*mut c_void, i32, u32) -> bool,
    fill_mask: extern "C" fn(*mut c_void, i32, *mut u32, usize) -> bool,
    advance_token: extern "C" fn(*mut c_void, i32, u32) -> bool,
}

struct GrammarOracleState<'a> {
    constraint: &'a mut crate::grammar::Constraint,
}

extern "C" fn grammar_oracle_check_and_advance(ctx: *mut c_void, _row: i32, token: u32) -> bool {
    if ctx.is_null() {
        return false;
    }
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let state = unsafe { &mut *(ctx as *mut GrammarOracleState<'_>) };
        state.constraint.advance(token).is_ok()
    }))
    .unwrap_or(false)
}

extern "C" fn grammar_oracle_fill_mask(
    ctx: *mut c_void,
    _row: i32,
    out_words: *mut u32,
    word_count: usize,
) -> bool {
    if ctx.is_null() || out_words.is_null() {
        return false;
    }
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let state = unsafe { &*(ctx as *const GrammarOracleState<'_>) };
        let mask = state.constraint.mask();
        if mask.words.len() > word_count {
            return false;
        }
        let dst = unsafe { std::slice::from_raw_parts_mut(out_words, word_count) };
        let copy = mask.words.len();
        dst[..copy].copy_from_slice(&mask.words[..copy]);
        if copy < word_count {
            dst[copy..].fill(0);
        }
        true
    }))
    .unwrap_or(false)
}

extern "C" fn grammar_oracle_advance_token(ctx: *mut c_void, _row: i32, token: u32) -> bool {
    if ctx.is_null() {
        return false;
    }
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let state = unsafe { &mut *(ctx as *mut GrammarOracleState<'_>) };
        state.constraint.advance(token).is_ok()
    }))
    .unwrap_or(false)
}

fn make_grammar_oracle(state: &mut GrammarOracleState<'_>) -> NativeGreedyGrammarOracle {
    NativeGreedyGrammarOracle {
        ctx: (state as *mut GrammarOracleState<'_>).cast(),
        check_and_advance: grammar_oracle_check_and_advance,
        fill_mask: grammar_oracle_fill_mask,
        advance_token: grammar_oracle_advance_token,
    }
}

fn dflash2_batch_plan(mut plans: impl Iterator<Item = Plan>) -> Plan {
    let plan = plans.next().unwrap_or(Plan::EXACT);
    if plans.all(|other| other == plan) { plan } else { Plan::EXACT }
}

#[cfg(test)]
#[derive(Clone, Copy)]
struct GgufTestMemory {
    host: u64,
    limits: [u64; 4],
    cache_bytes: usize,
}

#[cfg(test)]
thread_local! {
    // The small GGUF readout fixture exercises weight loading at a reduced vocabulary.
    static GGUF_TEST_SMALL_VOCAB: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static GGUF_TEST_MEMORY: std::cell::Cell<Option<GgufTestMemory>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum GgufTestCacheEvent { WarmReplace, ColdReplace, NoSavedFd, MissingNorm }

#[cfg(test)]
thread_local! {
    static GGUF_TEST_CACHE_EVENT: std::cell::Cell<Option<GgufTestCacheEvent>> = const { std::cell::Cell::new(None) };
    static GGUF_TEST_REPLACEMENT_INODE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn gguf_test_cache_event(path: &Path, event: GgufTestCacheEvent) -> bool {
    use std::os::unix::fs::MetadataExt;
    if GGUF_TEST_CACHE_EVENT.get() != Some(event) { return false; }
    GGUF_TEST_CACHE_EVENT.set(None);
    if event != GgufTestCacheEvent::NoSavedFd {
        let replacement = path.with_extension("replacement");
        fs::copy(path, &replacement).unwrap();
        fs::rename(replacement, path).unwrap();
        GGUF_TEST_REPLACEMENT_INODE.set(fs::metadata(path).unwrap().ino());
    }
    true
}

impl TextModel {
    /// Load the indexed MLX safetensors checkpoint and its affine quantization settings.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, TextError> {
        Self::load_checkpoint(path.as_ref(), LoadMode::Any, false, AutoMtp::OFF, |_| Ok(()))
    }

    #[cfg(test)]
    fn load_with_wired_limits(
        path: impl AsRef<Path>,
        wired_limits_override: Option<[u64; 4]>,
    ) -> Result<Self, TextError> {
        let path = path.as_ref();
        let checkpoint = gguf::is_gguf(path).then(|| gguf::Checkpoint::open(path)).transpose()?;
        let convert = quant_convert::Options::default();
        finish_steps(Self::load_checkpoint_steps_with_limits(
            path,
            LoadMode::Any,
            false,
            AutoMtp::OFF,
            TextLoadOptions::default(),
            |_| Ok(()),
            checkpoint.as_ref(),
            &convert,
            true,
            Self::checkpoint_want_mtp(false, AutoMtp::OFF),
            wired_limits_override,
        ))
    }

    /// Load a Qwen3.8-27B (`language_model.mtp.*`) or Flash-Next (`mtp.*`) checkpoint
    /// with its draft head.
    pub fn load_mtp(path: impl AsRef<Path>) -> Result<Self, TextError> {
        Self::load_checkpoint(path.as_ref(), LoadMode::Any, true, AutoMtp::OFF, |_| Ok(()))
    }

    /// Whether sessions can draft with the native MTP head.
    pub fn mtp_loaded(&self) -> bool {
        self.mtp
    }

    /// Inspect a target checkpoint directory or GGUF header for DFlash2 compatibility before loading weights.
    pub fn probe_dflash2_target(
        path: &Path,
    ) -> Result<(ModelKind, crate::dflash2::TargetArchSpec), TextError> {
        if !path.is_file() && crate::nemochonk_loader::is_nemochonk_dir(path) {
            return Err(TextError::other(
                "external DFlash2 drafting is not supported for NemoChonk checkpoints".into(),
            ));
        }
        let raw: serde_json::Value = if path.is_file() {
            gguf::Checkpoint::open(path)?.config()?
        } else {
            read_json(&path.join("config.json"))?
        };
        if crate::inkling2_loader::Inkling2Config::recognizes(&raw) {
            let cfg = crate::inkling2_loader::Inkling2Config::from_config(&raw)
                .map_err(TextError::other)?;
            let text = &cfg.text_config;
            let topology = &text.loop_config;
            let num_visits = text.num_hidden_layers
                + (topology.num_passes - 1) * (topology.core_end - topology.core_start);
            return Ok((
                ModelKind::Inkling2,
                crate::dflash2::TargetArchSpec {
                    model_type: "inkling2_loop".into(),
                    hidden_size: text.hidden_size,
                    vocab_size: text.vocab_size,
                    num_hidden_layers: text.num_hidden_layers,
                    max_position_embeddings: text.model_max_length,
                    hc_streams: 1,
                    tap_layer_limit: Some(num_visits + 1),
                    unpadded_vocab_size: Some(text.unpadded_vocab_size),
                },
            ));
        }
        if crate::ernie55_loader::Ernie55Config::recognizes(&raw)
            || crate::bailing_loader::BailingConfig::recognizes(&raw)
            || DeepSeek41Config::recognizes(&raw)
            || raw.get("model_type").and_then(serde_json::Value::as_str) == Some("glm5_next")
        {
            return Err(TextError::other(
                "external DFlash2 drafting supports only Qwen4, Flash-Next, Qwen3.8-27B, and Inkling-2".into(),
            ));
        }
        let cfg: Config = serde_json::from_value(raw)
            .map_err(|err| file_error(&path.join("config.json"), err))?;
        let family = cfg.family()?;
        let spec = crate::dflash2::TargetArchSpec {
            model_type: cfg.model_type,
            hidden_size: cfg.text_config.hidden_size,
            vocab_size: cfg.text_config.vocab_size,
            num_hidden_layers: cfg.text_config.num_hidden_layers,
            max_position_embeddings: cfg.text_config.max_position_embeddings,
            hc_streams: if family == ModelFamily::Dense27B {
                1
            } else if cfg.text_config.flash.hc_count > 0 {
                cfg.text_config.flash.hc_count
            } else {
                4
            },
            tap_layer_limit: None,
            unpadded_vocab_size: None,
        };
        Ok((family.kind(), spec))
    }

    /// Check whether this model can use the DeepSeek-V4.1 NAX prefill plans.
    pub fn has_dsv41_prefill_nax(&self) -> bool {
        self.kind == ModelKind::DeepSeek41 && crate::session_cache::is_nax_available()
    }

    /// Check whether this model can use the NAX verify projection.
    pub fn has_nax_verify(&self) -> bool {
        unsafe { vf_text_model_has_nax_verify(self.native.as_ptr()) }
    }

    /// Check whether this model can use the NAX BF16 decode SDPA kernel.
    pub fn has_nax_sdpa(&self) -> bool {
        unsafe { vf_text_model_has_nax_sdpa(self.native.as_ptr()) }
    }

    /// Whether this Qwen27 target and its loaded DFlash2 draft admit eight-row NAX projections.
    pub fn has_qwen27_dflash2_nax_qmv(&self) -> bool {
        unsafe { vf_text_model_has_qwen27_dflash2_nax_qmv(self.native.as_ptr()) }
    }

    /// Check whether the native MTP verifier can return committed-row probabilities.
    pub fn supports_observed_mtp(&self) -> bool {
        !matches!(self.kind, ModelKind::Bailing | ModelKind::Glm53)
    }

    /// Whether an external DFlash2 draft model is attached.
    pub fn dflash2_loaded(&self) -> bool {
        unsafe { vf_text_model_has_dflash2(self.native.as_ptr()) }
    }

    /// Load a validated external DFlash2 safetensors draft checkpoint onto this model once.
    pub fn load_dflash2(
        &mut self,
        manifest: crate::dflash2::DFlash2Manifest,
        quant: crate::dflash2::DraftQuant,
        target: &crate::dflash2::TargetArchSpec,
    ) -> Result<LoadedDFlash2, TextError> {
        if self.dflash2_loaded() {
            return Err(TextError::other("external DFlash2 draft is already loaded".into()));
        }
        if self.mtp {
            return Err(TextError::other(
                "external DFlash2 draft cannot be combined with built-in MTP".into(),
            ));
        }
        if !matches!(
            self.kind,
            ModelKind::FlashNext | ModelKind::Qwen4Moe35B | ModelKind::Qwen27 | ModelKind::Inkling2
        ) {
            return Err(TextError::other(
                "external DFlash2 drafting supports only Qwen4, Flash-Next, Qwen3.8-27B, and Inkling-2".into(),
            ));
        }
        let tap_adapter = crate::dflash2::check_target_compatibility(&manifest.config, target)
            .map_err(TextError::other)?;
        let path_c = cstring(manifest.safetensors_path.as_os_str().as_bytes())?;
        let target_layers: Vec<i32> = manifest
            .config
            .target_layer_ids
            .iter()
            .map(|&id| id as i32)
            .collect();
        let cfg = &manifest.config;
        let mut resident_bytes = 0u64;
        native_call(|err, cap| unsafe {
            vf_text_model_load_dflash2(
                self.native.as_ptr(),
                path_c.as_ptr(),
                cfg.num_hidden_layers as i32,
                cfg.block_size as i32,
                cfg.hidden_size as i32,
                cfg.intermediate_size as i32,
                cfg.num_attention_heads as i32,
                cfg.num_key_value_heads as i32,
                cfg.head_dim as i32,
                cfg.sliding_window as i32,
                cfg.conv_kernel_size as i32,
                cfg.conv_group_size as i32,
                cfg.selector_rank as i32,
                cfg.selector_top_k as i32,
                cfg.vocab_size as i32,
                cfg.valid_vocab_size.unwrap_or(0) as i32,
                cfg.mask_token_id as i32,
                cfg.max_position_embeddings as i32,
                cfg.rope_theta as f32,
                cfg.rms_norm_eps as f32,
                cfg.final_logit_softcapping.unwrap_or(0.0) as f32,
                cfg.is_causal,
                target_layers.as_ptr(),
                target_layers.len(),
                tap_adapter.as_u8(),
                quant.as_u8(),
                &mut resident_bytes,
                err,
                cap,
            )
        })?;
        self.loaded_weight_bytes = self.loaded_weight_bytes.saturating_add(resident_bytes);
        Ok(LoadedDFlash2 {
            manifest,
            quant,
            tap_adapter,
            resident_bytes,
        })
    }

    /// Group the prefill segments available to the scheduler.
    pub fn prefill_batch_enabled(&self) -> bool {
        self.kind != ModelKind::Qwen27
            || env::var_os("VESPERFORGE_QWEN27_PREFILL_BATCH").is_none_or(|v| v != "0")
    }

    /// Run one ordered cohort and report each session's chunks and optional seed.
    /// An `exact` session runs its own chunks on the model's grid.
    pub fn prefill_cohort(
        &self,
        sessions: &mut [&mut TextSession<'_>],
    ) -> Result<Vec<CohortPrefill>, TextError> {
        self.prefill_cohort_with_order(sessions, CohortOrder::LongestRemaining)
    }

    /// Run one cohort step with the requested lane order.
    pub fn prefill_cohort_with_order(
        &self,
        sessions: &mut [&mut TextSession<'_>],
        order: CohortOrder,
    ) -> Result<Vec<CohortPrefill>, TextError> {
        self.prefill_cohort_until(sessions, order, None).map(|outcomes| outcomes.expect("a step without a pause"))
    }

    /// Run one cohort step that `until` can stop between two layers. A stopped step returns
    /// `None` and holds its trunk in [`PrefillUntil::pause`]. Call again with the same sessions in
    /// the same order to run the rest. Only DeepSeek-V4.1 steps stop.
    pub fn prefill_cohort_until(
        &self,
        sessions: &mut [&mut TextSession<'_>],
        order: CohortOrder,
        until: Option<PrefillUntil<'_>>,
    ) -> Result<Option<Vec<CohortPrefill>>, TextError> {
        self.prefill_cohort_until_sampled(sessions, order, until, None)
    }

    /// Like [`Self::prefill_cohort_until`], drawing each finishing lane's seed token through its
    /// own sampling spec and optional grammar mask.
    pub fn prefill_cohort_until_sampled(
        &self,
        sessions: &mut [&mut TextSession<'_>],
        order: CohortOrder,
        until: Option<PrefillUntil<'_>>,
        sampling: Option<&[(&SamplingSpec, Option<&[u32]>)]>,
    ) -> Result<Option<Vec<CohortPrefill>>, TextError> {
        self.prefill_cohort_until_sampled_with_cap(sessions, order, until, sampling, None)
    }

    /// Like [`Self::prefill_cohort_until_sampled`], with an optional per-lane chunk cap applied
    /// on non-yieldable certified-default lanes while decode lanes wait.
    pub(crate) fn prefill_cohort_until_sampled_with_cap(
        &self,
        sessions: &mut [&mut TextSession<'_>],
        order: CohortOrder,
        until: Option<PrefillUntil<'_>>,
        sampling: Option<&[(&SamplingSpec, Option<&[u32]>)]>,
        max_segment_cap: Option<usize>,
    ) -> Result<Option<Vec<CohortPrefill>>, TextError> {
        self.validate_prefill_cohort(sessions)?;
        if let Some(sampling) = sampling {
            if sampling.len() != sessions.len() {
                return Err(TextError::other("cohort sampling count must match sessions".into()));
            }
            for (session, &(spec, mask)) in sessions.iter().zip(sampling) {
                if spec.temperature > 0.0 || mask.is_some() {
                    let abs_pos = session.pending_prefill.as_ref().expect("validated prefill").tokens.len() as u64;
                    session.validate_sampling_inputs(spec, abs_pos, mask, None)?;
                }
            }
        }
        let exact = |s: &TextSession<'_>| s.precision_mode == PrecisionMode::Exact;
        if sessions.len() == 1 || !sessions.iter().any(|s| exact(s)) {
            return self.prefill_cohort_lanes(sessions, order, until, sampling, max_segment_cap);
        }
        let run: Vec<usize> = if exact(sessions[0]) {
            vec![0]
        } else {
            (0..sessions.len()).filter(|&lane| !exact(&*sessions[lane])).collect()
        };
        let filtered_sampling: Option<Vec<(&SamplingSpec, Option<&[u32]>)>> = sampling.map(|sampling| {
            run.iter().map(|&lane| sampling[lane]).collect()
        });
        let mut group: Vec<&mut TextSession<'_>> = sessions
            .iter_mut()
            .enumerate()
            .filter(|(lane, _)| run.contains(lane))
            .map(|(_, session)| &mut **session)
            .collect();
        let Some(ran) = self.prefill_cohort_lanes(
            &mut group,
            order,
            until,
            filtered_sampling.as_deref(),
            max_segment_cap,
        )? else {
            return Ok(None);
        };
        let mut outcomes = vec![CohortPrefill::default(); sessions.len()];
        for (lane, outcome) in run.into_iter().zip(ran) {
            outcomes[lane] = outcome;
        }
        Ok(Some(outcomes))
    }

    fn validate_prefill_cohort(&self, sessions: &[&mut TextSession<'_>]) -> Result<(), TextError> {
        let plan = sessions.first().ok_or_else(|| TextError::other("empty prefill cohort".into()))?.plan;
        if sessions.iter().any(|s| s.has_media_prefill()) {
            return Err(TextError::other("cohort prefill does not accept sessions with vision spans".into()));
        }
        if sessions.len() > MAX_PREFILL_LANES || sessions.iter().any(|s| {
            !std::ptr::eq(s.model, self) || s.plan.for_prefill() != plan.for_prefill() || s.pending_prefill.is_none()
        }) {
            return Err(TextError::other("cohort prefill needs up to four pending sessions with one plan".into()));
        }
        Ok(())
    }

    /// Whether prefill defers work that a change of the cohort's lanes forces it to replay.
    pub fn defers_prefill(&self) -> bool {
        self.defers_prefill
    }

    fn cohort_layout_for_sessions(
        &self,
        sessions: &[&TextSession<'_>],
        order: CohortOrder,
        max_segment_cap: Option<usize>,
    ) -> Result<(Vec<(usize, std::ops::Range<usize>)>, usize), TextError> {
        let (rounds, rows, max_segment) = match self.kind() {
            ModelKind::DeepSeek41 => {
                let chunk = self.deepseek_engram.as_ref()
                    .ok_or_else(|| TextError::other("DeepSeek Engram is unavailable".into()))?
                    .rows_per_lane(sessions.len());
                (1, 4096.max(chunk.saturating_mul(sessions.len())), chunk)
            }
            ModelKind::Inkling2 => (1, 4096, inkling2_prefill_chunk()),
            ModelKind::Ernie55 => (1, ernie55_cohort_rows(host_memory_bytes()), 1024),
            ModelKind::Bailing => {
                // Offline cohorts take the host's prefill chunk: 4096 at 128 GiB and above, 1024 below.
                let seg = if sessions.len() > 1 && order == CohortOrder::Fair {
                    2048
                } else {
                    bailing_prefill_chunk(host_memory_bytes())
                };
                (1, 4096, seg)
            }
            ModelKind::Glm53 => {
                let seg = self.glm_prefill_width.unwrap_or(1024).clamp(1024, 2048);
                ((4096 / seg).max(1), 4096, seg)
            }
            ModelKind::FlashNext | ModelKind::Qwen4Moe35B => flash_cohort_limits(
                flash_prefill_chunk_for_cores(
                    self.kind(),
                    env::var_os("VESPERFORGE_FLASH_PREFILL_CHUNK").as_deref(),
                    host_memory_bytes(),
                    sessions.len(),
                    device_gpu_cores(),
                ),
                env::var_os("VESPERFORGE_FLASH_COHORT_ROWS").as_deref(),
                env::var_os("VESPERFORGE_FLASH_COHORT_SEG").as_deref(),
            ),
            ModelKind::Qwen27 => {
                let rows = qwen_cohort_rows(env::var_os("VESPERFORGE_QWEN_COHORT_ROWS").as_deref());
                (1, rows, 1024)
            }
            ModelKind::Moss => unreachable!("MOSS has no text sessions"),
            ModelKind::NemoChonk => (1, 4096, 1024),
        };
        let all_certified = sessions
            .iter()
            .all(|s| !s.has_media_prefill() && s.precision_mode.allows_certified_defaults());
        let (rounds, rows, max_segment) = concurrent_cohort_limits(
            self.kind(),
            sessions.len(),
            rounds,
            rows,
            max_segment,
            all_certified,
            max_segment_cap,
        );
        let pending: Vec<_> = sessions.iter().map(|s| s.pending_prefill.as_ref().unwrap()).collect();
        let mut layout = if order == CohortOrder::Fair {
            fair_cohort_layout(self.kind, &pending, rounds, rows, max_segment, self.is_flash_next())
        } else if self.kind == ModelKind::DeepSeek41 {
            deepseek_cohort_layout(&pending, max_segment)
        } else if matches!(
            self.kind(),
            ModelKind::FlashNext | ModelKind::Qwen4Moe35B | ModelKind::Qwen27 | ModelKind::Glm53 | ModelKind::Bailing | ModelKind::Inkling2 | ModelKind::Ernie55 | ModelKind::NemoChonk
        )
            && pending.len() >= 2
            && pending.iter().all(|p| matches!(p.schedule, PrefillChunks::Full(width) if width >= 1024))
            && env::var_os("VESPERFORGE_FLASH_COHORT_ROWS").is_none()
            && env::var_os("VESPERFORGE_QWEN_COHORT_ROWS").is_none()
        {
            flash_cohort_tail_layout(&pending, max_segment).unwrap_or_else(|| {
                cohort_layout_with_max(&pending, rounds, rows, max_segment, self.is_flash_next())
            })
        } else {
            cohort_layout_with_max(&pending, rounds, rows, max_segment, self.is_flash_next())
        };
        if self.kind == ModelKind::DeepSeek41 {
            // Keep DeepSeek multi-lane calls in a stable session order across round-robin
            // scheduler rotations so dual-table Engram lookahead (`pending.rows == rows`)
            // and ConeCohort lane identity stay aligned on every steady-state chunk.
            layout.sort_by_key(|&(lane, _)| sessions[lane].native.as_ptr() as usize);
        }
        Ok((layout, max_segment))
    }

    /// Compute the exact total rows each session in `sessions` will append during the next
    /// cohort step under `order`.
    pub(crate) fn plan_cohort_lane_rows(
        &self,
        sessions: &[&TextSession<'_>],
        order: CohortOrder,
    ) -> Result<Vec<usize>, TextError> {
        self.plan_cohort_lane_rows_with_cap(sessions, order, None)
    }

    /// Compute the exact total rows each session in `sessions` will append during the next
    /// cohort step under `order` and an optional concurrent chunk cap.
    pub(crate) fn plan_cohort_lane_rows_with_cap(
        &self,
        sessions: &[&TextSession<'_>],
        order: CohortOrder,
        max_segment_cap: Option<usize>,
    ) -> Result<Vec<usize>, TextError> {
        let (layout, _) = self.cohort_layout_for_sessions(sessions, order, max_segment_cap)?;
        let mut added = vec![0usize; sessions.len()];
        for (lane, range) in layout {
            if let Some(slot) = added.get_mut(lane) {
                *slot = slot.saturating_add(range.len());
            }
        }
        Ok(added)
    }

    fn prefill_cohort_lanes(
        &self,
        sessions: &mut [&mut TextSession<'_>],
        order: CohortOrder,
        mut until: Option<PrefillUntil<'_>>,
        sampling: Option<&[(&SamplingSpec, Option<&[u32]>)]>,
        max_segment_cap: Option<usize>,
    ) -> Result<Option<Vec<CohortPrefill>>, TextError> {
        let resumed = until.as_ref().is_some_and(|until| until.pause.is_active());
        if let Some(until) = until.as_ref().filter(|_| resumed)
            && !until.pause.matches(self, sessions)
        {
            return Err(TextError::other("a stopped prefill step needs the sessions of its first call".into()));
        }
        let plan = sessions.first().ok_or_else(|| TextError::other("empty prefill cohort".into()))?.plan;
        let (mut layout, max_segment) = {
            let session_refs: Vec<&TextSession<'_>> = sessions.iter().map(|s| &**s).collect();
            self.cohort_layout_for_sessions(&session_refs, order, max_segment_cap)?
        };
        let pending: Vec<_> = sessions.iter().map(|s| s.pending_prefill.as_ref().unwrap()).collect();
        if let Some(until) = until.as_mut().filter(|_| resumed) {
            layout.clone_from(&until.pause.layout);
            // Another session can move the reader past this step or cancel its reads. Between the
            // two tables the step then needs a generation of its own for the second one. The read
            // of the first table starts a generation, and a step past both tables reads nothing.
            if let Some(engram) = &self.deepseek_engram
                && engram.generation.load(Ordering::Relaxed) != until.pause.generation
                && unsafe {
                    vf_dsv41_prefill_pause_next_table(until.pause.native, sessions[0].native.as_ptr())
                } == 1
            {
                let generation = engram.generation.fetch_add(1, Ordering::Relaxed) + 1;
                // The rows that the other session queued for its next chunk do not match.
                engram.rows.discard_prefetch(1, generation);
            }
        }
        // On admission, account for the pending prompts as a cohort. Later calls
        // only charge the new slabs needed by this dispatch.
        let growth = if pending.iter().any(|p| p.cursor == 0) {
            sessions.iter().zip(&pending)
                .map(|(s, p)| s.projected_kv_growth(p.cursor, p.tokens.len()))
                .sum()
        } else {
            layout.iter()
                .map(|(lane, r)| sessions[*lane].projected_kv_growth(r.start, r.end))
                .sum()
        };
        let projected_tokens = layout.iter().map(|(_, r)| r.end).max().unwrap_or(0);
        if !resumed {
            self.maybe_evict_resident_tables(false, projected_tokens, growth)?;
        }
        let segments: Vec<_> = layout.iter().map(|(lane, range)| {
            let p = pending[*lane];
            NativeCohortSegment {
                session: sessions[*lane].native.as_ptr(),
                tokens: p.tokens[range.start..].as_ptr(),
                positions: p.positions[range.start..].as_ptr().cast(),
                rows: range.len() as u32,
                flags: u32::from(range.end == p.tokens.len())
                    | if self.kind == ModelKind::DeepSeek41 && p.remaining() <= crate::text_engine::PREFILL_SHORT_TOKENS {
                        COHORT_KEEP_CONES
                    } else {
                        0
                    },
            }
        }).collect();
        let mut seeds = vec![0; segments.len()];
        let mut seg_params = Vec::new();
        let mut seg_masks = Vec::new();
        let mut seg_mask_words = Vec::new();
        let any_sampled_seed = sampling.is_some_and(|sampling| {
            layout.iter().any(|&(lane, ref range)| {
                let p = pending[lane];
                let (spec, mask) = sampling[lane];
                range.end == p.tokens.len() && (spec.temperature > 0.0 || mask.is_some())
            })
        });
        if let Some(sampling) = sampling.filter(|_| any_sampled_seed) {
            seg_params.reserve(layout.len());
            seg_masks.reserve(layout.len());
            seg_mask_words.reserve(layout.len());
            for &(lane, ref range) in &layout {
                let p = pending[lane];
                let (spec, mask) = sampling[lane];
                let abs_pos = p.tokens.len() as u64;
                if range.end == p.tokens.len() && (spec.temperature > 0.0 || mask.is_some()) {
                    let params = sessions[lane].sampling_params(spec, abs_pos, mask, None)?;
                    seg_params.push(params);
                    seg_masks.push(mask.map_or(std::ptr::null(), <[u32]>::as_ptr));
                    seg_mask_words.push(mask.map_or(0, <[u32]>::len));
                } else {
                    seg_params.push(SampleParams::new(&SamplingSpec::default(), abs_pos));
                    seg_masks.push(std::ptr::null());
                    seg_mask_words.push(0);
                }
            }
        }
        let params_ptr = if any_sampled_seed { seg_params.as_ptr() } else { std::ptr::null() };
        let masks_ptr = if any_sampled_seed { seg_masks.as_ptr() } else { std::ptr::null() };
        let mask_words_ptr = if any_sampled_seed { seg_mask_words.as_ptr() } else { std::ptr::null() };
        let _inkling2_remaining = (self.kind == ModelKind::Inkling2).then(|| {
            let remaining: Vec<i32> = layout
                .iter()
                .map(|(lane, range)| {
                    let p = pending[*lane];
                    let limit = p.stop.filter(|&at| range.end <= at).unwrap_or(p.tokens.len());
                    limit.saturating_sub(range.end).min(i32::MAX as usize) as i32
                })
                .collect();
            inkling2_runtime::PrefillRemainingGuard::new(&remaining)
        });
        let result = {
            let _ple_lookahead = self.is_flash_next().then(|| {
                let lookahead = cohort_ple_lookahead(&layout, &pending, max_segment);
                PlePrefillLookaheadGuard::new(&lookahead)
            });
            native_call(|error, capacity| unsafe {
                if self.kind == ModelKind::DeepSeek41 {
                    let lookahead: Vec<_> = layout.iter().map(|(lane, range)| {
                        let p = pending[*lane];
                        DeepSeekLookahead {
                            tokens: p.tokens[range.end..].as_ptr(),
                            rows: p.deepseek_chunk(range.end, max_segment).len(),
                        }
                    }).collect();
                    let (poll, context, paused) = match &mut until {
                        Some(until) => (
                            Some(poll_prefill as unsafe extern "C" fn(*mut c_void) -> bool),
                            (&raw mut until.poll).cast(),
                            &raw mut until.pause.native,
                        ),
                        None => (None, std::ptr::null_mut(), std::ptr::null_mut()),
                    };
                    vf_dsv41_cohort_prefill_p(segments.as_ptr(), lookahead.as_ptr(), segments.len(),
                                             seeds.as_mut_ptr(), params_ptr, masks_ptr, mask_words_ptr,
                                             plan.for_prefill().bits(),
                                             poll, context, paused, error, capacity)
                } else {
                    vf_text_cohort_prefill_p(segments.as_ptr(), segments.len(), seeds.as_mut_ptr(),
                                            params_ptr, masks_ptr, mask_words_ptr,
                                            plan.for_prefill().bits(), error, capacity)
                }
            })
        };
        if let Err(error) = result {
            if let Some(engram) = &self.deepseek_engram {
                engram.cancel();
            }
            // A failed native step may have advanced some caches. Require a new prefill.
            for session in sessions {
                session.pending_prefill = None;
            }
            return Err(error);
        }
        if let Some(until) = until.filter(|until| until.pause.is_active()) {
            until.pause.model = self;
            until.pause.sessions = sessions.iter()
                .map(|s| (s.native.as_ptr(), s.pending_prefill.as_ref().expect("validated prefill").cursor))
                .collect();
            until.pause.layout = layout;
            until.pause.generation = self.deepseek_engram.as_ref()
                .map_or(0, |engram| engram.generation.load(Ordering::Relaxed));
            return Ok(None);
        }
        let mut outcomes = vec![CohortPrefill::default(); sessions.len()];
        for ((lane, range), seed) in layout.into_iter().zip(seeds) {
            let session = &mut sessions[lane];
            let pending = session.pending_prefill.as_mut().expect("validated prefill");
            pending.cursor = range.end;
            outcomes[lane].chunks.push(range.len());
            if range.end == pending.tokens.len() {
                let pending = session.pending_prefill.take().expect("complete prefill");
                session.complete_prefill(range.end, pending.next_position);
                outcomes[lane].seed = Some(seed);
            }
        }
        Ok(Some(outcomes))
    }

    /// Load a model for the shared text batch entry point.
    pub fn load_batch(path: impl AsRef<Path>) -> Result<Self, TextError> {
        Self::load_batch_with(path, |_| Ok(()))
    }

    /// Configure the model-family allocator after validation and before loading weights.
    pub fn load_batch_with(
        path: impl AsRef<Path>,
        before_weights: impl FnOnce(bool) -> std::io::Result<()>,
    ) -> Result<Self, TextError> {
        Self::load_batch_streams_with(path, 1, before_weights)
    }

    /// Configure the model-family allocator for `streams` concurrent batch lanes.
    pub fn load_batch_streams_with(
        path: impl AsRef<Path>,
        streams: usize,
        before_weights: impl FnOnce(bool) -> std::io::Result<()>,
    ) -> Result<Self, TextError> {
        Self::load_batch_streams_with_options(
            path,
            streams,
            &quant_convert::Options::default(),
            before_weights,
        )
    }

    /// Like [`Self::load_batch_streams_with`], using explicit conversion [`quant_convert::Options`].
    pub fn load_batch_streams_with_options(
        path: impl AsRef<Path>,
        streams: usize,
        convert: &quant_convert::Options,
        before_weights: impl FnOnce(bool) -> std::io::Result<()>,
    ) -> Result<Self, TextError> {
        Self::load_checkpoint_source_with_options(
            path.as_ref(),
            LoadMode::Batch(streams),
            false,
            AutoMtp::OFF,
            TextLoadOptions::default(),
            before_weights,
            None,
            convert,
            true,
            None,
        )
    }

    pub(crate) fn load_batch_streams_plain_with_options(
        path: impl AsRef<Path>,
        streams: usize,
        convert: &quant_convert::Options,
        before_weights: impl FnOnce(bool) -> std::io::Result<()>,
    ) -> Result<Self, TextError> {
        let gguf = gguf::is_gguf(path.as_ref())
            .then(|| gguf::Checkpoint::open(path.as_ref()))
            .transpose()?;
        Self::load_checkpoint_source_with_options(
            path.as_ref(),
            LoadMode::Batch(streams),
            false,
            AutoMtp::OFF,
            TextLoadOptions::default(),
            before_weights,
            gguf.as_ref(),
            convert,
            true,
            Some(false),
        )
    }

    /// Load a batch checkpoint, opportunistic native MTP for Dense Qwen when available.
    pub fn load_batch_auto_mtp(
        path: impl AsRef<Path>,
        before_weights: impl FnOnce(bool) -> std::io::Result<()>,
    ) -> Result<Self, TextError> {
        Self::load_checkpoint_with_options(
            path.as_ref(),
            LoadMode::Batch(1),
            false,
            AutoMtp { dense: true, flash: false },
            &quant_convert::Options::default(),
            before_weights,
        )
    }

    /// Load a batch checkpoint with opportunistic native MTP: Dense Qwen when `dense` and
    /// Flash-Next when `flash` is set, whenever the checkpoint ships the head.
    pub fn load_batch_auto_mtp_with(
        path: impl AsRef<Path>,
        dense: bool,
        flash: bool,
        before_weights: impl FnOnce(bool) -> std::io::Result<()>,
    ) -> Result<Self, TextError> {
        Self::load_batch_streams_auto_mtp_with(path, 1, dense, flash, before_weights)
    }

    /// Stream-aware variant of [`Self::load_batch_auto_mtp_with`].
    pub fn load_batch_streams_auto_mtp_with(
        path: impl AsRef<Path>,
        streams: usize,
        dense: bool,
        flash: bool,
        before_weights: impl FnOnce(bool) -> std::io::Result<()>,
    ) -> Result<Self, TextError> {
        Self::load_batch_streams_auto_mtp_with_options(
            path,
            streams,
            dense,
            flash,
            &quant_convert::Options::default(),
            before_weights,
        )
    }

    /// Like [`Self::load_batch_streams_auto_mtp_with`], using explicit conversion [`quant_convert::Options`].
    pub fn load_batch_streams_auto_mtp_with_options(
        path: impl AsRef<Path>,
        streams: usize,
        dense: bool,
        flash: bool,
        convert: &quant_convert::Options,
        before_weights: impl FnOnce(bool) -> std::io::Result<()>,
    ) -> Result<Self, TextError> {
        Self::load_checkpoint_with_options(
            path.as_ref(),
            LoadMode::Batch(streams),
            false,
            AutoMtp { dense, flash },
            convert,
            before_weights,
        )
    }

    /// Load a batch checkpoint with its MTP head (Dense Qwen or Flash-Next).
    pub fn load_batch_mtp(
        path: impl AsRef<Path>,
        before_weights: impl FnOnce(bool) -> std::io::Result<()>,
    ) -> Result<Self, TextError> {
        Self::load_batch_streams_mtp(path, 1, before_weights)
    }

    /// Stream-aware variant of [`Self::load_batch_mtp`].
    pub fn load_batch_streams_mtp(
        path: impl AsRef<Path>,
        streams: usize,
        before_weights: impl FnOnce(bool) -> std::io::Result<()>,
    ) -> Result<Self, TextError> {
        Self::load_batch_streams_mtp_with_options(
            path,
            streams,
            &quant_convert::Options::default(),
            before_weights,
        )
    }

    /// Like [`Self::load_batch_streams_mtp`], using explicit conversion [`quant_convert::Options`].
    pub fn load_batch_streams_mtp_with_options(
        path: impl AsRef<Path>,
        streams: usize,
        convert: &quant_convert::Options,
        before_weights: impl FnOnce(bool) -> std::io::Result<()>,
    ) -> Result<Self, TextError> {
        Self::load_checkpoint_with_options(
            path.as_ref(),
            LoadMode::Batch(streams),
            true,
            AutoMtp::OFF,
            convert,
            before_weights,
        )
    }

    fn load_checkpoint(
        path: &Path,
        mode: LoadMode,
        mtp: bool,
        auto_mtp: AutoMtp,
        before_weights: impl FnOnce(bool) -> std::io::Result<()>,
    ) -> Result<Self, TextError> {
        Self::load_checkpoint_with_options(
            path,
            mode,
            mtp,
            auto_mtp,
            &quant_convert::Options::default(),
            before_weights,
        )
    }

    fn checkpoint_want_mtp(mtp: bool, auto_mtp: AutoMtp) -> Option<bool> {
        if mtp {
            Some(true)
        } else if auto_mtp.dense || auto_mtp.flash {
            None
        } else {
            Some(false)
        }
    }

    fn served_policy_flags(load: crate::load_policy::ModelLoad) -> (bool, AutoMtp) {
        use crate::load_policy::ModelLoad;
        match load {
            ModelLoad::Mtp => (true, AutoMtp::OFF),
            ModelLoad::AutoMtp { dense, flash } => (false, AutoMtp { dense, flash }),
            ModelLoad::Plain => (false, AutoMtp::OFF),
        }
    }

    fn load_checkpoint_with_options(
        path: &Path,
        mode: LoadMode,
        mtp: bool,
        auto_mtp: AutoMtp,
        convert: &quant_convert::Options,
        before_weights: impl FnOnce(bool) -> std::io::Result<()>,
    ) -> Result<Self, TextError> {
        let checkpoint = gguf::is_gguf(path).then(|| gguf::Checkpoint::open(path)).transpose()?;
        let want_mtp = Self::checkpoint_want_mtp(mtp, auto_mtp);
        Self::load_checkpoint_source_with_options(
            path,
            mode,
            mtp,
            auto_mtp,
            TextLoadOptions::default(),
            before_weights,
            checkpoint.as_ref(),
            convert,
            true,
            want_mtp,
        )
    }

    /// Begin a served text load using the selected engine policy.
    pub fn load_served_steps<'a>(
        path: &'a Path,
        streams: usize,
        load: crate::load_policy::ModelLoad,
        convert: &'a quant_convert::Options,
        options: TextLoadOptions,
    ) -> TextModelLoader<'a> {
        let (mtp, auto_mtp) = Self::served_policy_flags(load);
        TextModelLoader::new(Self::served_policy_steps(
            path,
            streams,
            mtp,
            auto_mtp.dense,
            auto_mtp.flash,
            convert,
            options,
        ))
    }

    async fn served_policy_steps(
        path: &Path,
        streams: usize,
        mtp: bool,
        auto_dense: bool,
        auto_flash: bool,
        convert: &quant_convert::Options,
        options: TextLoadOptions,
    ) -> Result<Self, TextError> {
        let mode = LoadMode::Batch(streams);
        let auto_mtp = AutoMtp { dense: auto_dense, flash: auto_flash };
        let checkpoint = gguf::is_gguf(path).then(|| gguf::Checkpoint::open(path)).transpose()?;
        let want_mtp = Self::checkpoint_want_mtp(mtp, auto_mtp);
        Self::load_checkpoint_steps(
            path,
            mode,
            mtp,
            auto_mtp,
            options,
            |_| Ok(()),
            checkpoint.as_ref(),
            convert,
            false,
            want_mtp,
        )
        .await
    }

    /// Load a parsed GGUF checkpoint with an optional persistent affine cache.
    pub fn load_gguf_prompt(
        path: &Path, checkpoint: &gguf::Checkpoint, cache: Option<&Path>, mtp: bool,
    ) -> Result<Self, TextError> {
        let convert = quant_convert::Options {
            cache: cache.map(Path::to_path_buf),
            ..quant_convert::Options::default()
        };
        Self::load_gguf_prompt_with_options(path, checkpoint, &convert, mtp)
    }

    /// Load a parsed GGUF checkpoint using explicit conversion [`quant_convert::Options`].
    pub fn load_gguf_prompt_with_options(
        path: &Path,
        checkpoint: &gguf::Checkpoint,
        convert: &quant_convert::Options,
        mtp: bool,
    ) -> Result<Self, TextError> {
        Self::load_checkpoint_source_with_options(
            path, LoadMode::Batch(1), mtp, AutoMtp::OFF, TextLoadOptions::default(), |_| Ok(()), Some(checkpoint), convert, true,
            Some(mtp),
        )
    }

    /// Load a CLI target with its inspected GGUF and the adopted model budget, when present.
    pub fn load_cli_target_with_options(
        path: &Path,
        checkpoint: Option<&gguf::Checkpoint>,
        streams: usize,
        load: load_policy::ModelLoad,
        convert: &quant_convert::Options,
        options: TextLoadOptions,
        before_weights: impl FnOnce(bool) -> std::io::Result<()>,
    ) -> Result<Self, TextError> {
        let (mtp, auto_mtp) = Self::served_policy_flags(load);
        let mode = LoadMode::Batch(streams);
        Self::load_checkpoint_source_with_options(
            path,
            mode,
            mtp,
            auto_mtp,
            options,
            before_weights,
            checkpoint,
            convert,
            true,
            Self::checkpoint_want_mtp(mtp, auto_mtp),
        )
    }

    fn load_checkpoint_source_with_options(
        path: &Path, mode: LoadMode, mtp: bool, auto_mtp: AutoMtp,
        options: TextLoadOptions,
        before_weights: impl FnOnce(bool) -> std::io::Result<()>,
        gguf: Option<&gguf::Checkpoint>, convert: &quant_convert::Options, clamp_glm_cache: bool,
        want_mtp: Option<bool>,
    ) -> Result<Self, TextError> {
        finish_steps(Self::load_checkpoint_steps(
            path,
            mode,
            mtp,
            auto_mtp,
            options,
            before_weights,
            gguf,
            convert,
            clamp_glm_cache,
            want_mtp,
        ))
    }

    async fn load_checkpoint_steps(
        path: &Path,
        mode: LoadMode,
        mtp: bool,
        auto_mtp: AutoMtp,
        options: TextLoadOptions,
        before_weights: impl FnOnce(bool) -> std::io::Result<()>,
        gguf: Option<&gguf::Checkpoint>,
        convert: &quant_convert::Options,
        clamp_glm_cache: bool,
        want_mtp: Option<bool>,
    ) -> Result<Self, TextError> {
        Self::load_checkpoint_steps_with_limits(
            path,
            mode,
            mtp,
            auto_mtp,
            options,
            before_weights,
            gguf,
            convert,
            clamp_glm_cache,
            want_mtp,
            None,
        )
        .await
    }

    async fn load_checkpoint_steps_with_limits(
        path: &Path,
        mode: LoadMode,
        mtp: bool,
        auto_mtp: AutoMtp,
        options: TextLoadOptions,
        before_weights: impl FnOnce(bool) -> std::io::Result<()>,
        gguf: Option<&gguf::Checkpoint>,
        convert: &quant_convert::Options,
        clamp_glm_cache: bool,
        want_mtp: Option<bool>,
        deepseek_wired_limits_override: Option<[u64; 4]>,
    ) -> Result<Self, TextError> {
        if gguf.is_none() && crate::nemochonk_loader::is_nemochonk_dir(path) {
            before_weights(false).map_err(|err| TextError::other(err.to_string()))?;
            return Self::nemochonk_weight_steps(
                path,
                mode.streams(),
                0,
                options.wired_model_limit_bytes,
                true,
                options.force_stream_tables,
            )
            .await;
        }
        let raw: serde_json::Value = match gguf {
            Some(checkpoint) => checkpoint.config()?,
            None => read_json(&path.join("config.json"))?,
        };
        if crate::ernie55_loader::Ernie55Config::recognizes(&raw) {
            before_weights(false).map_err(|err| TextError::other(err.to_string()))?;
            return Self::ernie55_weight_steps(
                path,
                mode.streams(),
                mtp || auto_mtp.dense,
                0,
                None,
                true,
                options.force_stream_tables,
            )
            .await;
        }
        if crate::inkling2_loader::Inkling2Config::recognizes(&raw) {
            before_weights(false).map_err(|err| TextError::other(err.to_string()))?;
            return Self::inkling2_weight_steps(
                path,
                mode.streams(),
                mtp || auto_mtp.dense,
                0,
                None,
                true,
                0,
                options.force_stream_tables,
                None,
            )
            .await;
        }
        if crate::bailing_loader::BailingConfig::recognizes(&raw) {
            before_weights(false).map_err(|err| TextError::other(err.to_string()))?;
            let streams = mode.streams();
            return Self::bailing_weight_steps(
                path,
                streams,
                mtp || auto_mtp.dense,
                0,
                None,
                true,
                crate::load_policy::BailingLoadOptions {
                    allow_draft_head: streams == 1,
                    policy_cap_bytes: None,
                },
                None,
                options.force_stream_tables,
            )
            .await;
        }
        // DeepSeek V4.1 pins its own manifest, which may list shards without an index.
        if DeepSeek41Config::recognizes(&raw) {
            before_weights(false).map_err(|err| TextError::other(err.to_string()))?;
            return Self::load_deepseek41_steps_with_limits(
                path,
                mode.streams(),
                convert.cache.as_deref(),
                want_mtp,
                deepseek_wired_limits_override,
                options.force_stream_tables,
            )
            .await;
        }
        let source = match gguf {
            Some(checkpoint) => PinnedSource::gguf(path, Some(checkpoint)),
            None => PinnedSource::open(path),
        }
        .map_err(|err| file_error(path, err))?;
        // Every later decision reads the pinned `config.json` bytes.
        let raw: serde_json::Value = match gguf {
            Some(_) => raw,
            None => serde_json::from_slice(source.config())
                .map_err(|err| file_error(&path.join("config.json"), err))?,
        };
        let is_glm = raw.get("model_type").and_then(serde_json::Value::as_str) == Some("glm5_next");
        if is_glm {
            before_weights(false).map_err(|err| TextError::other(err.to_string()))?;
            return Self::load_glm(
                path,
                source,
                raw,
                mtp,
                gguf,
                convert,
                clamp_glm_cache,
                options,
            )
            .await;
        }
        let quantization = Quantization::from_config(&raw)
            .map_err(|err| file_error(&path.join("config.json"), err))?;
        let cfg: Config = serde_json::from_value(raw)
            .map_err(|err| file_error(&path.join("config.json"), err))?;
        let family = cfg.family()?;
        let flash_next = family != ModelFamily::Dense27B;
        if quantization.oqh.is_some() && (!flash_next || gguf.is_some()) {
            return Err(file_error(&path.join("config.json"), "rotated expert banks need a Flash-Next, Qwen4 MoE or GLM checkpoint"));
        }
        let auto = if flash_next { auto_mtp.flash } else { auto_mtp.dense };
        let mtp = mtp || (auto && has_checkpoint_mtp(path, flash_next, gguf));
        let eos = cfg.primary_eos()?;
        let plan = if gguf.is_some() { cfg.gguf_layer_plan(family)? } else { cfg.layer_plan(family)? };
        let text = &cfg.text_config;
        let flash = &text.flash;
        let quant = &quantization;
        let defaults = quant.native_defaults();
        before_weights(flash_next).map_err(|err| TextError::other(err.to_string()))?;

        let mut native = std::ptr::null_mut();
        native_call(|err, cap| unsafe {
            vf_text_model_new(
                plan.as_ptr(),
                plan.len(),
                eos,
                flash.num_experts_per_tok,
                text.norm_topk_prob,
                defaults.group_size,
                defaults.bits,
                defaults.mode.code(),
                text.rope_parameters.yarn_4x(text.max_position_embeddings),
                !flash_next,
                &mut native,
                err,
                cap,
            )
        })?;
        unsafe { vf_text_model_set_max_context(native, text.max_position_embeddings) };
        let model = Self {
            native: NonNull::new(native).expect("successful native model creation"),
            routing: KernelRouting::from_env(),
            vocab_size: text.vocab_size,
            max_context: text.max_position_embeddings,
            kind: family.kind(),
            ple_tables: None,
            ple_table_meta: None,
            glm_embedding: None,
            text_embedding: None,
            deepseek_engram: None,
            stream_mode: if options.force_stream_tables {
                StreamMode::Always
            } else {
                StreamMode::from_env()
            },
            low_watermark_bytes: engram_stream::low_watermark_bytes(recommended_working_set()),
            #[cfg(test)]
            ignore_live_host_pressure: false,
            has_standby_tables: false,
            resident_tables_evicted: Arc::new(AtomicBool::new(true)),
            loaded_weight_bytes: 0,
            streamed_table_bytes: 0,
            evicted_table_bytes: AtomicU64::new(0),
            last_memory_probe_ns: AtomicU64::new(0),
            last_kv_probe_bucket: AtomicU64::new(0),
            glm_prefill_width: None,
            streams: mode.streams(),
            mtp,
            policy_cap_bytes: options.policy_cap_bytes,
            spatial_merge_size: cfg.vision_config.map_or(2, |vision| vision.spatial_merge_size),
            source_weight_fingerprint: None,
            _allocator_lease: None,
            source: None,
            effective_weight_fingerprint: crate::session_cache::effective_weights_fingerprint(
                None,
                defaults,
                &quant.source,
                &BTreeMap::new(),
            ),
            has_bos_sink_guard: false,
            defers_prefill: false,
        };
        if flash_next {
            if matches!(mode, LoadMode::Batch(_)) {
                // Batch kernels must be selected before the native load-time prewarm.
                unsafe { vf_text_flash_batch_defaults(model.native.as_ptr()) };
            }
            native_call(|err, cap| unsafe {
                vf_flash_geometry_config(
                    model.native.as_ptr(),
                    text.hidden_size as i32,
                    flash.hc_lowrank as i32,
                    text.num_attention_heads as i32,
                    text.num_key_value_heads as i32,
                    text.linear_num_key_heads as i32,
                    text.linear_num_value_heads as i32,
                    flash.num_experts as i32,
                    flash.moe_intermediate_size.unwrap_or(640) as i32,
                    flash.shared_expert_intermediate_size.unwrap_or(640) as i32,
                    flash.ple_head_width() as i32,
                    err,
                    cap,
                )
            })?;
        }

        if mtp {
            native_call(|err, cap| unsafe { vf_text_mtp_request(model.native.as_ptr(), err, cap) })?;
            if flash_next {
                native_call(|err, cap| unsafe {
                    vf_flash_mtp_config(
                        model.native.as_ptr(),
                        flash.mtp_num_experts.unwrap_or(0),
                        flash.mtp_num_experts_per_tok.unwrap_or(0),
                        err,
                        cap,
                    )
                })?;
            }
        }
        if let Some(checkpoint) = gguf {
            return model
                .finish_gguf_steps(source, checkpoint, convert.cache.as_deref(), true, options.wired_model_limit_bytes)
                .await;
        }
        let accepts = non_glm_accepts(mtp);
        let ple_spec = (!matches!(family, ModelFamily::Dense27B)
            && !flash.ple_layer_ids.is_empty())
        .then_some((plan.as_slice(), flash.ple_head_width()));
        let text_embed = Some(TextEmbedSpec {
            prefix: TEXT_EMBED_PREFIX,
            vocab_size: text.vocab_size,
            hidden_size: text.hidden_size,
            tie_word_embeddings: text.tie_word_embeddings,
        });
        model
            .finish_load(source, quant, accepts, false, ple_spec, text_embed, convert, options.wired_model_limit_bytes)
            .await
    }

    /// Load a DeepSeek V4.1 checkpoint using pinned file descriptors across
    /// header inspection, fingerprinting, MLX shard ingestion, WOA8 re-encoding
    /// and Engram table binding.
    /// Load a DeepSeek V4.1 checkpoint with an optional explicit MTP/DSpark override.
    pub fn load_deepseek41_with_mtp(
        path: &Path,
        streams: usize,
        cache: Option<&Path>,
        want_mtp: Option<bool>,
    ) -> Result<Self, TextError> {
        finish_steps(Self::load_deepseek41_steps(path, streams, cache, want_mtp))
    }

    #[cfg(test)]
    const TEST_DEEPSEEK41_WIRED_LIMITS: Option<[u64; 4]> = Some([16 << 30, 16 << 30, 1, 0]);

    #[cfg(test)]
    fn load_deepseek41(path: &Path, streams: usize, cache: Option<&Path>) -> Result<Self, TextError> {
        Self::load_deepseek41_for_test(path, streams, cache, None)
    }

    #[cfg(test)]
    fn load_deepseek41_for_test(
        path: &Path,
        streams: usize,
        cache: Option<&Path>,
        want_mtp: Option<bool>,
    ) -> Result<Self, TextError> {
        Self::load_deepseek41_with_limits(
            path,
            streams,
            cache,
            want_mtp,
            Self::TEST_DEEPSEEK41_WIRED_LIMITS,
        )
    }

    #[cfg(test)]
    fn load_deepseek41_with_limits(
        path: &Path,
        streams: usize,
        cache: Option<&Path>,
        want_mtp: Option<bool>,
        wired_limits_override: Option<[u64; 4]>,
    ) -> Result<Self, TextError> {
        finish_steps(Self::load_deepseek41_steps_with_limits(
            path,
            streams,
            cache,
            want_mtp,
            wired_limits_override,
            false,
        ))
    }

    async fn load_deepseek41_steps(
        path: &Path,
        streams: usize,
        cache: Option<&Path>,
        want_mtp: Option<bool>,
    ) -> Result<Self, TextError> {
        Self::load_deepseek41_steps_with_limits(path, streams, cache, want_mtp, None, false).await
    }

    async fn load_deepseek41_steps_with_limits(
        path: &Path,
        streams: usize,
        cache: Option<&Path>,
        want_mtp: Option<bool>,
        wired_limits_override: Option<[u64; 4]>,
        force_stream_tables: bool,
    ) -> Result<Self, TextError> {
        Self::deepseek41_steps_with_hooks(
            path,
            streams,
            cache,
            want_mtp,
            None,
            wired_limits_override,
            force_stream_tables,
            || Ok(()),
            || Ok(()),
        )
        .await
    }

    /// Load the DeepSeek weights selected during server admission.
    /// A change in their byte count means the checkpoint must be planned again.
    pub fn load_deepseek41_admitted(
        path: &Path,
        streams: usize,
        include_mtp: bool,
        checkpoint_bytes: u64,
        configure_wired: bool,
    ) -> Result<Self, TextError> {
        #[cfg(test)]
        let wired_limits_override = Self::TEST_DEEPSEEK41_WIRED_LIMITS;
        #[cfg(not(test))]
        let wired_limits_override = None;
        finish_steps(Self::deepseek41_steps_with_hooks(
            path,
            streams,
            None,
            Some(include_mtp),
            Some((checkpoint_bytes, 0, configure_wired)),
            wired_limits_override,
            false,
            || Ok(()),
            || Ok(()),
        ))
    }

    /// Begin loading the weights selected during DeepSeek admission.
    pub fn load_deepseek41_admitted_steps(
        path: &Path,
        streams: usize,
        include_mtp: bool,
        checkpoint_bytes: u64,
    ) -> TextModelLoader<'_> {
        Self::load_deepseek41_admitted_steps_with_vision(path, streams, include_mtp, checkpoint_bytes, 0, false)
    }

    /// Begin loading DeepSeek weights with separate text trunk and vision tower byte budgets.
    pub fn load_deepseek41_admitted_steps_with_vision(
        path: &Path,
        streams: usize,
        include_mtp: bool,
        text_bytes: u64,
        vision_bytes: u64,
        force_stream_tables: bool,
    ) -> TextModelLoader<'_> {
        TextModelLoader::new(Self::deepseek41_steps_with_hooks(
            path,
            streams,
            None,
            Some(include_mtp),
            Some((text_bytes, vision_bytes, false)),
            None,
            force_stream_tables,
            || Ok(()),
            || Ok(()),
        ))
    }

    #[cfg(test)]
    fn load_deepseek41_with_hook(
        path: &Path,
        streams: usize,
        cache: Option<&Path>,
        after_fingerprint: impl FnOnce() -> std::io::Result<()>,
    ) -> Result<Self, TextError> {
        let want_dspark = crate::load_policy::deepseek41_dspark_enabled_env()
            && crate::load_policy::deepseek41_dspark_supports_streams(
                streams, crate::load_policy::Checkpoint::probe(path).deepseek41_trellis,
            );
        Self::load_deepseek41_with_hooks(path, streams, cache, want_dspark, None, || Ok(()), after_fingerprint)
    }

    #[cfg(test)]
    pub(crate) fn load_deepseek41_with_hooks(
        path: &Path,
        streams: usize,
        cache: Option<&Path>,
        want_dspark: bool,
        admitted: Option<(u64, u64, bool)>,
        after_inspect: impl FnOnce() -> std::io::Result<()>,
        after_fingerprint: impl FnOnce() -> std::io::Result<()>,
    ) -> Result<Self, TextError> {
        finish_steps(Self::deepseek41_steps_with_hooks(
            path,
            streams,
            cache,
            Some(want_dspark),
            admitted,
            Self::TEST_DEEPSEEK41_WIRED_LIMITS,
            false,
            after_inspect,
            after_fingerprint,
        ))
    }

    async fn deepseek41_steps_with_hooks(
        path: &Path,
        streams: usize,
        cache: Option<&Path>,
        want_mtp: Option<bool>,
        admitted: Option<(u64, u64, bool)>,
        wired_limits_override: Option<[u64; 4]>,
        force_stream_tables: bool,
        after_inspect: impl FnOnce() -> std::io::Result<()>,
        after_fingerprint: impl FnOnce() -> std::io::Result<()>,
    ) -> Result<Self, TextError> {
        let (pinned, want_dspark) = DeepSeek41Manifest::inspect_pinned_with_mtp(path, |config| {
            use crate::load_policy::{EnvKnobs, deepseek41_declares_trellis, deepseek41_want_dspark};
            deepseek41_want_dspark(want_mtp, streams, deepseek41_declares_trellis(config), &EnvKnobs::from_env())
        }).map_err(|err| file_error(path, err))?;
        let root = pinned.root;
        let mut manifest = pinned.manifest;
        let config_bytes = pinned.config_bytes;
        let index_bytes = pinned.index_bytes;
        let pinned_files = pinned.files;
        let shard_names = pinned.names;
        let mut allocator_lease = None;
        if let Some((admitted_text_bytes, admitted_vision_bytes, configure_wired)) = admitted {
            if manifest.device_projection_bytes(false, false, 0) != admitted_text_bytes
                || (admitted_vision_bytes > 0 && manifest.vision_bytes() != admitted_vision_bytes)
                || (want_dspark && !(manifest.has_dspark_weights() && manifest.config.dspark_config().is_some()))
            {
                return Err(TextError::other("DeepSeek checkpoint changed after memory planning".into()));
            }
            if configure_wired {
                allocator_lease = Some(crate::load_policy::configure_deepseek41_wired_manifest(
                    &manifest, streams, false,
                )?);
            }
        } else {
            let had_dspark_weights = manifest.has_dspark_weights();
            let has_dspark_config = manifest.config.dspark_config().is_some();
            crate::load_policy::select_deepseek41_dspark(
                &mut manifest,
                wired_limits_override.or_else(crate::bench_memory::wired_limits),
                streams,
                None,
                None,
            );
            #[cfg(not(test))]
            if want_dspark && !manifest.has_dspark_weights() && !quant_convert::is_quiet() {
                let reason = if !had_dspark_weights {
                    "checkpoint has no DSpark weights"
                } else if !has_dspark_config {
                    "checkpoint has no DSpark config"
                } else {
                    "insufficient unified memory headroom"
                };
                eprintln!("vesperforge: note: DeepSeek DSpark draft head disabled ({reason})");
            }
            #[cfg(test)]
            let _ = (want_dspark, had_dspark_weights, has_dspark_config);
        }
        let dspark_cfg = if manifest.has_dspark_weights() {
            manifest.config.dspark_config()
        } else {
            None
        };

        after_inspect().map_err(|err| file_error(path, err))?;

        let stream_mode = StreamMode::from_env();
        let limits = wired_limits_override.or_else(crate::bench_memory::wired_limits)
            .ok_or_else(|| TextError::wired_admission("Metal memory limits unavailable for DeepSeek".into()))?;
        let (_, stream) = load_policy::plan_deepseek41_embedding(
            &manifest, admitted.map_or(0, |(_, vision, _)| vision), limits, streams, None, force_stream_tables,
        )?;
        manifest.config.validate_native_geometry().map_err(|err| file_error(path, err))?;
        let max_context = manifest.config.max_position_embeddings;
        let native_context = i32::try_from(max_context)
            .map_err(|_| TextError::context_limit("DeepSeek context exceeds native index range".into()))?;
        let ratios: Vec<i32> = manifest.config.compress_ratios[..manifest.config.num_hidden_layers]
            .iter().map(|&ratio| i32::try_from(ratio))
            .collect::<Result<_, _>>().map_err(|err| file_error(path, err))?;

        // Set VESPERFORGE_DSV41_CONE=0 to disable decoder-cone replay.
        let cone = crate::load_policy::deepseek41_cone_enabled();
        let tokenizer_path = path.join("tokenizer.json");
        let vocab_size = manifest.config.vocab_size;
        let compressed_vocab_size = manifest.config.engram_compressed_vocab_size;
        let image_token_id = manifest.config.image_token_id();
        // Hash each shard under its name in the checkpoint through its pinned descriptor.
        let digest_files: Vec<_> = shard_names
            .iter()
            .map(|(name, resolved)| (name.clone(), pinned_files[resolved].file.clone()))
            .collect();
        let cache = cache.map(Path::to_path_buf);
        let (hasher, engram_digest, source, regions) = load_io(cooperative_load(), move |cancel| {
            let hasher = DeepSeek41EngramHasher::from_tokenizer_cancellable(
                &tokenizer_path, vocab_size, compressed_vocab_size, cancel,
            )
            .map(|h| h.with_image_token_id(image_token_id))
            .map_err(|err| {
                if err.kind() == std::io::ErrorKind::Interrupted {
                    err
                } else {
                    std::io::Error::new(err.kind(), format!("{}: {err}", tokenizer_path.display()))
                }
            })?;
            let engram_digest = hasher.table_digest();
            let refs: Vec<_> = digest_files.iter()
                .map(|(name, file)| (name.as_path(), file.as_ref()))
                .collect();
            let (source, regions) = crate::session_cache::deepseek_weights_fingerprint_from_files(
                &root, cache.as_deref(), &config_bytes, index_bytes.as_deref(),
                engram_digest, &refs, cancel,
            )?;
            Ok((hasher, engram_digest, source, regions))
        })
        .await
        .map_err(|err| file_error(path, err))?;
        let engram = Box::new(DeepSeekEngram::open_pinned_with_hasher(
            path, &manifest, &pinned_files, hasher, streams,
        )?);
        // With no digest set yet, this check accepts no metadata change, so each digest
        // covers the bytes that the shard held when it was pinned.
        for ((_, resolved), region) in shard_names.iter().zip(regions) {
            let shard = &pinned_files[resolved];
            shard.verify().map_err(|err| file_error(resolved, err))?;
            let _ = shard.digest.set(region);
        }

        after_fingerprint().map_err(|err| file_error(path, err))?;

        let engram = if admitted.is_none() && wired_limits_override.is_none()
            && crate::load_policy::deepseek41_resident_engram_scales(&manifest, streams)
        {
            load_io(cooperative_load(), move |cancel| {
                engram.rows.load_fp8_scales(cancel)?;
                Ok(engram)
            }).await.map_err(|err| file_error(path, err))?
        } else {
            engram
        };

        let bos_token_id = manifest.config.bos_token_id.unwrap_or(0);
        let mut native = std::ptr::null_mut();
        native_call(|err, cap| unsafe {
            vf_dsv41_model_new(native_context, ratios.as_ptr(), ratios.len(), cone,
                               image_token_id as i32, bos_token_id as i32, engram.rows_per_lane(1) as i32,
                               &mut native, err, cap)
        })?;
        if let Some(dspark) = &dspark_cfg {
            let target_ids: Vec<i32> = dspark.target_layer_ids.iter().map(|&l| l as i32).collect();
            native_call(|err, cap| unsafe {
                vf_dsv41_set_dspark(
                    native,
                    dspark.num_stages as i32,
                    dspark.block_size as i32,
                    dspark.noise_token_id as i32,
                    target_ids.as_ptr(),
                    target_ids.len(),
                    dspark.markov_rank as i32,
                    dspark.n_routed_experts as i32,
                    dspark.num_experts_per_tok as i32,
                    err,
                    cap,
                )
            })?;
        }
        let mut model = Self {
            native: NonNull::new(native).expect("successful DeepSeek model creation"),
            routing: KernelRouting::from_env(),
            vocab_size: manifest.config.vocab_size,
            max_context,
            spatial_merge_size: 2,
            kind: ModelKind::DeepSeek41,
            ple_tables: None,
            ple_table_meta: None,
            glm_embedding: None,
            text_embedding: None,
            deepseek_engram: Some(engram),
            stream_mode,
            low_watermark_bytes: engram_stream::low_watermark_bytes(limits[0]),
            #[cfg(test)]
            ignore_live_host_pressure: false,
            has_standby_tables: false,
            resident_tables_evicted: Arc::new(AtomicBool::new(true)),
            loaded_weight_bytes: 0,
            streamed_table_bytes: manifest.streamable_table_bytes().disk,
            evicted_table_bytes: AtomicU64::new(0),
            last_memory_probe_ns: AtomicU64::new(0),
            last_kv_probe_bucket: AtomicU64::new(0),
            glm_prefill_width: None,
            streams,
            // TextModel::mtp is reserved for Qwen/Flash/GLM vf_text_mtp_* hooks.
            // DeepSeek DSpark runs through vf_dsv41_copy_step instead.
            mtp: false,
            policy_cap_bytes: None,
            source_weight_fingerprint: Some(source),
            _allocator_lease: allocator_lease,
            source: None,
            effective_weight_fingerprint: [0; 32],
            has_bos_sink_guard: false,
            defers_prefill: cone,
        };
        let mut strip = Vec::new();
        if stream_mode != StreamMode::Never && let Some((quant, _)) = glm_embed::deepseek_embed_layout(&manifest) {
            let prefix = manifest.tensors()["embed.weight"].name.strip_suffix(".weight").unwrap();
            let mut parts = BTreeMap::<PathBuf, Vec<String>>::new();
            for key in ["embed.weight", "embed.scales", "embed.biases"] {
                if let Some(tensor) = manifest.tensors().get(key) {
                    parts.entry(tensor.path.clone()).or_default().push(tensor.name.clone());
                }
            }
            let loaded = glm_embed::load_text_embed_indexed(
                prefix, vocab_size, manifest.config.geometry().map_err(TextError::other)?.hidden_size as usize, false, &quant,
                &parts.into_iter().collect::<Vec<_>>(), load_policy::embed_cache_limit_bytes(),
                |path| Ok(pinned_files[path].clone()),
            ).map_err(|(path, err)| file_error(&path, err))?
                .ok_or_else(|| TextError::other("DeepSeek embedding no longer matches its inspected layout".into()))?;
            model.install_text_embedding(prefix, loaded.table, stream)?;
            if stream { strip = loaded.matched_names; }
        }
        if model.try_pack_deepseek_head(&manifest, &pinned_files)? {
            strip.push(manifest.tensors()["head.weight"].name.clone());
            yield_load_step().await;
        }
        let mut shards = BTreeMap::<PathBuf, Vec<(String, String)>>::new();
        for (key, tensor) in manifest.tensors() {
            if strip.contains(&tensor.name) { continue; }
            shards
                .entry(tensor.path.clone())
                .or_default()
                .push((key.clone(), tensor.name.clone()));
            if let Some(projection) = key.strip_suffix(".scales")
                && let Some(spec) = manifest.quantization(projection)
            {
                let name = cstring(projection.as_bytes())?;
                native_call(|err, cap| unsafe {
                    vf_text_quantization(native, name.as_ptr(), spec.group_size, spec.bits, spec.mode.code(), err, cap)
                })?;
            }
        }
        for mask in manifest.oqh_masks() {
            let prefix = cstring(mask.prefix.as_bytes())?;
            native_call(|err, cap| unsafe {
                vf_text_oqh_mask(native, prefix.as_ptr(), mask.block, mask.cols as i32, mask.words.as_ptr(),
                                 mask.words.len(), err, cap)
            })?;
        }
        // Set VESPERFORGE_DSV41_WOA8=0 to keep the original BF16 attention output projections.
        // Re-encode each layer's wo_a right after its shard loads so BF16 buffers do not stack up.
        let woa8_enabled = env::var_os("VESPERFORGE_DSV41_WOA8").is_none_or(|v| v != "0");
        let mut adopted = Vec::new();
        let mut adopted_mtp = Vec::new();
        for (file, tensors) in shards {
            crate::signal::check().map_err(|_| TextError::interrupted())?;
            let Some(shard) = pinned_files.get(&file) else {
                return Err(TextError::other(format!(
                    "unpinned DeepSeek shard {}",
                    file.display()
                )));
            };
            let filename = cstring(file.as_os_str().as_bytes())?;
            let names = tensors.iter().map(|(_, name)| cstring(name.as_bytes())).collect::<Result<Vec<_>, _>>()?;
            let keys = tensors.iter().map(|(key, _)| cstring(key.as_bytes())).collect::<Result<Vec<_>, _>>()?;
            let names_ptr: Vec<_> = names.iter().map(|v| v.as_ptr()).collect();
            let keys_ptr: Vec<_> = keys.iter().map(|v| v.as_ptr()).collect();
            native_call(|err, cap| unsafe {
                vf_dsv41_load_shard(
                    native,
                    shard.file.as_raw_fd(),
                    filename.as_ptr(),
                    names_ptr.as_ptr(),
                    keys_ptr.as_ptr(),
                    keys.len(),
                    err,
                    cap,
                )
            })?;
            if woa8_enabled {
                for (key, _) in &tensors {
                    let Some(target) = manifest.woa8_candidate(key) else {
                        continue;
                    };
                    let Some((len, start, rows, cols, path)) = manifest
                        .tensors()
                        .get(key)
                        .map(|t| (t.bytes() as usize, t.range.start, t.shape[0], t.shape[1], t.path.clone()))
                    else {
                        continue;
                    };
                    let mut bytes = vec![0; len];
                    crate::weight_digest::read_exact_aligned_at(&shard.file, start, &mut bytes)
                        .map_err(|err| file_error(&path, err))?;
                    let Some(encoded) = manifest.woa8_reencode(target, &bytes, rows, cols) else {
                        continue;
                    };
                    let mut stock_matches = false;
                    native_call(|err, cap| unsafe {
                        match target {
                            crate::deepseek41_loader::Woa8Target::Layer(layer) => vf_dsv41_try_woa8(
                                native, layer as i32, encoded.weight_codes().as_ptr(),
                                encoded.scale_codes().as_ptr(), &mut stock_matches, err, cap,
                            ),
                            crate::deepseek41_loader::Woa8Target::Mtp(stage) => vf_dsv41_try_dspark_woa8(
                                native, stage as i32, encoded.weight_codes().as_ptr(),
                                encoded.scale_codes().as_ptr(), &mut stock_matches, err, cap,
                            ),
                        }
                    })?;
                    if manifest.adopt_woa8_layer(&encoded, stock_matches) {
                        match target {
                            crate::deepseek41_loader::Woa8Target::Layer(layer) => adopted.push(layer as u8),
                            crate::deepseek41_loader::Woa8Target::Mtp(stage) => adopted_mtp.push(stage as u8),
                        }
                    }
                }
            }
            for (key, _) in &tensors {
                record_loaded_bytes(manifest.tensors()[key].bytes());
            }
            yield_load_step().await;
        }
        if let Some(crate::quant_config::OqhConfig::V2 { tensors }) = manifest.oqh() {
            let mut names = Vec::with_capacity(tensors.len());
            let mut widths = Vec::with_capacity(tensors.len());
            for (prefix, code) in tensors {
                if manifest.tensors().contains_key(&format!("{prefix}{}", oqh::TRELLIS_WORDS)) {
                    names.push(cstring(prefix.as_bytes())?);
                    widths.push(code.words_per_tile());
                }
            }
            let prefixes: Vec<_> = names.iter().map(|name| name.as_ptr()).collect();
            if !prefixes.is_empty() {
                native_call(|err, cap| unsafe {
                    vf_text_trellis_codes(native, prefixes.as_ptr(), widths.as_ptr(), widths.len(), err, cap)
                })?;
            }
        }
        adopted.sort_unstable();
        adopted_mtp.sort_unstable();
        // Verify no pinned shard descriptor was mutated in place while loading.
        for (shard_path, shard) in &pinned_files {
            shard.verify().map_err(|err| {
                TextError::other(format!("DeepSeek shard modified in place during load: {}: {err}", shard_path.display()))
            })?;
        }
        let mut effective = crate::moss_lora::Sha256::new();
        effective.update(b"vesperforge/deepseek41/effective-weights/v2");
        effective.update(&source);
        effective.update(&engram_digest);
        effective.update(&[u8::from(cone)]);
        effective.update(&adopted);
        if !adopted_mtp.is_empty() {
            effective.update(b"mtp-woa8");
            effective.update(&adopted_mtp);
        }
        model.effective_weight_fingerprint = effective.finalize();
        // The native snapshot identity reads this digest, so the rotations join it first.
        if let Some(config) = manifest.oqh() {
            model.effective_weight_fingerprint =
                oqh::fingerprint(model.effective_weight_fingerprint, config, manifest.oqh_masks());
        }
        let digest = |bytes: &[u8]| u64::from_le_bytes(bytes[..8].try_into().unwrap());
        let engram = model.deepseek_engram.as_deref().expect("DeepSeek Engram reader");
        let (bits, group_size) = engram.affine_params();
        unsafe {
            vf_dsv41_finish(native, (engram as *const DeepSeekEngram).cast(), deepseek_engram_read,
                Some(deepseek_engram_prefetch), digest(&source),
                digest(&model.effective_weight_fingerprint), bits, group_size);
        }
        model.has_bos_sink_guard = unsafe { vf_dsv41_has_bos_sink_guard(native) };
        native_call(|err, cap| unsafe { vf_text_model_check(native, err, cap) })?;
        let resident = unsafe { vf_text_model_weight_bytes(native) };
        model.loaded_weight_bytes = resident.saturating_add(model.streamed_table_bytes);
        Ok(model)
    }

    async fn load_glm(
        path: &Path,
        source: PinnedSource,
        raw: serde_json::Value,
        mtp: bool,
        gguf: Option<&gguf::Checkpoint>,
        convert: &quant_convert::Options,
        clamp_cache: bool,
        options: TextLoadOptions,
    ) -> Result<Self, TextError> {
        let cfg: crate::glm53::Config = Deserialize::deserialize(&raw)
            .map_err(|err| file_error(&path.join("config.json"), err))?;
        if gguf.is_some() {
            cfg.text_config.check_gguf()?;
        } else {
            cfg.text_config.check()?;
        }
        let quantization = Quantization::from_config(&raw)
            .map_err(|err| file_error(&path.join("config.json"), err))?;
        if quantization.oqh.is_some() && gguf.is_some() {
            return Err(file_error(&path.join("config.json"), "rotated expert banks need MLX tensors"));
        }
        let quant = &quantization;
        let defaults = quant.native_defaults();
        let width = env::var("VESPERFORGE_GLM_PREFILL_CHUNK").ok();
        let width = crate::glm53::prefill_width(width.as_deref());
        // Limit freed expert staging buffers beside the packed weights.
        let cache_lease = clamp_cache
            .then(|| crate::governor::WiredLimitArbiter::global().cache_ceiling_lease(4 << 30))
            .transpose().map_err(TextError::other)?;
        let mut native = std::ptr::null_mut();
        native_call(|err, cap| unsafe {
            vf_glm_model_new(
                defaults.group_size,
                defaults.bits,
                defaults.mode.code(),
                &mut native,
                err,
                cap,
            )
        })?;
        unsafe { vf_text_model_set_max_context(native, cfg.text_config.max_position_embeddings) };
        let model = Self {
            native: NonNull::new(native).expect("successful GLM model creation"),
            routing: KernelRouting::from_env(),
            vocab_size: cfg.text_config.vocab_size,
            max_context: cfg.text_config.max_position_embeddings,
            spatial_merge_size: 2,
            kind: ModelKind::Glm53,
            ple_tables: None,
            ple_table_meta: None,
            glm_embedding: None,
            text_embedding: None,
            deepseek_engram: None,
            stream_mode: if options.force_stream_tables {
                StreamMode::Always
            } else {
                StreamMode::from_env()
            },
            low_watermark_bytes: engram_stream::low_watermark_bytes(recommended_working_set()),
            #[cfg(test)]
            ignore_live_host_pressure: false,
            has_standby_tables: false,
            resident_tables_evicted: Arc::new(AtomicBool::new(true)),
            loaded_weight_bytes: 0,
            streamed_table_bytes: 0,
            evicted_table_bytes: AtomicU64::new(0),
            last_memory_probe_ns: AtomicU64::new(0),
            last_kv_probe_bucket: AtomicU64::new(0),
            mtp,
            policy_cap_bytes: options.policy_cap_bytes,
            glm_prefill_width: Some(width),
            streams: 1,
            source_weight_fingerprint: None,
            _allocator_lease: cache_lease,
            source: None,
            effective_weight_fingerprint: crate::session_cache::effective_weights_fingerprint(
                None,
                defaults,
                &quant.source,
                &BTreeMap::new(),
            ),
            has_bos_sink_guard: false,
            defers_prefill: false,
        };
        let sort_prefill = crate::glm53::sort_prefill(width);
        let own_conv_tail = crate::glm53::own_conv_tail(width);
        let verify_conv_tail = crate::glm53::verify_conv_tail();
        let sparse_prefill_tiles = crate::glm53::sparse_prefill_tiles(width);
        let kda_prefill_prework = crate::glm53::kda_prefill_prework(width);
        let pair_prefill_layers = crate::glm53::pair_prefill_layers(width);
        if sort_prefill || own_conv_tail || sparse_prefill_tiles > 1
            || kda_prefill_prework || pair_prefill_layers
        {
            native_call(|err, cap| unsafe {
                vf_glm_model_prefill_options(
                    model.native.as_ptr(), sort_prefill, own_conv_tail, verify_conv_tail,
                    sparse_prefill_tiles, kda_prefill_prework, pair_prefill_layers,
                    err, cap,
                )
            })?;
        }
        if mtp {
            let eos = match gguf {
                Some(checkpoint) => checkpoint.eos_ids()?,
                None => crate::glm53::mtp_eos(path, &raw, cfg.text_config.vocab_size)?,
            };
            native_call(|err, cap| unsafe {
                vf_text_mtp_request(model.native.as_ptr(), err, cap)
            })?;
            native_call(|err, cap| unsafe {
                vf_glm_mtp_set_eos(model.native.as_ptr(), eos.as_ptr(), eos.len(), err, cap)
            })?;
        }
        if let Some(checkpoint) = gguf {
            return model
                .finish_gguf_steps(
                    source,
                    checkpoint,
                    convert.cache.as_deref(),
                    true,
                    options.wired_model_limit_bytes,
                )
                .await;
        }
        if mtp {
            model
                .finish_load(
                    source,
                    quant,
                    |name| crate::glm53::text_tensor_with_mtp(name, true),
                    true,
                    None,
                    None,
                    convert,
                    options.wired_model_limit_bytes,
                )
                .await
        } else {
            model
                .finish_load(
                    source,
                    quant,
                    crate::glm53::text_tensor,
                    true,
                    None,
                    None,
                    convert,
                    options.wired_model_limit_bytes,
                )
                .await
        }
    }

    #[cfg(test)]
    fn finish_gguf_with_check(
        self,
        source: PinnedSource,
        checkpoint: &gguf::Checkpoint,
        dir: Option<&Path>,
        check_model: bool,
    ) -> Result<Self, TextError> {
        finish_steps(self.finish_gguf_steps(source, checkpoint, dir, check_model, None))
    }

    async fn finish_gguf_steps(
        mut self,
        source: PinnedSource,
        checkpoint: &gguf::Checkpoint,
        dir: Option<&Path>,
        check_model: bool,
        model_limit: Option<u64>,
    ) -> Result<Self, TextError> {
        let model = self.native.as_ptr();
        unsafe { vf_text_model_set_routing(model, &self.routing) };
        let total_weight_bytes = checkpoint.resident_bytes_for(self.mtp)?;
        let table = checkpoint.ple_tensor();
        let (ple_bytes, embed_bytes) = if self.stream_mode == StreamMode::Never {
            Default::default()
        } else {
            checkpoint.streamable_table_breakdown()?
        };
        let streamable = ple_bytes.resident.saturating_add(embed_bytes.resident);
        let memory = || (
            crate::bench_memory::wired_limits(),
            host_memory_bytes().unwrap_or(0),
            crate::governor::current_wired_limit(),
        );
        #[cfg(not(test))]
        let (limits, host, wired) = memory();
        #[cfg(test)]
        let (limits, host, wired) = GGUF_TEST_MEMORY.with(|fixture| {
            fixture.get().map_or_else(memory, |m| (Some(m.limits), m.host, m.limits[0]))
        });
        let expected = load_policy::resident_after_streaming(
            total_weight_bytes, streamable, self.stream_mode, self.streams, limits,
            model_limit.unwrap_or(wired),
        );
        let stream_at_load = expected < total_weight_bytes;
        if let Some(tensor) = table {
            let repacked = tensor.ple_resident_bytes();
            self.ple_table_meta = record_ple_load(
                self.stream_mode, repacked, tensor.bytes, ple_bytes.resident, total_weight_bytes,
                stream_at_load && ple_bytes.resident > 0, tensor.encoding.name(),
            );
        }
        let ple_standby = if ple_bytes.resident > 0 { checkpoint.prepare_ple_stream()? } else { None };
        if let Some((engine, _)) = &ple_standby {
            let cache_limit = load_policy::ple_cache_limit_bytes(
                host, wired, total_weight_bytes.saturating_sub(streamable),
            );
            #[cfg(test)]
            let cache_limit = GGUF_TEST_MEMORY.with(|fixture| fixture.get().map_or(cache_limit, |m| m.cache_bytes));
            engine.set_cache_limit(cache_limit);
        }
        let embed_cache_limit = if checkpoint.is_glm() {
            load_policy::glm_cache_limit_bytes()
        } else {
            engram_stream::embed_cache_limit_for_host(host)
        };
        #[cfg(test)]
        let embed_cache_limit = GGUF_TEST_MEMORY.with(|fixture| fixture.get().map_or(embed_cache_limit, |m| m.cache_bytes));
        let embed_standby = if embed_bytes.resident > 0 {
            checkpoint.prepare_embed_stream(embed_cache_limit)?
        } else {
            None
        };
        let stream_ple = stream_at_load && ple_standby.is_some();
        let stream_embed = stream_at_load && embed_standby.is_some();
        let cache_limit = ple_standby.as_ref().map_or(0, |(engine, _)| engine.cache_limit() as u64)
            .saturating_add(embed_standby.as_deref().map_or(0, |table| table.cache_limit() as u64));
        check_startup_weights(expected, if stream_at_load { cache_limit } else { 0 }, host, limits, model_limit)?;

        let full_cache = match dir {
            Some(dir) => Some(checkpoint.cache_path_steps(dir, self.mtp).await?),
            None => None,
        };
        let stream_cache = full_cache.as_ref().map(|path| path.with_extension(
            if stream_embed { "stream-v2.safetensors" } else { "stream.safetensors" },
        ));
        let head_key = if checkpoint.is_glm() { "lm_head" } else { "language_model.lm_head" };
        let direct_head = checkpoint.untied_bf16_output_head()
            .filter(|_| check_model && packed_head_env_enabled());
        let mut direct_head_attempted = false;
        let mut cache_generation_changed = false;
        let mut hit_cache = None;
        if let Some(full_cache) = full_cache.as_deref() {
            let streamed = stream_cache.as_deref().filter(|_| stream_at_load);
            for path in std::iter::once(full_cache).chain(streamed).filter(|path| path.is_file()) {
                yield_load_step().await;
                let pin = match PinnedShard::open(path) {
                    Ok(pin) => pin,
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                        cache_generation_changed = true;
                        continue;
                    }
                    Err(err) => return Err(TextError::other(format!(
                        "failed to open GGUF weight cache {}: {err}", path.display(),
                    ))),
                };
                let result = gguf::load_cache_steps(
                    model, path, &pin, stream_ple, stream_embed, direct_head.map(|_| head_key),
                ).await.and_then(|skipped_head| {
                    if skipped_head {
                        self.load_gguf_cached_head(head_key, &pin, path)
                            .map_err(gguf::CacheLoadError::Fatal)?;
                    }
                    Ok(skipped_head)
                });
                yield_load_step().await;
                #[cfg(test)]
                gguf_test_cache_event(path, GgufTestCacheEvent::WarmReplace);
                let verified = pin.verify();
                if gguf_cache_replaced(path, &pin)? {
                    unsafe { vf_text_model_clear_weights(model) };
                    cache_generation_changed = true;
                    continue;
                }
                verified.map_err(|err| file_error(path, err))?;
                match result {
                    Ok(skipped_head) => {
                        direct_head_attempted = skipped_head;
                        hit_cache = Some((path.to_path_buf(), pin));
                        break;
                    }
                    Err(gguf::CacheLoadError::Corrupt) => {
                        #[cfg(not(test))]
                        if !quant_convert::is_quiet() {
                            eprintln!(
                                "vesperforge: note: ignoring corrupt GGUF quant cache {}, rebuilding from checkpoint",
                                path.display()
                            );
                        }
                        cache_generation_changed |= remove_corrupt_gguf_cache(full_cache, path, &pin)?;
                    }
                    Err(gguf::CacheLoadError::Fatal(err)) => return Err(err),
                }
            }
        }
        if hit_cache.is_none() {
            let uncached_head = direct_head.filter(|_| dir.is_none() || cache_generation_changed);
            checkpoint
                .load_weight_steps(model, self.mtp, stream_ple, stream_embed, uncached_head.is_some())
                .await?;
            if let Some((shard, tensor, rows, cols)) = uncached_head {
                direct_head_attempted = true;
                if !self.pack_head_range(head_key, &shard.pin, Path::new("GGUF output.weight"),
                                         tensor.offset, rows, cols)? {
                    checkpoint.load_output_head_tensor(model, self.mtp)?;
                }
            }
        }
        self.loaded_weight_bytes = total_weight_bytes;
        if let Some((engine, _)) = ple_standby {
            if stream_ple {
                self.streamed_table_bytes = ple_bytes.resident;
                engine.activate();
            }
            self.set_engram_stream(engine, stream_ple);
            self.has_standby_tables = !stream_ple;
        }
        let embed_prefix = if checkpoint.is_glm() { "model.language_model.embed_tokens" } else { TEXT_EMBED_PREFIX };
        if let Some(table) = embed_standby {
            if stream_embed {
                self.streamed_table_bytes = self.streamed_table_bytes.saturating_add(embed_bytes.resident);
                table.activate();
            }
            self.set_text_embed_source(embed_prefix, &table, stream_embed)?;
            self.text_embedding = Some(table);
            self.has_standby_tables |= !stream_embed;
        }
        self.resident_tables_evicted
            .store(!self.has_standby_tables, Ordering::Release);
        let mut loaded = hit_cache.is_some();
        #[cfg(test)]
        let validate_model = check_model && !GGUF_TEST_SMALL_VOCAB.get();
        #[cfg(not(test))]
        let validate_model = check_model;
        if validate_model {
            self.apply_flash_draft_head_policy();
            if let Err(err) = native_call(|err, cap| unsafe { vf_text_model_check_gguf(model, err, cap) }) {
                if let Some((bad_cache, pin)) = hit_cache.take() {
                    #[cfg(test)]
                    if GGUF_TEST_CACHE_EVENT.get() == Some(GgufTestCacheEvent::MissingNorm) {
                        GGUF_TEST_CACHE_EVENT.set(None);
                        assert!(err.to_string().contains("hc_norm.weight"), "{err}");
                        let mut packed = false;
                        assert!(self.visit_weight_layout(|name, encoding, _, _, _, _| {
                            if name == "language_model.lm_head.weight" {
                                packed = encoding == "PACKED_BF16";
                            }
                        }));
                        assert!(packed, "the corrupt full cache must reach validation with a packed head");
                    }
                    #[cfg(not(test))]
                    if !quant_convert::is_quiet() {
                        eprintln!(
                            "vesperforge: note: ignoring invalid GGUF quant cache {}, rebuilding from checkpoint",
                            bad_cache.display()
                        );
                    }
                    unsafe { vf_text_model_clear_weights(model) };
                    cache_generation_changed |= remove_corrupt_gguf_cache(
                        full_cache.as_deref().expect("cache hit has a cache key"), &bad_cache, &pin,
                    )?;
                    drop(pin);
                    direct_head_attempted = false;
                    loaded = false;
                    checkpoint
                        .load_weight_steps(model, self.mtp, stream_ple, stream_embed, false)
                        .await?;
                    if let Some(table) = self.text_embedding.as_deref() {
                        self.set_text_embed_source(embed_prefix, table, stream_embed)?;
                    }
                    self.apply_flash_draft_head_policy();
                    native_call(|err, cap| unsafe { vf_text_model_check_gguf(model, err, cap) })?;
                } else {
                    return Err(err);
                }
            }
        }
        let source = Arc::new(source);
        if !loaded && !cache_generation_changed
            && let (Some(dir), Some(full_cache), Some(stream_cache)) = (dir, full_cache, stream_cache)
            && checkpoint.cache_path_steps(dir, self.mtp).await? == full_cache
        {
            // A shard written after its header was read must not reach the persistent cache.
            let path = if stream_at_load { &stream_cache } else { &full_cache };
            let source_check = source.clone();
            let saved = gguf::save_cache_steps(model, path, &full_cache, move || verify_unchanged(&source_check)).await?;
            #[cfg(test)]
            let saved = saved.filter(|_| !gguf_test_cache_event(path, GgufTestCacheEvent::NoSavedFd));
            if direct_head.is_some()
                && let Some(file) = saved
                && let Ok(pin) = PinnedShard::new(file)
                && let Ok(header) = StHeader::read(&pin.file)
                && header.entries.get(&format!("{head_key}.weight"))
                    .and_then(|entry| entry.get("dtype")).and_then(|dtype| dtype.as_str()) == Some("BF16")
            {
                let name = cstring(format!("{head_key}.weight").as_bytes())?;
                if unsafe { vf_text_model_erase_weight(model, name.as_ptr()) } {
                    mlx_synchronize_and_clear_cache();
                    let result = self.load_gguf_cached_head(head_key, &pin, path);
                    #[cfg(test)]
                    gguf_test_cache_event(path, GgufTestCacheEvent::ColdReplace);
                    if gguf_cache_replaced(path, &pin)? {
                        unsafe { vf_text_model_erase_weight(model, name.as_ptr()) };
                        checkpoint.load_output_head_tensor(model, self.mtp)?;
                    } else {
                        result?;
                        direct_head_attempted = true;
                    }
                }
            }
        }
        verify_unchanged(&source)?;
        if check_model && !direct_head_attempted {
            self.prepare_gguf_head(checkpoint)?;
        }
        let actual_resident = unsafe { vf_text_model_weight_bytes(model) };
        self.loaded_weight_bytes = actual_resident.saturating_add(self.streamed_table_bytes);
        self.source = Some(source);
        Ok(self)
    }

    fn load_gguf_cached_head(&self, key: &str, pin: &PinnedShard, path: &Path) -> Result<(), TextError> {
        let name = format!("{key}.weight");
        if !self.try_load_packed_head_from_fd(key, pin, path, &name)? {
            TextShardLoad::open(pin, path)?.step(self, &[name])?;
        }
        pin.verify().map_err(|err| file_error(path, err))
    }

    fn prepare_gguf_head(&self, checkpoint: &gguf::Checkpoint) -> Result<(), TextError> {
        // Cache reloads can give a tied output its own buffer. Consult the source header.
        if checkpoint.shards.iter().flat_map(|shard| &shard.tensors).any(|tensor| tensor.name == "output.weight") {
            native_call(|err, cap| unsafe { vf_text_model_prepare_gguf_head(self.native.as_ptr(), err, cap) })?;
        }
        Ok(())
    }

    /// Load the tensors of `source`, the pinned checkpoint, or of its conversion. Every read
    /// goes through a pinned descriptor, so the source fingerprint names what loaded.
    async fn finish_load(
        self,
        source: PinnedSource,
        quant: &Quantization,
        accepts: impl Fn(&str) -> bool,
        needs_index: bool,
        ple: Option<(&[u8], usize)>,
        text_embed: Option<TextEmbedSpec>,
        convert: &quant_convert::Options,
        model_limit: Option<u64>,
    ) -> Result<Self, TextError> {
        let mut model = self;
        // Native kernels read exact-preserving routes from the model, never from getenv.
        unsafe { vf_text_model_set_routing(model.native.as_ptr(), &model.routing) };
        let converted: PinnedSource;
        let cached: Quantization;
        // The native model starts from these defaults. A converted cache names every packed
        // tensor explicitly, so its own defaults never apply.
        let source_quant = quant;
        let defaults = quant.native_defaults();
        let root = source.root().to_path_buf();
        let changed = |err: std::io::Error| TextError::other(format!("weights changed during load: {err}"));
        let hf_convert = quant.source.needs_conversion()
            || quant_convert::needs_hf_normalization(
                &source,
                quant,
                &accepts,
                model.glm_prefill_width.is_some(),
            )
            .map_err(|err| file_error(&root, err))?;
        if hf_convert && quant.oqh.is_some() {
            return Err(file_error(&root, "rotated expert banks need MLX tensors"));
        }
        let (loading, quant) = if hf_convert {
            let host = host_memory_bytes().unwrap_or(0);
            let Some(cache) = convert.cache.as_deref() else {
                let mut ple_table_meta = None;
                let (layouts, picked, loaded_bytes) = quant_convert::stream_steps(
                    &source,
                    quant,
                    &accepts,
                    convert.target,
                    host,
                    model_limit,
                    |expected, ple_bytes| {
                        ple_table_meta = record_ple_load(
                            model.stream_mode, ple_bytes, ple_bytes, 0, expected, false, "SafeTensors",
                        );
                        check_startup_weights(expected, 0, host, crate::bench_memory::wired_limits(), model_limit)
                    },
                    &mut |batch| model.adopt(batch).map_err(|err| err.message),
                )
                .await
                .map_err(|err| {
                    if err.is_wired_admission() {
                        err
                    } else {
                        file_error(&root, err.message)
                    }
                })?;
                model.loaded_weight_bytes = loaded_bytes;
                model.ple_table_meta = ple_table_meta;
                model.effective_weight_fingerprint = crate::session_cache::effective_weights_fingerprint(
                    Some(picked.name()),
                    defaults,
                    &source_quant.source,
                    &layouts,
                );
                model.send_layouts(&layouts, defaults)?;
                model.apply_flash_draft_head_policy();
                let mut load_cache = non_glm_load_cache_lease(
                    crate::governor::WiredLimitArbiter::global(),
                    model.glm_prefill_width.is_some(),
                )?;
                native_call(|err, cap| unsafe { vf_text_model_check(model.native.as_ptr(), err, cap) })?;
                finish_load_cache_lease(&mut load_cache)?;
                let actual_resident = unsafe { vf_text_model_weight_bytes(model.native.as_ptr()) };
                model.loaded_weight_bytes = if actual_resident > 0 { actual_resident } else { loaded_bytes };
                source.verify().map_err(changed)?;
                model.source = Some(Arc::new(source));
                return Ok(model);
            };
            let dir = quant_convert::cached_pinned_steps(
                &source,
                quant,
                &accepts,
                convert.target,
                host,
                cache,
            )
            .await
            .map_err(|err| file_error(&root, err))?;
            converted = PinnedSource::open(&dir).map_err(|err| file_error(&dir, err))?;
            let raw: serde_json::Value = serde_json::from_slice(converted.config())
                .map_err(|err| file_error(&dir.join("config.json"), err))?;
            cached = Quantization::from_config(&raw).map_err(|err| file_error(&dir, err))?;
            (&converted, &cached)
        } else {
            (&source, quant)
        };
        let path = loading.root();
        let pinned = |shard: &Path| loading.shard(shard).cloned();
        let ple_layers = ple
            .filter(|_| model.stream_mode != StreamMode::Never)
            .map(|(plan, head_width)| ple::eligible_layers(plan, head_width, quant))
            .unwrap_or_default();

        let limits = crate::bench_memory::wired_limits();
        let host = host_memory_bytes().unwrap_or(0);
        let wired = crate::governor::current_wired_limit();
        let glm = model.glm_prefill_width.is_some();
        let cooperative = cooperative_load();
        let mut load_cache = non_glm_load_cache_lease(
            crate::governor::WiredLimitArbiter::global(),
            glm,
        )?;
        let head_key = if glm { "lm_head" } else { "language_model.lm_head" };
        let tied_head = text_embed.is_some_and(|embed| embed.tie_word_embeddings);
        // The GLM NextN layer is a trunk-named layer that loads only with the head.
        let oqh_heads: &[&str] = if glm { &crate::glm53::NEXTN_PREFIXES } else { &[] };
        if glm && let Some(index) = loading.index() {
            let index: Index = serde_json::from_slice(index)
                .map_err(|err| file_error(&path.join("model.safetensors.index.json"), err))?;
            crate::glm53::check_names(index.weight_map.keys().map(String::as_str), |name| {
                oqh::model_name(name).unwrap_or_else(|| name.to_owned())
            })
            .map_err(TextError::other)?;
        }
        if let Some((metadata, mut shards)) = read_text_checkpoint_index(path, loading.index(), &accepts, needs_index)? {
            // Rotations and quantization entries resolve under the stored names, so that each
            // entry keeps its own module. The model then reads them under its names.
            let masks = take_oqh_masks(quant, &mut shards, &accepts, oqh_heads, pinned)?;
            let layouts = quant
                .packed_layouts(loaded_names(shards.iter().flat_map(|(_, names)| names)).iter().map(String::as_str))
                .map_err(TextError::other)?;
            let layouts = model_layouts(layouts, glm)?;
            let conversion_target = if hf_convert {
                metadata.as_deref().and_then(|meta| meta.conversion_target.as_deref())
            } else {
                None
            };
            model.effective_weight_fingerprint = crate::session_cache::effective_weights_fingerprint(
                conversion_target,
                defaults,
                &source_quant.source,
                &layouts,
            );
            model.send_layouts(&layouts, defaults)?;
            model.send_oqh(quant, &masks)?;
            let glm_standby = if model.stream_mode != StreamMode::Never && model.glm_prefill_width.is_some() {
                glm_embed::load_indexed(quant, &shards, pinned)
                    .map_err(|(shard, err)| file_error(&shard, err))?
            } else {
                None
            };
            let text_embed_standby = text_embed
                .filter(|_| model.stream_mode != StreamMode::Never)
                .map(|s| {
                    glm_embed::load_text_embed_indexed(
                        s.prefix, s.vocab_size, s.hidden_size, s.tie_word_embeddings,
                        quant, &shards, engram_stream::embed_cache_limit_for_host(host), pinned,
                    )
                    .map_err(|(shard, err)| file_error(&shard, err))
                })
                .transpose()?
                .flatten();
            let engram_standby = ple::load_indexed(&ple_layers, &shards, ple::default_cache_bytes(), pinned)
                .map_err(|(shard, err)| file_error(&shard, err))?;
            let mut ple_bytes = 0;
            let total_bytes = accepted_checkpoint_bytes(&shards, pinned, &mut ple_bytes)?;
            model.loaded_weight_bytes = total_bytes;
            let ple_streamable = engram_standby.as_ref().map_or(0, |(_, _, b)| b.resident);
            let embed_streamable = text_embed_standby.as_ref().map_or(0, |e| e.bytes.resident);
            let table_bytes = glm_standby.as_ref().map_or(0, |(_, b)| b.resident)
                + ple_streamable
                + embed_streamable;
            let expected = load_policy::resident_after_streaming(
                total_bytes, table_bytes, model.stream_mode, model.streams, limits, model_limit.unwrap_or(wired),
            );
            let stream_at_load = expected < total_bytes;
            model.ple_table_meta = record_ple_load(
                model.stream_mode, ple_bytes, ple_bytes, ple_streamable, total_bytes,
                stream_at_load, "SafeTensors",
            );
            if let Some((engine, _, _)) = &engram_standby {
                engine.set_cache_limit(load_policy::ple_cache_limit_bytes(
                    host, wired, total_bytes.saturating_sub(table_bytes),
                ));
            }
            let cache_limit = if stream_at_load {
                glm_standby.as_ref().map_or(0, |(table, _)| table.cache_limit() as u64)
                    .saturating_add(text_embed_standby.as_ref().map_or(0, |e| e.table.cache_limit() as u64))
                    .saturating_add(engram_standby.as_ref().map_or(0, |(engine, _, _)| engine.cache_limit() as u64))
            } else {
                0
            };
            check_startup_weights(expected, cache_limit, host, limits, model_limit)?;
            if stream_at_load {
                model.streamed_table_bytes = table_bytes;
            }
            if let Some((table, _)) = glm_standby
                && model.stream_mode != StreamMode::Never
            {
                if stream_at_load {
                    if model.stream_mode == StreamMode::Auto && !quant_convert::is_quiet() {
                        eprintln!("vesperforge: note: streaming GLM embedding table from disk");
                    }
                    table.activate();
                    for (_, names) in &mut shards {
                        names.retain(|name| !glm_embed::is_tensor(name));
                    }
                } else {
                    model.has_standby_tables = true;
                }
                model.set_glm_stream(table, stream_at_load);
            }
            if let Some(matched) = model.bind_text_embed(text_embed, text_embed_standby, stream_at_load)? {
                for (_, names) in &mut shards {
                    names.retain(|name| !matched.iter().any(|m| m == name));
                }
            }
            if let Some((engine, engram_prefixes, _)) = engram_standby
                && model.stream_mode != StreamMode::Never
            {
                if stream_at_load {
                    engine.activate();
                    for (_, names) in &mut shards {
                        names.retain(|name| !ple::is_any_tensor(&engram_prefixes, name));
                    }
                } else {
                    model.has_standby_tables = true;
                }
                model.set_engram_stream(engine, stream_at_load);
            }
            model
                .resident_tables_evicted
                .store(stream_at_load || !model.has_standby_tables, Ordering::Release);
            if model.try_pack_safetensors_head(head_key, tied_head, &mut shards, pinned)? {
                yield_with_load_cache(crate::governor::WiredLimitArbiter::global(), &mut load_cache, cooperative).await?;
            }
            let single_shard = shards.len() == 1;
            for (shard, names) in shards {
                if names.is_empty() {
                    continue;
                }
                let file = pinned(&shard).map_err(|err| file_error(&shard, err))?;
                let width = if single_shard {
                    LOAD_TENSORS_PER_STEP
                } else {
                    names.len()
                };
                let mut loading = TextShardLoad::open(&file, &shard)?;
                for batch in names.chunks(width) {
                    loading.step(&model, batch)?;
                    yield_with_load_cache(crate::governor::WiredLimitArbiter::global(), &mut load_cache, cooperative).await?;
                }
            }
        } else {
            let shard = path.join("model.safetensors");
            let file = pinned(&shard).map_err(|err| file_error(&shard, err))?;
            let header = crate::moss_lora::SafetensorsHeader::read_from_fd(&file.file, &shard)
                .map_err(|err| file_error(&shard, err))?;
            // A rotated checkpoint names every tensor it loads, so that each loads under its
            // model name and the signs stay out of the model.
            let mut rotated = vec![(shard.clone(), single_shard_names(header.tensors.keys(), &accepts))];
            let masks = take_oqh_masks(quant, &mut rotated, &accepts, oqh_heads, pinned)?;
            let layouts = quant
                .packed_layouts(loaded_names(rotated[0].1.iter()).iter().map(String::as_str))
                .map_err(TextError::other)?;
            let layouts = model_layouts(layouts, glm)?;
            model.effective_weight_fingerprint = crate::session_cache::effective_weights_fingerprint(
                None,
                defaults,
                &source_quant.source,
                &layouts,
            );
            model.send_layouts(&layouts, defaults)?;
            model.send_oqh(quant, &masks)?;
            let mut ple_bytes = 0;
            let single_total_bytes = shard_accepted_bytes(&file.file, &shard, &[], Some(&accepts), &mut ple_bytes)?;
            model.loaded_weight_bytes = single_total_bytes;
            let mut names = if quant.oqh.is_some() {
                std::mem::take(&mut rotated[0].1)
            } else {
                Vec::new()
            };
            let text_embed_standby = text_embed
                .filter(|_| model.stream_mode != StreamMode::Never)
                .map(|s| {
                    glm_embed::load_text_embed_single(
                        s.prefix, s.vocab_size, s.hidden_size, s.tie_word_embeddings,
                        quant, &file, engram_stream::embed_cache_limit_for_host(host),
                    )
                    .map_err(|err| file_error(&shard, err))
                })
                .transpose()?
                .flatten();
            let standby = ple::load_single(&ple_layers, &file, ple::default_cache_bytes())
                .map_err(|err| file_error(&shard, err))?;
            let ple_streamable = standby.as_ref().map_or(0, |(_, _, _, bytes)| bytes.resident);
            let embed_streamable = text_embed_standby.as_ref().map_or(0, |e| e.bytes.resident);
            let streamable = ple_streamable.saturating_add(embed_streamable);
            let expected = load_policy::resident_after_streaming(
                single_total_bytes, streamable, model.stream_mode, model.streams, limits, model_limit.unwrap_or(wired),
            );
            let stream_at_load = expected < single_total_bytes;
            model.ple_table_meta = record_ple_load(
                model.stream_mode, ple_bytes, ple_bytes, ple_streamable, single_total_bytes,
                stream_at_load, "SafeTensors",
            );
            if let Some((engine, _, _, _)) = &standby {
                engine.set_cache_limit(load_policy::ple_cache_limit_bytes(
                    host, wired, single_total_bytes.saturating_sub(streamable),
                ));
            }
            let cache_limit = standby.as_ref().map_or(0, |(engine, _, _, _)| engine.cache_limit() as u64)
                .saturating_add(text_embed_standby.as_ref().map_or(0, |e| e.table.cache_limit() as u64));
            check_startup_weights(expected, if stream_at_load { cache_limit } else { 0 }, host, limits, model_limit)?;
            if stream_at_load && model.stream_mode != StreamMode::Never {
                model.streamed_table_bytes = streamable;
            }
            if let Some((engine, engram_prefixes, file_keys, _)) = standby
                && model.stream_mode != StreamMode::Never
            {
                if stream_at_load {
                    engine.activate();
                    if quant.oqh.is_some() {
                        names.retain(|name| !ple::is_any_tensor(&engram_prefixes, name));
                    } else {
                        names.extend(file_keys.into_iter().filter(|name| {
                            accepts(name)
                                && name != "language_model.lm_head"
                                && !ple::is_any_tensor(&engram_prefixes, name)
                        }));
                    }
                } else {
                    model.has_standby_tables = true;
                }
                model.set_engram_stream(engine, stream_at_load);
            }
            if let Some(matched) = model.bind_text_embed(text_embed, text_embed_standby, stream_at_load)? {
                if names.is_empty() {
                    names = std::mem::take(&mut rotated[0].1);
                }
                names.retain(|name| !matched.iter().any(|m| m == name));
            }
            model
                .resident_tables_evicted
                .store(stream_at_load || !model.has_standby_tables, Ordering::Release);
            if names.is_empty() && !rotated[0].1.is_empty() {
                names = rotated.remove(0).1;
            }
            let mut shards = [(shard, names)];
            let packed_head = model.try_pack_safetensors_head(head_key, tied_head, &mut shards, pinned)?;
            let [(shard, names)] = shards;
            if packed_head {
                yield_with_load_cache(crate::governor::WiredLimitArbiter::global(), &mut load_cache, cooperative).await?;
            }
            if !names.is_empty() {
                let mut loading = TextShardLoad::open(&file, &shard)?;
                for batch in names.chunks(LOAD_TENSORS_PER_STEP) {
                    loading.step(&model, batch)?;
                    yield_with_load_cache(crate::governor::WiredLimitArbiter::global(), &mut load_cache, cooperative).await?;
                }
            } else if !packed_head {
                return Err(file_error(&shard, "missing text tensors"));
            }
        }
        model.apply_flash_draft_head_policy();
        native_call(|err, cap| unsafe { vf_text_model_check(model.native.as_ptr(), err, cap) })?;
        finish_load_cache_lease(&mut load_cache)?;
        let actual_resident = unsafe { vf_text_model_weight_bytes(model.native.as_ptr()) };
        if actual_resident > 0 {
            model.loaded_weight_bytes = actual_resident.saturating_add(model.streamed_table_bytes);
        }
        loading.verify().map_err(changed)?;
        source.verify().map_err(changed)?;
        model.source = Some(Arc::new(source));
        Ok(model)
    }

    fn try_pack_safetensors_head(
        &self,
        head_key: &str,
        tie_word_embeddings: bool,
        shards: &mut [(PathBuf, Vec<String>)],
        pinned: impl Fn(&Path) -> std::io::Result<PinnedShard>,
    ) -> Result<bool, TextError> {
        if tie_word_embeddings || !packed_head_env_enabled() {
            return Ok(false);
        }
        let mut candidate = None;
        for (shard, (_, names)) in shards.iter().enumerate() {
            for (index, name) in names.iter().enumerate() {
                let renamed = oqh::model_name(name);
                let key = self.model_key(renamed.as_deref().unwrap_or(name));
                match key.strip_prefix(head_key) {
                    Some(".weight") => {
                        if renamed.is_some() || candidate.replace((shard, index)).is_some() {
                            return Ok(false);
                        }
                    }
                    Some(suffix) if is_head_companion(suffix) => return Ok(false),
                    _ => {}
                }
            }
        }
        let Some((shard, index)) = candidate else { return Ok(false); };
        let (path, names) = &mut shards[shard];
        let file = pinned(path).map_err(|err| file_error(path, err))?;
        if self.try_load_packed_head_from_fd(head_key, &file, path, &names[index])? {
            names.remove(index);
            return Ok(true);
        }
        Ok(false)
    }

    fn try_pack_deepseek_head(
        &self,
        manifest: &DeepSeek41Manifest,
        pinned: &BTreeMap<PathBuf, PinnedShard>,
    ) -> Result<bool, TextError> {
        // DeepSeek keeps its own VESPERFORGE_DSV41_PACKED_HEAD=0 control.
        let tensors = manifest.tensors();
        if env::var_os("VESPERFORGE_DSV41_PACKED_HEAD").is_some_and(|v| v == "0")
            || manifest.quantization("head").is_some()
            || manifest.oqh_masks().iter().any(|mask| mask.prefix == "head")
            || tensors.keys().any(|key| key.strip_prefix("head").is_some_and(is_head_companion))
        {
            return Ok(false);
        }
        let Some(head) = tensors.get("head.weight") else { return Ok(false); };
        self.try_load_packed_head_from_fd("head", &pinned[&head.path], &head.path, &head.name)
    }

    fn try_load_packed_head_from_fd(
        &self, key: &str, shard: &PinnedShard, path: &Path, stored_name: &str,
    ) -> Result<bool, TextError> {
        shard.verify().map_err(|err| file_error(path, err))?;
        let header = StHeader::read(&shard.file).map_err(|err| file_error(path, err))?;
        let Some(value) = header.entries.get(stored_name) else { return Ok(false); };
        let entry: StEntry = Deserialize::deserialize(value).map_err(|err| file_error(path, err))?;
        let [rows, cols] = entry.shape.as_slice() else { return Ok(false); };
        let (Ok(rows), Ok(cols)) = (i32::try_from(*rows), i32::try_from(*cols)) else { return Ok(false); };
        let elements = rows as u64 * cols as u64;
        if entry.dtype != "BF16" || !packed_head_geometry(rows, cols) {
            return Ok(false);
        }
        let Ok(range) = header.range(&entry, elements as usize * 2) else { return Ok(false); };
        for (name, value) in &header.entries {
            if name != stored_name {
                let other = Deserialize::deserialize(value).ok()
                    .and_then(|entry| header.byte_range(&entry).ok());
                if other.is_none_or(|other| other.start < range.end && range.start < other.end
                    && !other.is_empty())
                {
                    return Ok(false);
                }
            }
        }
        self.pack_head_range(key, shard, path, range.start as u64, rows, cols)
    }

    fn pack_head_range(
        &self, key: &str, shard: &PinnedShard, path: &Path, offset: u64, rows: i32, cols: i32,
    ) -> Result<bool, TextError> {
        shard.verify().map_err(|err| file_error(path, err))?;
        let key = cstring(key.as_bytes())?;
        let label = cstring(path.as_os_str().as_bytes())?;
        let mut packed = false;
        native_call(|err, cap| unsafe {
            vf_text_load_packed_head(
                self.native.as_ptr(), key.as_ptr(), shard.file.as_raw_fd(), offset,
                rows, cols, label.as_ptr(), &mut packed, err, cap,
            )
        })?;
        shard.verify().map_err(|err| file_error(path, err))?;
        if packed {
            record_loaded_bytes(rows as u64 * cols as u64 * 2);
        }
        Ok(packed)
    }

    /// The name under which the model reads the stored tensor or module `name`. A GLM model
    /// reads the canonical layout, so mlx-vlm names take it here (see `glm53::model_name`).
    fn model_key(&self, name: &str) -> String {
        if self.glm_prefill_width.is_some() {
            crate::glm53::model_name(name).unwrap_or_else(|| name.to_owned())
        } else {
            name.to_owned()
        }
    }

    /// Send the sign masks of the rotated projections and mix them into the effective weight
    /// fingerprint. A checkpoint without `"omlx_oqh"` sends nothing.
    fn send_oqh(&mut self, quant: &Quantization, masks: &[oqh::Mask]) -> Result<(), TextError> {
        let Some(config) = &quant.oqh else {
            return Ok(());
        };
        for mask in masks {
            let prefix = cstring(self.model_key(&mask.prefix).as_bytes())?;
            native_call(|err, cap| unsafe {
                vf_text_oqh_mask(
                    self.native.as_ptr(),
                    prefix.as_ptr(),
                    mask.block,
                    mask.cols as i32,
                    mask.words.as_ptr(),
                    mask.words.len(),
                    err,
                    cap,
                )
            })?;
        }
        self.effective_weight_fingerprint = oqh::fingerprint(self.effective_weight_fingerprint, config, masks);
        Ok(())
    }

    /// Send the layout of every packed tensor that differs from the model defaults.
    fn send_layouts(
        &self,
        layouts: &BTreeMap<String, QuantSpec>,
        defaults: QuantSpec,
    ) -> Result<(), TextError> {
        for (prefix, spec) in layouts.iter().filter(|(_, spec)| **spec != defaults) {
            let prefix = cstring(prefix.as_bytes())?;
            native_call(|err, cap| unsafe {
                vf_text_quantization(
                    self.native.as_ptr(),
                    prefix.as_ptr(),
                    spec.group_size,
                    spec.bits,
                    spec.mode.code(),
                    err,
                    cap,
                )
            })?;
        }
        Ok(())
    }

    /// Move converted tensors from a native conversion batch into the model.
    fn adopt(&self, batch: *mut c_void) -> Result<(), TextError> {
        native_call(|err, cap| unsafe { vf_text_adopt_tensors(self.native.as_ptr(), batch, err, cap) })
    }

    fn set_glm_stream(&mut self, table: Box<GlmStreamEmbed>, active: bool) {
        // SAFETY: The boxed GlmStreamEmbed stays pinned until after vf_text_model_free.
        unsafe {
            vf_glm_set_stream_embedding(
                self.native.as_ptr(),
                (&*table as *const GlmStreamEmbed).cast(),
                GlmStreamEmbed::lookup_fn(),
                active,
            );
        }
        self.glm_embedding = Some(table);
    }

    fn bind_text_embed(
        &mut self,
        spec: Option<TextEmbedSpec>,
        loaded: Option<glm_embed::LoadedTextEmbed>,
        stream_at_load: bool,
    ) -> Result<Option<Vec<String>>, TextError> {
        let (Some(spec), Some(loaded)) = (spec, loaded) else {
            return Ok(None);
        };
        if self.stream_mode == StreamMode::Never {
            return Ok(None);
        }
        let strip = if stream_at_load {
            loaded.table.activate();
            Some(loaded.matched_names)
        } else {
            self.has_standby_tables = true;
            None
        };
        self.set_text_embed_source(spec.prefix, &loaded.table, stream_at_load)?;
        self.text_embedding = Some(loaded.table);
        Ok(strip)
    }

    fn install_text_embedding(&mut self, prefix: &str, table: Box<StreamEmbed>, active: bool) -> Result<(), TextError> {
        self.set_text_embed_source(prefix, &table, active)?;
        if active {
            table.activate();
            self.streamed_table_bytes += table.table_bytes();
        }
        self.text_embedding = Some(table);
        self.has_standby_tables = !active;
        self.resident_tables_evicted.store(active, Ordering::Release);
        Ok(())
    }

    fn set_text_embed_source(&self, prefix: &str, table: &StreamEmbed, active: bool) -> Result<(), TextError> {
        let prefix = cstring(prefix.as_bytes())?;
        let (bits, group_size, f16_data, encoding, row_bytes) = match table.encoding() {
            EmbedEncoding::Dense { f16 } => (0, 0, f16, u32::MAX, 0),
            EmbedEncoding::Affine { group_size, bits, f16_scales } => {
                (bits as i32, group_size as i32, f16_scales, u32::MAX, 0)
            }
            EmbedEncoding::Gguf { encoding, row_bytes } => (0, 0, false, encoding as u32, row_bytes as i32),
        };
        // SAFETY: The boxed StreamEmbed stays pinned until after vf_text_model_free in Drop.
        let installed = unsafe {
            vf_text_set_stream_embedding(
                self.native.as_ptr(), prefix.as_ptr(),
                table.vocab_size() as i32, table.hidden_size() as i32,
                bits, group_size, f16_data, encoding, row_bytes,
                (table as *const StreamEmbed).cast(), StreamEmbed::lookup_fn(), active,
            )
        };
        if !installed {
            return Err(TextError::other("Bailing rejected the embedding stream".into()));
        }
        Ok(())
    }

    pub fn ple_stream_summary(&self) -> Option<PleStreamSummary> {
        let meta = self.ple_table_meta.as_ref()?;
        let engine = self.ple_tables.as_deref();
        let active = engine.is_some() && self.resident_tables_evicted.load(Ordering::Acquire);
        let (hits, misses) = engine.map_or((0, 0), EngramStreamEngine::cache_counts);
        Some(PleStreamSummary {
            active,
            mode: match self.stream_mode {
                StreamMode::Auto => "auto",
                StreamMode::Always => "always",
                StreamMode::Never => "never",
            },
            disk_table_bytes: meta.disk_bytes,
            streamed_table_bytes: engine.filter(|_| active).map_or(0, EngramStreamEngine::table_bytes),
            resident_table_bytes: if active {
                meta.repacked_bytes.saturating_sub(meta.streamable_repacked_bytes)
            } else {
                meta.repacked_bytes
            },
            cache_limit_bytes: engine.map_or(0, EngramStreamEngine::cache_limit),
            cache_allocated_bytes: engine.map_or(0, EngramStreamEngine::cache_allocated_bytes),
            hits,
            misses,
        })
    }

    fn set_engram_stream(&mut self, engine: Box<EngramStreamEngine>, active: bool) {
        for binding in engine.bindings() {
            // SAFETY: The boxed EngramStreamEngine and contexts stay pinned until Drop.
            unsafe {
                vf_text_set_ple_stream_layer(
                    self.native.as_ptr(),
                    binding.layer_idx,
                    binding.tables,
                    binding.shard_rows,
                    binding.head_width,
                    binding.group_size,
                    binding.bits,
                    binding.gguf_encoding.map_or(u32::MAX, |encoding| encoding as u32),
                    binding.f16_scales,
                    binding.pack,
                    binding.prefetch,
                    active,
                );
            }
        }
        if active {
            reclaim_telemetry::record_ple_eviction();
        }
        self.ple_tables = Some(engine);
    }

    fn apply_flash_draft_head_policy(&self) {
        if !self.mtp || !self.is_flash_next() {
            return;
        }
        let native = self.native.as_ptr();
        let hidden = unsafe { vf_flash_model_hidden_size(native) };
        let draft_bytes = crate::load_policy::flash_mtp_draft_head_bytes(self.vocab_size, hidden, 3);
        let resident = unsafe { vf_text_model_weight_bytes(native) };
        let is_ultra_gpu = unsafe { vf_device_is_ultra() };
        let allowed = crate::load_policy::flash_mtp_draft_head_admitted(
            resident,
            draft_bytes,
            self.streams,
            crate::bench_memory::wired_limits(),
            crate::bench_memory::live_metal_headroom(),
            self.policy_cap_bytes,
            is_ultra_gpu,
        );
        #[cfg(not(test))]
        if self.streams == 1 && !is_ultra_gpu && draft_bytes > 0 && !allowed && !quant_convert::is_quiet() {
            eprintln!(
                "vesperforge: note: Flash MTP 3-bit draft head disabled (insufficient unified memory headroom), using shared lm_head"
            );
        }
        unsafe { vf_flash_mtp_draft_head_policy(native, allowed) };
    }

    fn maybe_evict_resident_tables(
        &self,
        force_probe: bool,
        projected_tokens: usize,
        projected_kv_growth: u64,
    ) -> Result<(), TextError> {
        let memory_pressure = crate::bench_memory::live_memory_pressure;
        #[cfg(test)]
        let memory_pressure: fn() -> Option<(u64, u64)> = if self.ignore_live_host_pressure {
            || None
        } else {
            memory_pressure
        };
        let metal_headroom = crate::bench_memory::live_metal_headroom;
        #[cfg(test)]
        let metal_headroom: fn() -> Option<(u64, u64)> = if self.ignore_live_host_pressure {
            || None
        } else {
            metal_headroom
        };
        self.probe_resident_tables_with_reclaim(
            force_probe,
            projected_tokens,
            projected_kv_growth,
            memory_pressure,
            metal_headroom,
            // In-memory snapshots are the cheapest memory, so they go before the tables.
            || {
                crate::context_store::memory::clear_all();
                mlx_synchronize_and_clear_cache();
            },
        )
    }

    #[cfg(test)]
    fn probe_resident_tables(
        &self,
        force_probe: bool,
        projected_tokens: usize,
        projected_kv_growth: u64,
        memory_pressure: impl FnMut() -> Option<(u64, u64)>,
        metal_headroom: impl FnMut() -> Option<(u64, u64)>,
    ) -> Result<(), TextError> {
        self.probe_resident_tables_with_reclaim(
            force_probe,
            projected_tokens,
            projected_kv_growth,
            memory_pressure,
            metal_headroom,
            || {},
        )
    }

    fn probe_resident_tables_with_reclaim(
        &self,
        force_probe: bool,
        projected_tokens: usize,
        projected_kv_growth: u64,
        mut memory_pressure: impl FnMut() -> Option<(u64, u64)>,
        mut metal_headroom: impl FnMut() -> Option<(u64, u64)>,
        reclaim: impl FnOnce(),
    ) -> Result<(), TextError> {
        let gpu_tables = self.has_standby_tables
            && !self.resident_tables_evicted.load(Ordering::Acquire)
            && self.stream_mode == StreamMode::Auto;
        let host_engram_cache = self.deepseek_engram.as_ref()
            .is_some_and(|engram| engram.rows.cache_memory() != (0, 0));
        if !gpu_tables && !host_engram_cache {
            return Ok(());
        }
        let bucket = kv_capacity_bucket(projected_tokens);
        let prev_bucket = self.last_kv_probe_bucket.load(Ordering::Relaxed);
        let bucket_grew = bucket > prev_bucket;
        let now_ns = engram_stream::monotonic_now_ns();
        let prev_ns = self.last_memory_probe_ns.load(Ordering::Relaxed);
        if !force_probe
            && projected_kv_growth == 0
            && !bucket_grew
            && now_ns.saturating_sub(prev_ns) < engram_stream::PROBE_THROTTLE_NS
        {
            return Ok(());
        }
        self.last_memory_probe_ns.store(now_ns, Ordering::Relaxed);
        if bucket_grew {
            self.last_kv_probe_bucket.store(bucket, Ordering::Relaxed);
        }
        let table_bytes = self.ple_tables.as_ref().map_or(0, |p| p.table_bytes())
            + self.glm_embedding.as_ref().map_or(0, |g| g.table_bytes())
            + self.text_embedding.as_ref().map_or(0, |e| e.table_bytes());
        let metal_margin = table_bytes.clamp(8 << 30, 24 << 30);
        let mut sample_pressure = || {
            let host_tight = memory_pressure().is_some_and(|(reclaimable, pressure)| {
                engram_stream::should_evict_at_runtime(
                    StreamMode::Auto,
                    reclaimable.saturating_sub(projected_kv_growth),
                    pressure,
                    self.low_watermark_bytes,
                )
            });
            let metal_tight = gpu_tables && metal_headroom().is_some_and(|(allocated, recommended)| {
                let projected_allocated = allocated.saturating_add(projected_kv_growth);
                projected_allocated.saturating_add(metal_margin) > recommended
            });
            (host_tight, metal_tight)
        };
        let (host_tight, metal_tight) = sample_pressure();
        if !host_tight && !metal_tight {
            return Ok(());
        }
        reclaim();
        let (host_tight, metal_tight) = sample_pressure();
        if host_engram_cache && host_tight {
            self.shrink_host_cache(0);
        }
        if gpu_tables && (host_tight || metal_tight) {
            self.evict_gpu_resident_tables_bytes()?;
        }
        Ok(())
    }

    /// Why the sessions of finished lanes must be freed before `live` decodes again, or `None`
    /// while they can wait: no cache of `live` grows, system memory pressure is normal and the
    /// host keeps its low watermark. An unknown memory state frees them.
    pub fn retired_due<'s>(
        &self,
        live: impl IntoIterator<Item = &'s TextSession<'s>>,
    ) -> Option<&'static str> {
        if live.into_iter().any(|session| !session.decode_room()) {
            return Some("growth");
        }
        retired_memory_due(crate::bench_memory::live_memory_pressure(), self.low_watermark_bytes)
    }

    /// Evict resident PLE/Engram shards or GLM `embed_tokens` and switch live sessions
    /// to `F_NOCACHE` disk streaming without interrupting active generations.
    pub fn evict_resident_tables(&self) -> Result<bool, TextError> {
        self.evict_resident_tables_bytes()
            .map(|bytes| bytes > 0)
    }

    pub fn evict_resident_tables_bytes(&self) -> Result<u64, TextError> {
        let host = self.shrink_host_cache(0);
        self.evict_gpu_resident_tables_bytes().map(|gpu| gpu.saturating_add(host))
    }

    fn evict_gpu_resident_tables_bytes(&self) -> Result<u64, TextError> {
        if !self.has_standby_tables || self.resident_tables_evicted.load(Ordering::Acquire) {
            return Ok(0);
        }
        // Keep the resident tables when their files no longer hold the same weights.
        for guard in self.stream_guards() {
            guard.verify_all().map_err(|err| TextError::other(err.to_string()))?;
        }
        let cache_limit = self.ple_tables.as_deref().map_or(0, EngramStreamEngine::cache_limit)
            .saturating_add(self.glm_embedding.as_deref().map_or(0, GlmStreamEmbed::cache_limit))
            .saturating_add(self.text_embedding.as_deref().map_or(0, StreamEmbed::cache_limit));
        if cache_limit > 0 {
            let pressure = || (
                host_memory_bytes().unwrap_or(0),
                crate::bench_memory::live_memory_pressure().map(|(reclaimable, _)| reclaimable),
            );
            #[cfg(not(test))]
            let (host, available) = pressure();
            #[cfg(test)]
            let (host, available) = GGUF_TEST_MEMORY.with(|fixture| {
                fixture.get().map_or_else(pressure, |m| (m.host, Some(m.limits[1])))
            });
            let (limit, allocated) = self.deepseek_engram.as_ref()
                .map_or((0, 0), |engram| engram.rows.cache_memory());
            check_standby_stream_cache_fits_host(
                self.resident_weight_bytes().saturating_add(allocated),
                self.resident_table_bytes(),
                (cache_limit as u64).saturating_add(limit.saturating_sub(allocated)),
                host,
                available,
            )?;
        }
        if self.resident_tables_evicted.swap(true, Ordering::AcqRel) {
            return Ok(0);
        }
        let mut evicted = 0u64;
        let result = reclaim_telemetry::measure(|| native_call(|err, cap| unsafe {
            vf_text_evict_resident_tables(self.native.as_ptr(), &mut evicted, err, cap)
        }));
        self.evicted_table_bytes.fetch_add(evicted, Ordering::Release);
        if let Err(err) = result {
            self.resident_tables_evicted.store(false, Ordering::Release);
            return Err(err);
        }
        // Native eviction releases the resident tables before the host cache allocates.
        if let Some(ref ple) = self.ple_tables {
            if evicted > 0 {
                reclaim_telemetry::record_ple_eviction();
            }
            ple.activate();
        }
        if let Some(ref glm) = self.glm_embedding {
            glm.activate();
        }
        if let Some(ref embed) = self.text_embedding {
            embed.activate();
        }
        #[cfg(not(test))]
        if evicted > 0 && !quant_convert::is_quiet() {
            eprintln!(
                "vesperforge: note: evicted resident embedding tables ({:.1} GiB) to stream from disk",
                evicted as f64 / (1u64 << 30) as f64
            );
        }
        Ok(evicted)
    }

    /// Collect every streamed-table tamper guard owned by this model.
    fn stream_guards(&self) -> Vec<Arc<StreamGuard>> {
        [
            self.ple_tables.as_ref().map(|t| t.guard()),
            self.glm_embedding.as_ref().map(|t| t.guard()),
            self.text_embedding.as_ref().map(|t| t.guard()),
        ]
        .into_iter()
        .flatten()
        .cloned()
        .collect()
    }

    /// A handle that checks this model's streamed files away from its device thread.
    pub fn streaming_weights(&self) -> StreamingWeights {
        StreamingWeights {
            engram: self.deepseek_engram.as_ref().map(|engram| engram.rows.guard().clone()),
            guards: self.stream_guards(),
            streaming: self.resident_tables_evicted.clone(),
        }
    }

    /// Fail once a streamed weight file differs from the one this model loaded.
    pub fn verify_streaming_weights(&self) -> Result<(), TextError> {
        self.streaming_weights().verify()
    }

    /// The digest of the checkpoint files this model loaded, the one that
    /// [`weights_fingerprint_in_cache`](crate::session_cache::weights_fingerprint_in_cache)
    /// gives for unchanged files. It reads the pinned descriptors once, never the paths, so a
    /// file replaced after load can neither enter nor change it. Name snapshots with it.
    pub fn fingerprint_source_weights(&self, cache_dir: Option<&Path>) -> Result<[u8; 32], TextError> {
        if let Some(digest) = self.source_weight_fingerprint {
            return Ok(digest);
        }
        let source = self
            .source
            .as_ref()
            .ok_or_else(|| TextError::other("the model was not loaded from a checkpoint".into()))?;
        source
            .fingerprint(cache_dir)
            .map_err(|err| TextError::other(format!("weights changed after load: {err}")))
    }

    /// Fingerprint the pinned source on a CPU worker during a served model load.
    pub async fn fingerprint_source_weights_steps(
        &self,
        cache_dir: Option<&Path>,
        cooperative: bool,
    ) -> Result<[u8; 32], TextError> {
        if let Some(digest) = self.source_weight_fingerprint() {
            return Ok(digest);
        }
        let source = self.source.clone()
            .ok_or_else(|| TextError::other("the model was not loaded from a checkpoint".into()))?;
        let cache = cache_dir.map(Path::to_path_buf);
        load_io(cooperative, move |cancel| source.fingerprint_cancellable(cache.as_deref(), cancel))
            .await
            .map_err(|err| TextError::other(format!("weights changed after load: {err}")))
    }

    pub fn host_cache_memory(&self) -> Option<(u64, u64)> {
        let active = self.resident_tables_evicted.load(Ordering::Acquire);
        let caches = [
            self.ple_tables.as_deref().map(|t| (t.cache_limit() as u64, t.cache_allocated_bytes() as u64)),
            self.glm_embedding.as_deref().map(|t| (t.cache_limit() as u64, t.cache_allocated_bytes() as u64)),
            self.text_embedding.as_deref().map(|t| (t.cache_limit() as u64, t.cache_allocated_bytes() as u64)),
        ];
        if self.deepseek_engram.is_none() && caches.iter().all(Option::is_none) {
            return None;
        }
        let engram = self.deepseek_engram.as_ref().map(|engram| engram.rows.cache_memory());
        if active {
            Some(caches.into_iter().flatten().fold(engram.unwrap_or_default(), |(l, a), (dl, da)| {
                (l.saturating_add(dl), a.saturating_add(da))
            }))
        } else {
            Some(engram.unwrap_or_default())
        }
    }

    /// Shrink the DeepSeek host table cache to at most `target_bytes`, returning bytes freed.
    pub fn shrink_host_cache(&self, target_bytes: u64) -> u64 {
        self.deepseek_engram
            .as_ref()
            .map_or(0, |engram| engram.rows.evict_to(target_bytes))
    }

    /// Actual resident weight bytes loaded into device memory after subtracting tables
    /// that stream from disk at load time.
    pub fn resident_weight_bytes(&self) -> u64 {
        let streamed = if matches!(self.kind, ModelKind::Bailing)
            && self.resident_tables_evicted.load(Ordering::Acquire)
        {
            self.text_embedding.as_deref().map_or(0, StreamEmbed::table_bytes)
        } else {
            self.streamed_table_bytes
        };
        self.loaded_weight_bytes.saturating_sub(streamed)
    }

    /// Visit named arrays in the engine weight map without evaluating or reading their values.
    /// Specialized models without a weight map return false. Aliases may share storage.
    pub fn visit_weight_layout(
        &self,
        mut visit: impl FnMut(&str, &str, &[i32], u64, i32, i32),
    ) -> bool {
        unsafe extern "C" fn callback<F: FnMut(&str, &str, &[i32], u64, i32, i32)>(
            state: *mut c_void, name: *const c_char, encoding: *const c_char,
            dims: *const i32, rank: usize, bytes: u64, group: i32, bits: i32,
        ) {
            // The synchronous visitor borrows NUL-terminated strings and shape storage.
            unsafe {
                let f = &mut *state.cast::<F>();
                let name = std::ffi::CStr::from_ptr(name);
                let encoding = std::ffi::CStr::from_ptr(encoding);
                let shape = if rank == 0 { &[] } else { std::slice::from_raw_parts(dims, rank) };
                if let (Ok(name), Ok(encoding)) = (name.to_str(), encoding.to_str()) {
                    f(name, encoding, shape, bytes, group, bits);
                }
            }
        }
        fn call<F: FnMut(&str, &str, &[i32], u64, i32, i32)>(
            model: &TextModel, visit: &mut F,
        ) -> bool {
            unsafe {
                vf_text_visit_weight_layout(
                    model.native.as_ptr(), (visit as *mut F).cast(), callback::<F>,
                )
            }
        }
        call(self, &mut visit)
    }

    /// Checkpoint bytes omitted because the tables stream from the first forward call.
    pub fn streamed_table_bytes(&self) -> u64 {
        self.streamed_table_bytes
    }

    /// Take the bytes released by forwards and explicit eviction since the last read.
    pub(crate) fn take_evicted_table_bytes(&self) -> u64 {
        self.evicted_table_bytes.swap(0, Ordering::AcqRel)
    }

    /// Bytes currently held resident for tables that can switch to disk streaming.
    pub fn resident_table_bytes(&self) -> u64 {
        unsafe { vf_text_resident_table_bytes(self.native.as_ptr()) }
    }

    #[cfg(test)]
    fn load_shard(&self, file: &PinnedShard, shard: &Path, names: &[String]) -> Result<(), TextError> {
        TextShardLoad::open(file, shard)?.step(self, names)
    }

    /// Return whether this checkpoint uses the GLM execution path.
    pub fn is_glm(&self) -> bool {
        self.glm_prefill_width.is_some()
    }

    /// Model family for precision certification lookups.
    pub fn kind(&self) -> ModelKind {
        self.kind
    }

    /// Whether this model family maintains recurrent GDN/KDA state tracked by `state_probe_*`.
    pub fn has_recurrent_state(&self) -> bool {
        self.kind != ModelKind::DeepSeek41
    }

    /// Return whether this checkpoint uses the Flash batch and cohort paths.
    pub fn is_flash_next(&self) -> bool {
        matches!(self.kind, ModelKind::FlashNext | ModelKind::Qwen4Moe35B)
    }

    /// Exact-preserving kernel routes parsed from the environment at load.
    pub fn routing(&self) -> KernelRouting {
        self.routing
    }

    /// Describe which Flash MoE routes the loaded weights and device can use.
    pub fn flash_moe_routes(&self) -> Result<Option<String>, TextError> {
        if !self.is_flash_next() {
            return Ok(None);
        }
        let mut output = [0u8; 1024];
        native_call(|err, cap| unsafe {
            vf_text_flash_moe_routes(
                self.native.as_ptr(),
                output.as_mut_ptr().cast(),
                output.len(),
                err,
                cap,
            )
        })?;
        let summary = std::ffi::CStr::from_bytes_until_nul(&output)
            .map_err(|error| TextError::other(error.to_string()))?;
        Ok(Some(summary.to_string_lossy().into_owned()))
    }

    /// Enable the Flash JSONL compute profile after acquiring a scoped allocator.
    pub fn enable_flash_batch_defaults(&mut self) -> Result<(), TextError> {
        if !self.is_flash_next() {
            return Err(TextError::other(
                "Flash batch defaults require a Flash-Next checkpoint".into(),
            ));
        }
        unsafe { vf_text_flash_batch_defaults(self.native.as_ptr()) };
        Ok(())
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Advance independent, prefilled text sessions by one greedy token each.
    /// Each lane owns its cache and context budget. The caller retires lanes at EOS.
    pub fn decode_batch_greedy(
        &self,
        lanes: &mut [(&mut TextSession<'_>, u32)],
    ) -> Result<Vec<u32>, TextError> {
        self.decode_batch_readout(lanes, None, None, None).map(|(tokens, _)| tokens)
    }

    /// Decode a DeepSeek batch and capture lane zero's full logits in its score slot.
    pub fn decode_dsv41_batch_capture(
        &self, lanes: &mut [(&mut TextSession<'_>, u32)], slot: i32,
    ) -> Result<Vec<u32>, TextError> {
        if self.kind != ModelKind::DeepSeek41 || lanes.is_empty() {
            return Err(TextError::other("batch score capture needs DeepSeek decode lanes".into()));
        }
        lanes[0].0.capture_scores(slot)?;
        let result = self.decode_batch_greedy(lanes);
        let _ = lanes[0].0.capture_scores(-1);
        result
    }

    /// Verify lossless copy or DSpark drafts across ready DeepSeek or Inkling 2 sessions, or copy
    /// drafts across ERNIE 5.5 sessions.
    pub fn decode_copy_batch(
        &self,
        lanes: &mut [(&mut TextSession<'_>, u32, usize)],
    ) -> Result<Vec<DeepSeekCopyBatchStep>, TextError> {
        use crate::scheduler::MAX_DEEPSEEK_DECODE_LANES;
        let width = lanes.len();
        if !matches!(self.kind, ModelKind::DeepSeek41 | ModelKind::Inkling2 | ModelKind::Ernie55)
            || !(2..=crate::scheduler::decode_width(self.kind)).contains(&width)
        {
            return Err(TextError::other(
                "invalid copy batch model or width".into(),
            ));
        }
        let mut plans = [Plan::EXACT; MAX_DEEPSEEK_DECODE_LANES];
        for (plan, (session, _, _)) in plans.iter_mut().zip(lanes.iter()) {
            *plan = session.plan;
        }
        let plan = resolve_decode_batch_plan(&plans[..width], |i| lanes[i].0.guard_nax_width)?;
        let plan = if self.kind == ModelKind::Inkling2 { plan.for_decode() } else { plan };
        if self.kind == ModelKind::Inkling2 && !plan.without(Plan::C_VERIFY_NAX_SDPA).is_exact() {
            return Err(TextError::other(
                "Inkling 2 DSpark batch accepts only the exact plan or C_VERIFY_NAX_SDPA".into(),
            ));
        }
        let max_rows = match self.kind {
            ModelKind::Inkling2 => (16 / width).min(8),
            ModelKind::Ernie55 => 8 / width,
            // SAFETY: The model is live and this call only reads its routing policy.
            _ => unsafe { vf_dsv41_copy_batch_max_rows(self.native.as_ptr(), width, plan.bits()) as usize },
        };
        let mut inputs = [NativeDeepSeekCopyBatchLane::default(); MAX_DEEPSEEK_DECODE_LANES];
        let mut caps = [0usize; MAX_DEEPSEEK_DECODE_LANES];
        let mut max_projected = 0;
        let mut growth = 0;
        for ((input, lane_cap), (session, token, max_emit)) in
            inputs[..width].iter_mut().zip(&mut caps).zip(lanes.iter())
        {
            if !std::ptr::eq(session.model, self) || !session.ready || *max_emit == 0 {
                return Err(TextError::other(
                    "copy batch lanes must be ready sessions of one model with a positive budget"
                        .into(),
                ));
            }
            session.check_ids(&[*token], session.consumed)?;
            let cap = (*max_emit).min(max_rows).min(session.context_left());
            *lane_cap = cap;
            session
                .next_position
                .checked_add(cap as i32)
                .ok_or_else(|| TextError::context_limit("text position overflow".into()))?;
            // Lanes that borrow rows restrict speculative suffixes to the KV
            // capacity needed by the anchor.
            let growth_rows = if self.kind == ModelKind::DeepSeek41 && max_rows == DEEPSEEK_COPY_ROWS {
                cap.min(1)
            } else {
                cap
            };
            let projected = session.consumed + growth_rows;
            max_projected = max_projected.max(projected);
            growth += session.projected_kv_growth(session.consumed, projected);
            *input = NativeDeepSeekCopyBatchLane {
                session: session.native.as_ptr(),
                token: *token,
                max_emit: cap as i32,
            };
        }
        self.maybe_evict_resident_tables(false, max_projected, growth)?;

        let mut steps = [DeepSeekCopyBatchStep::default(); MAX_DEEPSEEK_DECODE_LANES];
        let steps = &mut steps[..width];
        // Every DeepSeek copy batch is transactional, including zero-draft steps.
        // Preserve the Rust frontier when its FFI call rolls back.
        if self.kind != ModelKind::DeepSeek41 {
            for (session, _, _) in lanes.iter_mut() {
                session.ready = false;
            }
        }
        let _engram = self.deepseek_engram.as_deref().map(DeepSeekEngram::begin_decode);
        native_call(|err, cap| unsafe {
            match self.kind {
                ModelKind::Inkling2 => inkling2_runtime::vf_inkling2_dspark_batch_step(
                    inputs.as_ptr(),
                    width,
                    plan.bits(),
                    steps.as_mut_ptr(),
                    err,
                    cap,
                ),
                ModelKind::Ernie55 => ernie55_runtime::vf_ernie55_dspark_batch_step(
                    inputs.as_ptr(),
                    width,
                    plan.bits(),
                    steps.as_mut_ptr(),
                    err,
                    cap,
                ),
                _ => vf_dsv41_copy_batch_step(
                    inputs.as_ptr(),
                    width,
                    plan.bits(),
                    steps.as_mut_ptr(),
                    err,
                    cap,
                ),
            }
        })?;
        let nonfinite = steps.iter().any(|step| step.nonfinite);
        for (((session, _, _), &cap), step) in
            lanes.iter_mut().zip(caps.iter()).zip(steps.iter())
        {
            debug_assert!(step.accepted <= step.drafted);
            debug_assert!(step.count <= step.accepted + 1);
            debug_assert!(step.count as usize <= cap);
            debug_assert_eq!(step.count == 0, nonfinite);
            if step.count as usize > cap {
                return Err(TextError::other(
                    "speculative batch emitted more tokens than budget".into(),
                ));
            }
            session.consumed += step.count as usize;
            session.next_position += step.count as i32;
            session.ready = true;
        }
        if nonfinite {
            return Err(if self.kind == ModelKind::DeepSeek41 {
                TextError::copy_nonfinite(steps.iter().map(DeepSeekCopyBatchStep::verify_rows).sum(),
                                          "non-finite DeepSeek copy batch logits")
            } else {
                TextError::other("non-finite DSpark batch logits".into())
            });
        }
        Ok(steps.to_vec())
    }

    /// Decode one tick and report a device-side health record per lane. A lane with
    /// non-finite logits reports `finite == 0` instead of failing the tick. All lanes must
    /// share one precision plan.
    pub fn decode_batch_observed(
        &self,
        lanes: &mut [(&mut TextSession<'_>, u32)],
        margins: Option<&mut [f32]>,
        health: &mut [VfHealth],
    ) -> Result<Vec<u32>, TextError> {
        if health.len() != lanes.len() {
            return Err(TextError::other("one health record per lane is required".into()));
        }
        self.decode_batch_readout(lanes, margins, Some(health), None).map(|(tokens, _)| tokens)
    }

    /// Return one top-two margin per lane for exactness diagnostics.
    pub fn decode_batch_greedy_with_margins(
        &self,
        lanes: &mut [(&mut TextSession<'_>, u32)],
    ) -> Result<(Vec<u32>, Vec<f32>), TextError> {
        let mut margins = vec![0.0; lanes.len()];
        let (tokens, _) = self.decode_batch_readout(lanes, Some(&mut margins), None, None)?;
        Ok((tokens, margins))
    }

    /// Decode one row per lane with independent sampling parameters and grammar masks.
    /// A lane with no finite allowed token fails without discarding the other lanes.
    pub fn decode_sampled_batch(
        &self,
        lanes: &mut [(&mut TextSession<'_>, u32)],
        sampling: &[(&SamplingSpec, Option<&[u32]>)],
    ) -> Result<Vec<Result<u32, TextError>>, TextError> {
        if lanes.len() != sampling.len() || lanes.is_empty() {
            return Err(TextError::other("batch sampling needs one readout per lane".into()));
        }
        if lanes.len() > crate::scheduler::decode_width(self.kind) {
            return Err(TextError::other("batch sampling exceeds the model's decode width".into()));
        }
        let exact_only = matches!(self.kind, ModelKind::Inkling2 | ModelKind::Ernie55 | ModelKind::Bailing | ModelKind::NemoChonk);
        if lanes.len() == 1 || (exact_only && !lanes[0].0.plan.for_decode().is_exact()) {
            return Ok(lanes.iter_mut().zip(sampling).map(|((session, token), &(spec, mask))| {
                session.decode_sampled(*token, spec, mask, None)
            }).collect());
        }
        let (tokens, ok) = self.decode_batch_readout(lanes, None, None, Some(sampling))?;
        Ok(tokens.into_iter().zip(ok).zip(sampling).map(|((token, ok), (_, mask))| {
            if ok != 0 {
                Ok(token)
            } else if mask.is_some() {
                Err(TextError::other("sampling found no finite allowed token".into()))
            } else {
                Err(TextError::other("non-finite text logits".into()))
            }
        }).collect())
    }

    fn decode_batch_readout(
        &self,
        lanes: &mut [(&mut TextSession<'_>, u32)],
        margins: Option<&mut [f32]>,
        health: Option<&mut [VfHealth]>,
        sampling: Option<&[(&SamplingSpec, Option<&[u32]>)]>,
    ) -> Result<(Vec<u32>, [u8; crate::scheduler::MAX_DEEPSEEK_DECODE_LANES]), TextError> {
        use crate::scheduler::MAX_DEEPSEEK_DECODE_LANES;
        let width = lanes.len();
        if !(self.is_flash_next() || matches!(self.kind, ModelKind::Qwen27 | ModelKind::DeepSeek41 | ModelKind::Bailing | ModelKind::Inkling2 | ModelKind::Ernie55 | ModelKind::NemoChonk) || self.is_glm())
            || !(1..=crate::scheduler::decode_width(self.kind)).contains(&width) {
            return Err(TextError::other(
                "invalid batch decode model or width".into(),
            ));
        }
        let glm_schedule = lanes[0].0.glm_decode_schedule;
        let mut raw_plans = [Plan::EXACT; MAX_DEEPSEEK_DECODE_LANES];
        let raw_plans = &mut raw_plans[..width];
        for (plan, (session, _)) in raw_plans.iter_mut().zip(lanes.iter()) {
            *plan = session.plain_decode_plan();
        }
        let guard_nax = |i: usize| lanes[i].0.guard_nax_width;
        let plan = if let Some(sampling) = sampling {
            resolve_sampled_decode_batch_plan(raw_plans, sampling, guard_nax)?
        } else {
            resolve_decode_batch_plan(raw_plans, guard_nax)?
        };
        let mut inputs = [NativeDecodeLane::default(); MAX_DEEPSEEK_DECODE_LANES];
        let inputs = &mut inputs[..width];
        let mut max_projected = 0usize;
        let mut growth = 0;
        for (input, (session, token)) in inputs.iter_mut().zip(lanes.iter()) {
            if !std::ptr::eq(session.model, self) || !session.ready {
                return Err(TextError::other("decode lanes must be ready sessions of one model".into()));
            }
            if session.glm_decode_schedule != glm_schedule {
                return Err(TextError::other("GLM decode lanes must use one schedule".into()));
            }
            session.check_ids(&[*token], session.consumed)?;
            session.next_position.checked_add(1)
                .ok_or_else(|| TextError::context_limit("text position overflow".into()))?;
            max_projected = max_projected.max(session.consumed + 1);
            growth += session.projected_kv_growth(session.consumed, session.consumed + 1);
            *input = NativeDecodeLane {
                session: session.native.as_ptr(),
                token: *token,
                position: session.next_position,
            };
        }
        let mut ok = [1; MAX_DEEPSEEK_DECODE_LANES];
        if let [(session, token)] = lanes {
            let health = health.map(|records| &mut records[0]);
            return if let Some(margins) = margins {
                let mut result = session.output();
                session.decode_with_readout(*token, Readout::Logits(&mut result), health, false)?;
                margins[0] = top_two_margin(&result.logits);
                Ok((vec![result.token_id], ok))
            } else {
                session.decode_greedy_observed(*token, health).map(|id| (vec![id], ok))
            };
        }
        let mut params = Vec::new();
        let mut masks = Vec::new();
        let mut mask_words = Vec::new();
        let mut seen = Vec::new();
        let mut seen_words = Vec::new();
        if let Some(sampling) = sampling {
            // Validate all sampling inputs (including mask lengths) before mutating any session state.
            let expected_words = self.vocab_size.div_ceil(32);
            for ((session, _), &(spec, mask)) in lanes.iter().zip(sampling) {
                let expected_seen = (spec.presence_penalty != 0.0).then_some(expected_words);
                session.validate_sampling_inputs(spec, session.consumed as u64 + 1, mask, expected_seen)?;
            }
        }
        self.maybe_evict_resident_tables(false, max_projected, growth)?;
        let mut prev_seen = [None::<SeenUndo>; MAX_DEEPSEEK_DECODE_LANES];
        if let Some(sampling) = sampling {
            for (slot, ((session, token), &(spec, _))) in
                prev_seen[..width].iter_mut().zip(lanes.iter_mut().zip(sampling))
            {
                if spec.presence_penalty != 0.0 {
                    *slot = session.record_seen_output_token_undo(*token);
                }
            }
            for ((session, _), &(spec, mask)) in lanes.iter().zip(sampling) {
                let lane_seen = session.seen_output_slice(spec);
                let lane_params = match session.sampling_params(spec, session.consumed as u64 + 1, mask, lane_seen) {
                    Ok(p) => p,
                    Err(err) => {
                        for ((s, _), undo) in lanes.iter_mut().zip(prev_seen[..width].iter().copied()) {
                            if let Some(undo) = undo {
                                s.undo_seen_output_token(undo);
                            }
                        }
                        return Err(err);
                    }
                };
                params.push(lane_params);
                masks.push(mask.map_or(std::ptr::null(), <[u32]>::as_ptr));
                mask_words.push(mask.map_or(0, <[u32]>::len));
                seen.push(lane_seen.map_or(std::ptr::null(), <[u32]>::as_ptr));
                seen_words.push(lane_seen.map_or(0, <[u32]>::len));
            }
        }
        let mut output = vec![0; lanes.len()];
        for (session, _) in lanes.iter_mut() {
            session.ready = false;
        }
        let margins = margins.map_or(std::ptr::null_mut(), <[f32]>::as_mut_ptr);
        let health = health.map_or(std::ptr::null_mut(), <[VfHealth]>::as_mut_ptr);
        let _engram = self.deepseek_engram.as_deref().map(DeepSeekEngram::begin_decode);
        let call_result = native_call(|err, cap| unsafe {
            if sampling.is_some() {
                vf_text_decode_sampled_batch(
                    inputs.as_ptr(), inputs.len(), params.as_ptr(), masks.as_ptr(), mask_words.as_ptr(),
                    seen.as_ptr(), seen_words.as_ptr(),
                    output.as_mut_ptr(), ok.as_mut_ptr(), glm_schedule.unwrap_or_default(),
                    crate::glm53::decode_async_interval(), plan.bits(), err, cap,
                )
            } else if let Some(schedule) = glm_schedule {
                vf_glm_decode_batch_p(
                    inputs.as_ptr(), inputs.len(), output.as_mut_ptr(), margins,
                    schedule, crate::glm53::decode_async_interval(), plan.bits(), health, err, cap,
                )
            } else {
                let decode = if matches!(self.kind, ModelKind::Qwen27 | ModelKind::DeepSeek41 | ModelKind::Bailing | ModelKind::Inkling2 | ModelKind::Ernie55 | ModelKind::NemoChonk) { vf_text_decode_batch_p } else { vf_flash_decode_batch_p };
                decode(inputs.as_ptr(), inputs.len(), output.as_mut_ptr(), margins, plan.bits(),
                       health, err, cap)
            }
        });
        if let Err(err) = call_result {
            for ((session, _), undo) in lanes.iter_mut().zip(prev_seen[..width].iter().copied()) {
                if let Some(undo) = undo {
                    session.undo_seen_output_token(undo);
                }
            }
            return Err(err);
        }
        for (idx, ((session, _), ok_flag)) in lanes.iter_mut().zip(ok.iter().copied()).enumerate() {
            if ok_flag != 0 {
                session.consumed += 1;
                session.next_position += 1;
                session.ready = true;
            } else if let Some(undo) = prev_seen[idx].take() {
                session.undo_seen_output_token(undo);
            }
        }
        Ok((output, ok))
    }

    /// Verify one drafted pair `(token, draft, max_rows)` per lane in one trunk pass of two rows
    /// per lane (Flash-Next, Qwen4 MoE, Qwen3.8-27B, GLM NextN and Ling-3.2 NextN). Each lane commits exactly
    /// what `TextSession::mtp_verify` commits for it alone. `max_rows` counts the tokens the
    /// lane can still take and must be at least two (use `decode_batch` when fewer than two
    /// tokens remain). A single Flash or Ling-3.2 lane uses it for copy rows.
    pub fn mtp_verify_batch(
        &self,
        lanes: &mut [(&mut TextSession<'_>, u32, u32, usize)],
    ) -> Result<Vec<MtpStep>, TextError> {
        self.mtp_verify_batch_observed(lanes, None)
    }

    /// Draft one NextN speculative token per ready Bailing session in a single batched pass.
    pub fn mtp_draft_batch(
        &self,
        lanes: &mut [(&mut TextSession<'_>, u32)],
    ) -> Result<Vec<u32>, TextError> {
        if self.kind != ModelKind::Bailing || !(1..=4).contains(&lanes.len()) {
            return Err(TextError::other("batched NextN drafting requires 1 to 4 Bailing sessions".into()));
        }
        let mut sessions = Vec::with_capacity(lanes.len());
        let mut tokens = Vec::with_capacity(lanes.len());
        for (session, token) in lanes.iter() {
            if !std::ptr::eq(session.model, self) || !session.ready {
                return Err(TextError::other("MTP draft lanes must be ready sessions of one model".into()));
            }
            if !session.plan.for_decode().allows_mtp(self.kind) {
                return Err(TextError::other("unsupported precision plan for Bailing NextN draft".into()));
            }
            session.check_ids(&[*token], session.consumed)?;
            sessions.push(session.native.as_ptr());
            tokens.push(*token);
        }
        let mut drafts = vec![0u32; lanes.len()];
        native_call(|err, cap| unsafe {
            bailing_runtime::vf_bailing_mtp_draft_batch(
                sessions.as_ptr(),
                tokens.as_ptr(),
                lanes.len(),
                drafts.as_mut_ptr(),
                err,
                cap,
            )
        })?;
        Ok(drafts)
    }

    /// Verify a batch and optionally return the top-token probability of each committed row.
    /// The buffer has one entry per lane and must be used with a non-exact MTP plan.
    pub fn mtp_verify_batch_observed(
        &self,
        lanes: &mut [(&mut TextSession<'_>, u32, u32, usize)],
        probabilities: Option<&mut [[f32; MTP_VERIFY_ROWS]]>,
    ) -> Result<Vec<MtpStep>, TextError> {
        if probabilities.is_some()
            && (!self.supports_observed_mtp() || lanes.iter().any(|(s, _, _, _)| s.glm_decode_schedule.is_some()))
        {
            return Err(TextError::other("observed MTP probabilities are unsupported for this model".into()));
        }
        let probabilities = match probabilities {
            Some(output) if output.len() == lanes.len() => output.as_mut_ptr().cast::<f32>(),
            Some(_) => return Err(TextError::other("MTP probabilities need one buffer per lane".into())),
            None => std::ptr::null_mut(),
        };
        if !self.mtp {
            return Err(TextError::other("batched MTP verification needs a model loaded with its MTP head".into()));
        }
        let raw_plans: Vec<Plan> = lanes.iter().map(|(session, _, _, _)| session.plan).collect();
        let effective = crate::precision::effective_decode_plans_with_nax_guard(
            &raw_plans, |i| lanes[i].0.guard_nax_width,
        );
        let mut facts = Vec::with_capacity(lanes.len());
        for (i, (session, token, draft, _)) in lanes.iter().enumerate() {
            if !std::ptr::eq(session.model, self) {
                return Err(TextError::other("MTP lanes must be sessions of one model".into()));
            }
            facts.push(MtpLaneFacts {
                ready: session.ready,
                plan: effective[i],
                consumed: session.consumed,
                context_len: session.context_len,
                next_position: session.next_position,
                glm_schedule: session.glm_decode_schedule,
            });
            session.check_ids(&[*token, *draft], session.consumed)?;
        }
        let (route, plan, positions) = mtp_batch_route(self.kind, &facts)?;
        let rows: Vec<usize> = lanes
            .iter()
            .map(|(session, _, _, max_rows)| session.verify_rows(*max_rows))
            .collect::<Result<_, _>>()?;
        let (max_projected, growth) = lanes.iter().zip(&rows).fold((0, 0), |(max, bytes), ((s, _, _, _), rows)| {
            let end = s.consumed + rows;
            (max.max(end), bytes + s.projected_kv_growth(s.consumed, end))
        });
        self.maybe_evict_resident_tables(false, max_projected, growth)?;
        let inputs: Vec<_> = lanes.iter().zip(positions).zip(&rows).map(|(((session, token, draft, _), position), rows)| {
            NativeMtpLane {
                session: session.native.as_ptr(),
                tok0: *token,
                draft1: *draft,
                position,
                max_rows: *rows as u32,
            }
        }).collect();
        let mut steps = vec![NativeMtpStep { tokens: [0; MTP_VERIFY_ROWS], count: 0, draft: 0 }; lanes.len()];
        for (session, _, _, _) in lanes.iter_mut() {
            session.ready = false;
        }
        native_call(|err, cap| unsafe {
            let (lanes, count, out) = (inputs.as_ptr(), inputs.len(), steps.as_mut_ptr());
            match route {
                MtpBatchRoute::Flash => vf_flash_verify_mtp2_batch(lanes, count, out, plan.bits(), probabilities, err, cap),
                MtpBatchRoute::Qwen27 => vf_qwen27_verify_mtp2_batch(lanes, count, out, plan.bits(), probabilities, err, cap),
                MtpBatchRoute::Glm { flags } => vf_glm_verify_mtp2_batch_p(
                    lanes, count, out, flags, crate::glm53::decode_async_interval(), err, cap,
                ),
                MtpBatchRoute::Bailing => bailing_runtime::vf_bailing_mtp_verify_batch(
                    lanes, count, out, plan.bits(), err, cap,
                ),
            }
        })?;
        Ok(lanes.iter_mut().zip(steps).map(|((session, _, _, _), step)| {
            let count = step.count as usize;
            session.consumed += count;
            session.next_position += count as i32;
            session.ready = true;
            MtpStep { tokens: step.tokens, count, draft: step.draft }
        }).collect())
    }

    fn dflash2_verify_batch(
        &self,
        route: DFlash2BatchRoute,
        lanes: &mut [(&mut TextSession<'_>, u32, usize, &SamplingSpec)],
    ) -> Result<Vec<DFlash2Step>, TextError> {
        let (kind_ok, label, required) = match route {
            DFlash2BatchRoute::Qwen27 => (self.kind == ModelKind::Qwen27, "Qwen27", "Qwen3.8-27B"),
            DFlash2BatchRoute::Flash => (
                matches!(self.kind, ModelKind::FlashNext | ModelKind::Qwen4Moe35B),
                "Flash",
                "Flash-Next or Qwen4",
            ),
            DFlash2BatchRoute::Inkling2 => (self.kind == ModelKind::Inkling2, "Inkling2", "Inkling-2"),
        };
        if !self.dflash2_loaded() || !kind_ok {
            return Err(TextError::other(format!(
                "batched {label} DFlash2 verification requires {required} with loaded draft"
            )));
        }
        if lanes.is_empty() || lanes.len() > 4 {
            return Err(TextError::other(format!(
                "{label} DFlash2 batch verification requires 1 to 4 lanes, got {}",
                lanes.len()
            )));
        }
        let mut budgets = Vec::with_capacity(lanes.len());
        let mut positions = Vec::with_capacity(lanes.len());
        for (session, tok0, max_rows, spec) in lanes.iter() {
            validate_dflash2_sampling(spec, false)?;
            if route == DFlash2BatchRoute::Inkling2 && spec.temperature > 0.0 {
                return Err(TextError::other(
                    "Inkling-2 DFlash2 supports greedy exact decoding only".into(),
                ));
            }
            if !std::ptr::eq(session.model, self) {
                return Err(TextError::other(
                    "DFlash2 lanes must be sessions of one model".into(),
                ));
            }
            match route {
                DFlash2BatchRoute::Inkling2 => {
                    if !session.ready || !session.dflash2_active() {
                        return Err(TextError::other(
                            "Inkling2 DFlash2 batch lane requires a ready active session".into(),
                        ));
                    }
                }
                DFlash2BatchRoute::Qwen27 | DFlash2BatchRoute::Flash => {
                    if !session.ready || !session.dflash2_has_draft() {
                        return Err(TextError::other(format!(
                            "{label} DFlash2 batch lane requires a ready armed draft"
                        )));
                    }
                }
            }
            validate_dflash2_lane_plan(
                self.kind,
                session.plan,
                lanes.len(),
                spec.temperature > 0.0,
                false,
                &format!("{label} DFlash2 verification"),
            )?;
            if *max_rows < 2 {
                return Err(TextError::other(format!(
                    "DFlash2 batch verification requires max_rows >= 2, got {max_rows}"
                )));
            }
            let budget = (*max_rows).min(session.context_left()).min(MTP_VERIFY_ROWS);
            if budget < 2 {
                return Err(TextError::context_limit(format!(
                    "text input exceeds session context length {}",
                    session.context_len
                )));
            }
            session.check_ids(&[*tok0], session.consumed)?;
            budgets.push(budget);
            positions.push(session.next_position);
        }
        let (max_projected, growth) =
            lanes
                .iter()
                .zip(&budgets)
                .fold((0, 0), |(max, bytes), ((s, _, _, _), budget)| {
                    let end = s.consumed + *budget;
                    (max.max(end), bytes + s.projected_kv_growth(s.consumed, end))
                });
        self.maybe_evict_resident_tables(false, max_projected, growth)?;
        let inputs: Vec<_> = lanes
            .iter()
            .zip(positions)
            .zip(&budgets)
            .map(
                |(((session, tok0, _, spec), position), budget)| NativeDFlash2BatchLane {
                    session: session.native.as_ptr(),
                    tok0: *tok0,
                    position,
                    remaining_budget: *budget as u32,
                    sample: SampleParams::new(spec, session.consumed as u64 + 1),
                },
            )
            .collect();
        let mut steps = vec![
            NativeDFlash2BatchStep {
                tokens: [0; MTP_VERIFY_ROWS],
                count: 0,
                next_armed: false,
                stopped: false,
                nonfinite: false,
            };
            lanes.len()
        ];
        // A shared trunk must preserve the exact trajectory of any exact lane.
        let plan = dflash2_batch_plan(
            lanes
                .iter()
                .map(|(session, _, _, _)| session.plan.for_decode()),
        );
        for (session, _, _, _) in lanes.iter_mut() {
            session.ready = false;
        }
        let result = native_call(|err, cap| unsafe {
            let (lanes_ptr, count, out) = (inputs.as_ptr(), inputs.len(), steps.as_mut_ptr());
            match route {
                DFlash2BatchRoute::Qwen27 => vf_text_dflash2_verify_qwen27_batch(
                    lanes_ptr,
                    count,
                    plan.bits(),
                    out,
                    err,
                    cap,
                ),
                DFlash2BatchRoute::Flash => vf_text_dflash2_verify_flash_batch(
                    lanes_ptr,
                    count,
                    plan.bits(),
                    out,
                    err,
                    cap,
                ),
                DFlash2BatchRoute::Inkling2 => vf_text_dflash2_verify_inkling2_batch(
                    lanes_ptr,
                    count,
                    plan.bits(),
                    out,
                    err,
                    cap,
                ),
            }
        });
        if let Err(err) = result {
            if matches!(route, DFlash2BatchRoute::Qwen27 | DFlash2BatchRoute::Flash)
                && plan.intersects(Plan::DFLASH2_NAX_VERIFY)
                && err.is_nonfinite_mtp_logits()
            {
                for (session, _, _, _) in lanes.iter_mut() {
                    session.ready = true;
                }
            }
            return Err(err);
        }
        Ok(lanes
            .iter_mut()
            .zip(steps)
            .map(|((session, _, _, _), step)| {
                let count = step.count as usize;
                if !step.nonfinite {
                    session.consumed += count;
                    session.next_position += count as i32;
                }
                session.ready = true;
                let mut tokens = [0u32; DFLASH2_SINGLE_VERIFY_ROWS];
                tokens[..MTP_VERIFY_ROWS].copy_from_slice(&step.tokens);
                DFlash2Step {
                    tokens,
                    count,
                    next_armed: step.next_armed,
                    stopped: step.stopped,
                    nonfinite: step.nonfinite,
                }
            })
            .collect())
    }

    /// Verify one to four armed Qwen3.8-27B DFlash2 lanes in one trunk pass.
    pub fn dflash2_verify_qwen27_batch(
        &self,
        lanes: &mut [(&mut TextSession<'_>, u32, usize, &SamplingSpec)],
    ) -> Result<Vec<DFlash2Step>, TextError> {
        self.dflash2_verify_batch(DFlash2BatchRoute::Qwen27, lanes)
    }

    /// Verify one to four armed Flash-Next or Qwen4-35B DFlash2 lanes with batched draft commit and proposal.
    pub fn dflash2_verify_flash_batch(
        &self,
        lanes: &mut [(&mut TextSession<'_>, u32, usize, &SamplingSpec)],
    ) -> Result<Vec<DFlash2Step>, TextError> {
        self.dflash2_verify_batch(DFlash2BatchRoute::Flash, lanes)
    }

    /// Verify one to four Inkling-2 DFlash2 lanes with batched trunk verification,
    /// context commit, and draft proposal.
    pub fn dflash2_verify_inkling2_batch(
        &self,
        lanes: &mut [(&mut TextSession<'_>, u32, usize, &SamplingSpec)],
    ) -> Result<Vec<DFlash2Step>, TextError> {
        self.dflash2_verify_batch(DFlash2BatchRoute::Inkling2, lanes)
    }

    pub fn max_context(&self) -> usize {
        self.max_context
    }

    pub fn uses_mrope(&self) -> bool {
        !matches!(self.kind, ModelKind::Inkling2 | ModelKind::DeepSeek41)
    }

    /// The digest of [`Self::fingerprint_source_weights`] once it ran.
    pub fn source_weight_fingerprint(&self) -> Option<[u8; 32]> {
        self.source_weight_fingerprint
            .or_else(|| self.source.as_deref().and_then(PinnedSource::fingerprinted))
    }

    /// Digest of the loaded weights' effective quantization layout and conversion target.
    pub fn effective_weight_fingerprint(&self) -> [u8; 32] {
        self.effective_weight_fingerprint
    }

    pub fn has_bos_sink_guard(&self) -> bool {
        self.has_bos_sink_guard
    }

    /// Build the disk KV snapshot [`Domain`](crate::session_cache::Domain) for `session` from
    /// the source checkpoint digest and this model's effective post-load weight identity.
    pub fn session_cache_domain(
        &self,
        source_weights: [u8; 32],
        session: &TextSession<'_>,
    ) -> crate::session_cache::Domain {
        self.layout().session_cache_domain_for_mode(
            source_weights,
            session.plan,
            session.precision_mode,
            session.mtp,
            false,
        )
    }

    /// The snapshot grid of every session of this model. It is fixed at load and never depends
    /// on how many sessions run, so snapshot keys stay stable under load. DeepSeek steps with
    /// fewer lanes than the configured streams can run wider chunks that still stop on this grid.
    fn prefill_schedule(&self) -> PrefillChunks {
        if self.is_flash_next() {
            match env::var_os("VESPERFORGE_FLASH_PREFILL_CHUNK") {
                Some(setting) => flash_prefill_chunk_for_cores(
                    self.kind,
                    Some(setting.as_os_str()),
                    host_memory_bytes(),
                    1,
                    device_gpu_cores(),
                ),
                None => prefill_schedule_for_cores(self.kind, device_gpu_cores()),
            }
        } else if self.kind == ModelKind::Qwen27 {
            qwen27_prefill_chunk(env::var_os("VESPERFORGE_QWEN27_PREFILL_CHUNK").as_deref())
        } else if let Some(engram) = &self.deepseek_engram {
            PrefillChunks::Full(engram.prefill_rows)
        } else if let Some(width) = self.glm_prefill_width {
            PrefillChunks::Full(width)
        } else if self.kind == ModelKind::Inkling2 {
            PrefillChunks::Full(inkling2_prefill_chunk())
        } else if self.kind == ModelKind::Ernie55 {
            PrefillChunks::Full(1024)
        } else if self.kind == ModelKind::NemoChonk {
            PrefillChunks::Full(nemochonk_prefill_chunk(host_memory_bytes()))
        } else if self.kind == ModelKind::Bailing {
            PrefillChunks::Full(bailing_prefill_chunk(host_memory_bytes()))
        } else {
            PrefillChunks::Full(PREFILL_CHUNK)
        }
    }

    /// What preparing a request needs to know about this model away from its device thread.
    pub fn layout(&self) -> TextLayout {
        TextLayout {
            kind: self.kind,
            mtp: self.mtp,
            schedule: self.prefill_schedule(),
            source_weights: self.source_weight_fingerprint(),
            effective_weights: self.effective_weight_fingerprint,
            bos_sink_guard: self.has_bos_sink_guard,
        }
    }

    pub fn session(&self, context_len: usize) -> Result<TextSession<'_>, TextError> {
        if !(1..=self.max_context).contains(&context_len) {
            return Err(TextError::context_limit(format!(
                "context length must be within 1..={}",
                self.max_context
            )));
        }
        self.maybe_evict_resident_tables(true, 0, 0)?;
        let mut native = std::ptr::null_mut();
        native_call(|err, cap| unsafe {
            vf_text_session_new_bounded(self.native.as_ptr(), context_len, &mut native, err, cap)
        })?;
        Ok(TextSession {
            model: self,
            native: NonNull::new(native).expect("successful native session creation"),
            context_len,
            prior_kv_limit: Some(context_len),
            consumed: 0,
            next_position: 0,
            ready: false,
            pending_prefill: None,
            plan: self.default_session_plan(),
            guard_nax_width: false,
            precision_mode: PrecisionMode::Auto,
            savepoints: Vec::new(),
            seen_output_words: Vec::new(),
            mtp: false,
            glm_decode_schedule: self.glm_prefill_width.map(|_| crate::glm53::decode_schedule()),
            device_argmax: device_argmax(env::var_os("VESPERFORGE_DECODE_DEVICE_ARGMAX").as_deref()),
            qsa_paging: None,
        })
    }

    /// Create a session bounded by the model's context window whose KV caches grow on demand
    /// instead of preallocating the full context upfront when `--max-tokens` is omitted.
    pub fn session_unbounded(&self) -> Result<TextSession<'_>, TextError> {
        self.maybe_evict_resident_tables(true, 0, 0)?;
        let mut native = std::ptr::null_mut();
        native_call(|err, cap| unsafe {
            vf_text_session_new(self.native.as_ptr(), &mut native, err, cap)
        })?;
        Ok(TextSession {
            model: self,
            native: NonNull::new(native).expect("successful native session creation"),
            context_len: self.max_context,
            prior_kv_limit: None,
            consumed: 0,
            next_position: 0,
            ready: false,
            pending_prefill: None,
            plan: self.default_session_plan(),
            guard_nax_width: false,
            precision_mode: PrecisionMode::Auto,
            savepoints: Vec::new(),
            seen_output_words: Vec::new(),
            mtp: false,
            glm_decode_schedule: self.glm_prefill_width.map(|_| crate::glm53::decode_schedule()),
            device_argmax: device_argmax(env::var_os("VESPERFORGE_DECODE_DEVICE_ARGMAX").as_deref()),
            qsa_paging: None,
        })
    }

    /// Number of trunk QSA layers that participate in paged KV snapshots.
    pub fn qsa_layer_count(&self) -> usize {
        match self.kind {
            ModelKind::Qwen4Moe35B => 10,
            ModelKind::FlashNext => 12,
            _ => 0,
        }
    }

    fn default_session_plan(&self) -> Plan {
        if self.kind == ModelKind::Bailing {
            Plan::C_BAILING_PREFILL
        } else {
            Plan::EXACT
        }
    }
}

// The native reader owns a duplicate of the pinned descriptor and parses its header once.
struct TextShardLoad(NonNull<c_void>);

impl TextShardLoad {
    fn open(file: &PinnedShard, shard: &Path) -> Result<Self, TextError> {
        let path = cstring(shard.as_os_str().as_bytes())?;
        let mut output = std::ptr::null_mut();
        native_call(|err, cap| unsafe {
            vf_text_shard_load_open(file.file.as_raw_fd(), path.as_ptr(), &mut output, err, cap)
        })?;
        Ok(Self(NonNull::new(output).expect("native shard reader")))
    }

    fn step(&mut self, model: &TextModel, names: &[String]) -> Result<(), TextError> {
        let keys: Vec<_> = loaded_names(names.iter()).iter().map(|name| model.model_key(name)).collect();
        let keys = keys.iter().map(|key| cstring(key.as_bytes())).collect::<Result<Vec<_>, _>>()?;
        let names = names.iter().map(|name| cstring(name.as_bytes())).collect::<Result<Vec<_>, _>>()?;
        let key_ptrs: Vec<_> = keys.iter().map(|key| key.as_ptr()).collect();
        let name_ptrs: Vec<_> = names.iter().map(|name| name.as_ptr()).collect();
        let mut bytes = 0;
        native_call(|err, cap| unsafe {
            vf_text_shard_load_step(
                model.native.as_ptr(), self.0.as_ptr(), name_ptrs.as_ptr(), key_ptrs.as_ptr(),
                names.len(), &mut bytes, err, cap,
            )
        })?;
        record_loaded_bytes(bytes);
        Ok(())
    }
}

impl Drop for TextShardLoad {
    fn drop(&mut self) {
        unsafe { vf_text_shard_load_free(self.0.as_ptr()) }
    }
}

impl Drop for TextModel {
    fn drop(&mut self) {
        // Free native state before Rust drops boxed streaming tables referenced by C++.
        unsafe { vf_text_model_free(self.native.as_ptr()) }
    }
}

/// The parts of a loaded model that decide snapshot keys and lane plans. It is plain data, so
/// request preparation can read snapshots on a worker thread instead of the device thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextLayout {
    kind: ModelKind,
    mtp: bool,
    schedule: PrefillChunks,
    source_weights: Option<[u8; 32]>,
    effective_weights: [u8; 32],
    bos_sink_guard: bool,
}

impl TextLayout {
    pub fn kind(&self) -> ModelKind {
        self.kind
    }

    /// Whether the model loaded its MTP head.
    pub fn mtp_loaded(&self) -> bool {
        self.mtp
    }

    /// Number of trunk QSA layers that participate in paged KV snapshots.
    pub fn qsa_layer_count(&self) -> usize {
        match self.kind {
            ModelKind::Qwen4Moe35B => 10,
            ModelKind::FlashNext => 12,
            _ => 0,
        }
    }

    /// Maximum rows processed in one prefill chunk for this layout.
    pub fn max_chunk_rows(&self) -> usize {
        self.schedule.max_chunk_rows()
    }

    /// Whether the loaded model activates the DeepSeek-V4.1 BOS sink routing guard in non-exact modes.
    pub fn has_bos_sink_guard(&self) -> bool {
        self.bos_sink_guard
    }

    /// Digest of the source checkpoint pinned during model load, when bound by handle.
    pub fn source_weight_fingerprint(&self) -> Option<[u8; 32]> {
        self.source_weights
    }

    /// Digest of the loaded weights' effective quantization layout and conversion target.
    pub fn effective_weight_fingerprint(&self) -> [u8; 32] {
        self.effective_weights
    }

    /// Build the disk KV snapshot [`Domain`](crate::session_cache::Domain) for a session with
    /// `plan`, `mtp` and `ragged` cohort history.
    pub fn session_cache_domain(
        &self,
        source_weights: [u8; 32],
        plan: Plan,
        mtp: bool,
        ragged: bool,
    ) -> crate::session_cache::Domain {
        let mode = if plan.is_exact() { PrecisionMode::Exact } else { PrecisionMode::Auto };
        self.session_cache_domain_for_mode(source_weights, plan, mode, mtp, ragged)
    }

    /// Build the disk KV snapshot [`Domain`](crate::session_cache::Domain) for a session with
    /// explicit `mode`, isolating exact sessions from auto/fast sessions when the BOS sink guard
    /// is active on this model.
    pub fn session_cache_domain_for_mode(
        &self,
        source_weights: [u8; 32],
        plan: Plan,
        mode: PrecisionMode,
        mtp: bool,
        ragged: bool,
    ) -> crate::session_cache::Domain {
        crate::session_cache::Domain::with_effective_weights(
            self.source_weights.unwrap_or(source_weights),
            self.effective_weights,
            self.snapshot_identity_for_mode(plan, mode, mtp, ragged),
        )
    }

    /// Snapshot identity of a session with `plan` that runs an MTP timeline when `mtp`.
    /// `ragged` marks state that a multi-session cohort shaped: some chunk of it did not run
    /// alone on the model's grid. A canonical identity has the bytes of
    /// [`TextSession::snapshot_identity`], and a ragged one adds a byte, so exact sessions
    /// never read ragged state. DeepSeek identities also carry the prefill version.
    pub fn snapshot_identity(&self, plan: Plan, mtp: bool, ragged: bool) -> Vec<u8> {
        let mode = if plan.is_exact() { PrecisionMode::Exact } else { PrecisionMode::Auto };
        self.snapshot_identity_for_mode(plan, mode, mtp, ragged)
    }

    pub fn snapshot_identity_for_mode(
        &self,
        plan: Plan,
        mode: PrecisionMode,
        mtp: bool,
        ragged: bool,
    ) -> Vec<u8> {
        let qsa_override = env::var_os("VESPERFORGE_QSA_NATIVE");
        self.snapshot_identity_with_overrides(
            plan,
            mode,
            mtp,
            ragged,
            qsa_override.as_deref(),
        )
    }

    #[cfg(test)]
    fn snapshot_identity_with_qsa_override(
        &self,
        plan: Plan,
        mtp: bool,
        ragged: bool,
        qsa_override: Option<&std::ffi::OsStr>,
    ) -> Vec<u8> {
        let mode = if plan.is_exact() { PrecisionMode::Exact } else { PrecisionMode::Auto };
        self.snapshot_identity_with_overrides(plan, mode, mtp, ragged, qsa_override)
    }

    fn snapshot_identity_with_overrides(
        &self,
        plan: Plan,
        mode: PrecisionMode,
        mtp: bool,
        ragged: bool,
        qsa_override: Option<&std::ffi::OsStr>,
    ) -> Vec<u8> {
        let (kind, width) = match self.schedule {
            PrefillChunks::Bounded(width) => (0_u8, width),
            PrefillChunks::Full(width) => (1_u8, width),
        };
        let mut bytes = Vec::with_capacity(64);
        bytes.extend_from_slice(&plan.for_prefill().bits().to_le_bytes());
        bytes.push(kind);
        bytes.extend_from_slice(&(width as u64).to_le_bytes());
        bytes.push(u8::from(mtp));
        bytes.extend_from_slice(&self.effective_weights);
        if self.kind == ModelKind::DeepSeek41 {
            bytes.push(DEEPSEEK_PREFILL_VERSION);
        } else if self.kind == ModelKind::Inkling2 {
            bytes.push(INKLING2_SNAPSHOT_VERSION);
        } else if self.kind == ModelKind::Bailing {
            bytes.push(BAILING_SNAPSHOT_VERSION);
        } else if self.kind == ModelKind::Ernie55 {
            bytes.push(ERNIE55_SNAPSHOT_VERSION);
        } else if self.kind == ModelKind::NemoChonk {
            bytes.push(NEMOCHONK_SNAPSHOT_VERSION);
        }
        if ragged {
            bytes.push(1);
        }
        if self.bos_sink_guard && mode != PrecisionMode::Exact {
            bytes.extend_from_slice(b"bos_sink_guard=1");
        }
        if mode == PrecisionMode::VeryFast {
            bytes.extend_from_slice(b"precision=veryfast");
        }
        if let Some(raw) = qsa_override {
            bytes.extend_from_slice(b"qsa_native=");
            bytes.extend_from_slice(raw.as_encoded_bytes());
        }
        bytes
    }

    /// Chunk boundaries of a `len`-token text prefill where a snapshot can start: the
    /// 256-aligned starts of every chunk after the first, in ascending order.
    pub fn prefill_boundaries(&self, len: usize) -> Vec<usize> {
        let mut boundaries = Vec::new();
        let mut start = 0;
        while start < len {
            if start > 0 && start.is_multiple_of(SNAPSHOT_BLOCK) {
                boundaries.push(start);
            }
            start = self.schedule.end(start, len);
        }
        boundaries
    }

    /// The start of the last chunk of a `len`-token prefill when a snapshot can end there.
    pub fn snapshot_point(&self, len: usize) -> Option<usize> {
        self.prefill_boundaries(len).last().copied().filter(|&at| self.schedule.end(at, len) == len)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SeenUndo {
    was_empty: bool,
    word_idx: usize,
    prev_word: u32,
}

fn record_seen_bit_undo(words_buf: &mut Vec<u32>, vocab_size: usize, token_id: u32) -> Option<SeenUndo> {
    let id = token_id as usize;
    if id >= vocab_size {
        return None;
    }
    let was_empty = words_buf.is_empty();
    let words = vocab_size.div_ceil(32);
    if words_buf.len() != words {
        words_buf.resize(words, 0);
    }
    let word_idx = id >> 5;
    let prev_word = words_buf[word_idx];
    words_buf[word_idx] = prev_word | (1u32 << (id & 31));
    Some(SeenUndo { was_empty, word_idx, prev_word })
}

fn undo_seen_bit(words_buf: &mut Vec<u32>, undo: SeenUndo) {
    if undo.was_empty {
        words_buf.clear();
    } else if let Some(slot) = words_buf.get_mut(undo.word_idx) {
        *slot = undo.prev_word;
    }
}

pub struct TextSession<'a> {
    model: &'a TextModel,
    native: NonNull<c_void>,
    context_len: usize,
    prior_kv_limit: Option<usize>,
    consumed: usize,
    next_position: i32,
    ready: bool,
    pending_prefill: Option<TextPrefill>,
    device_argmax: bool,
    glm_decode_schedule: Option<u32>,
    plan: Plan,
    guard_nax_width: bool,
    precision_mode: PrecisionMode,
    savepoints: Vec<Savepoint>,
    seen_output_words: Vec<u32>,
    mtp: bool,
    qsa_paging: Option<LiveQsaPaging>,
}

struct LiveQsaPaging {
    context: PagedFaultContext,
    promoted_blocks: usize,
}

/// Aggregate QSA page-pool telemetry across all paged layers of a session.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QsaPagedStats {
    pub fault_calls: u64,
    pub fault_cells: u64,
    pub hit_pages: u64,
    pub evictions: u64,
    pub pool_grows: u64,
    pub promoted_pages: u64,
    pub fault_ns: u64,
    pub slot_capacity: u64,
    pub allocated_bytes: u64,
    pub paged_layers: u32,
    _pad: u32,
}

/// Tokens per snapshot block. It equals the context store's aligned attention block.
pub const SNAPSHOT_BLOCK: usize = 256;

/// Maximum single-step prefill chunk per lane on non-yieldable models while decode lanes wait.
/// Multiple of `SNAPSHOT_BLOCK` (256) so incremental KV block reuse stays intact.
pub const CONCURRENT_PREFILL_CHUNK_CAP: usize = 1024;

std::thread_local! {
    static CONCURRENT_PREFILL_CAP: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

pub(crate) fn current_concurrent_prefill_cap() -> Option<usize> {
    CONCURRENT_PREFILL_CAP.with(std::cell::Cell::get)
}

pub(crate) fn with_concurrent_prefill_cap<T>(cap: Option<usize>, f: impl FnOnce() -> T) -> T {
    struct Reset(Option<usize>);
    impl Drop for Reset {
        fn drop(&mut self) {
            CONCURRENT_PREFILL_CAP.with(|cell| cell.set(self.0));
        }
    }
    let prev = CONCURRENT_PREFILL_CAP.with(|cell| cell.replace(cap));
    let _reset = Reset(prev);
    f()
}

fn lone_natural_chunk_end(
    p: &TextPrefill,
    start: usize,
    mode: PrecisionMode,
    deepseek_rows: Option<usize>,
) -> usize {
    if let Some(rows) = deepseek_rows.filter(|_| !p.multimodal) {
        return p.deepseek_chunk(start, rows).end;
    }
    if !p.multimodal && mode.allows_certified_defaults() {
        let end = match p.schedule {
            PrefillChunks::Full(width) if width > 0 => {
                ((start / width) + 1).saturating_mul(width).min(p.tokens.len())
            }
            _ => p.schedule.end(start, p.tokens.len()),
        };
        return end.min(p.segment_end(start));
    }
    p.schedule.end(start, p.tokens.len())
}

fn concurrent_lone_chunk_end(
    kind: ModelKind,
    mode: PrecisionMode,
    multimodal: bool,
    cursor: usize,
    natural_end: usize,
    max_chunk_rows: Option<usize>,
) -> (usize, bool) {
    let Some(cap) = max_chunk_rows else {
        return (natural_end, false);
    };
    if cap == 0
        || kind == ModelKind::DeepSeek41
        || multimodal
        || !mode.allows_certified_defaults()
    {
        return (natural_end, false);
    }
    let capped_end = natural_end.min(cursor.saturating_add(cap));
    (capped_end, capped_end < natural_end)
}

fn concurrent_cohort_limits(
    kind: ModelKind,
    lanes: usize,
    rounds: usize,
    rows: usize,
    max_segment: usize,
    all_certified: bool,
    max_segment_cap: Option<usize>,
) -> (usize, usize, usize) {
    let Some(cap) = max_segment_cap.filter(|&cap| {
        cap > 0 && kind != ModelKind::DeepSeek41 && all_certified
    }) else {
        return (rounds, rows, max_segment);
    };
    let max_segment = max_segment.min(cap);
    let max_rows = cap.saturating_mul(lanes.clamp(1, 2));
    let rows = rows.min(max_rows);
    let rounds = rounds.min((rows / max_segment).max(1));
    (rounds, rows, max_segment)
}

/// One record of a session snapshot, as [`TextSession::export_snapshot`] emits it.
#[derive(Clone, Copy, Debug)]
pub enum SnapshotRecord<'a> {
    /// Rows of the 256 tokens that end at `end`.
    Block { end: usize, bytes: &'a [u8], cells: usize },
    /// Every other part of the state at `end` tokens.
    Anchor { end: usize, bytes: &'a [u8] },
}

#[repr(C)]
pub(crate) struct SnapshotCell {
    pub block_index: u32,
    pub cell_index: u32,
}

type SnapshotFault = unsafe extern "C" fn(
    *mut c_void, *const SnapshotCell, usize, *const *mut u8,
) -> bool;

/// Opaque handle of a session savepoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SavepointId(u64);

/// Rust-side half of a savepoint. The native half keeps the cache marks.
#[derive(Clone, Debug)]
struct Savepoint {
    id: SavepointId,
    consumed: usize,
    next_position: i32,
    seen_output_words: Vec<u32>,
}

/// Session transactions nest at most two levels: the prompt frontier and one step.
pub const MAX_SAVEPOINT_DEPTH: usize = 2;

/// Device-side comparison of the exact and a candidate readout of one position.
/// Mirrors `vf::plan_compare::DualStats`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct DualStats {
    /// KL(exact || candidate) over the full vocabulary, in nats.
    pub kl_full: f32,
    /// KL over the exact top 128 tokens plus one tail bucket.
    pub kl_top128: f32,
    pub exact_margin: f32,
    pub cand_margin: f32,
    /// Negative log-likelihood of the target token (NaN, serialized as null, without one).
    pub nll_exact: f32,
    pub nll_cand: f32,
    pub exact_top1: u32,
    pub cand_top1: u32,
    pub finite: u8,
    #[serde(skip)]
    reserved: [u8; 3],
}

struct TextPrefill {
    tokens: Vec<u32>,
    positions: Vec<[i32; 3]>,
    next_position: i32,
    schedule: PrefillChunks,
    cursor: usize,
    /// A cohort segment ends here instead of crossing it, so a snapshot can be exported.
    stop: Option<usize>,
    /// Owned vision spans active for incremental prefill chunks.
    vision_spans: Vec<OwnedVisionSpan>,
    /// Sticky flag keeping multimodal prefills out of shared cohorts and text-only fast paths
    /// even after earlier image spans are released mid-prefill.
    multimodal: bool,
}

impl TextPrefill {
    fn remaining(&self) -> usize {
        self.tokens.len().saturating_sub(self.cursor)
    }

    /// The chunk of up to `rows` tokens at `cursor`. `rows` can exceed the snapshot grid.
    fn deepseek_chunk(&self, cursor: usize, rows: usize) -> std::ops::Range<usize> {
        let mut end = cursor + rows;
        if self.stop.is_some() && cursor < 4096 {
            // Stop at the early anchors that prompts with a shared prefix restore.
            end = end.min((cursor + 1).next_multiple_of(2048));
        }
        let end = end.max(self.schedule.end(cursor, self.tokens.len()));
        cursor..end.min(self.segment_end(cursor))
    }

    /// Chunks of up to `rows` tokens left until the end of the prompt.
    fn deepseek_chunks_left(&self, rows: usize) -> usize {
        let (mut cursor, mut chunks) = (self.cursor, 0);
        while cursor < self.tokens.len() {
            cursor = self.deepseek_chunk(cursor, rows).end;
            chunks += 1;
        }
        chunks
    }

    /// Where a cohort segment that starts at `cursor` must end at the latest.
    fn segment_end(&self, cursor: usize) -> usize {
        match self.stop {
            Some(stop) if cursor < stop => stop,
            _ => self.tokens.len(),
        }
    }
}

/// How a prefill cohort shares its row budget across lanes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CohortOrder {
    /// Longest-remaining-first right-alignment for offline batches.
    #[default]
    LongestRemaining,
    /// Lane-order processor sharing for online serving.
    Fair,
}

#[derive(Clone, Default)]
pub struct CohortPrefill {
    pub chunks: Vec<usize>,
    pub seed: Option<u32>,
}

/// The trunk of one prefill step that stopped between two layers. Until the step resumes, its
/// sessions reject every other use. To cancel it, drop this value and close or restart the
/// sessions. Drop it on the device thread.
pub struct PrefillPause {
    native: *mut c_void,
    model: *const TextModel,
    /// The native handle and the prefill cursor of each session, in the order of the call.
    sessions: Vec<(*mut c_void, usize)>,
    /// The session and the token range of each segment.
    layout: Vec<(usize, std::ops::Range<usize>)>,
    /// The Engram reader generation when the step stopped.
    generation: u64,
}

impl Default for PrefillPause {
    fn default() -> Self {
        Self {
            native: std::ptr::null_mut(),
            model: std::ptr::null(),
            sessions: Vec::new(),
            layout: Vec::new(),
            generation: 0,
        }
    }
}

impl PrefillPause {
    pub fn is_active(&self) -> bool {
        !self.native.is_null()
    }

    /// Whether `sessions` are the ones of the stopped call, in the same order and at the same
    /// cursors, with the tokens that the held layout covers.
    fn matches(&self, model: &TextModel, sessions: &[&mut TextSession<'_>]) -> bool {
        let pending = |lane: usize| sessions[lane].pending_prefill.as_ref();
        std::ptr::eq(self.model, model)
            && self.sessions.len() == sessions.len()
            && self.sessions.iter().enumerate().all(|(lane, &(native, cursor))| {
                sessions[lane].native.as_ptr() == native && pending(lane).is_some_and(|p| p.cursor == cursor)
            })
            && self.layout.iter().all(|(lane, range)| pending(*lane).is_some_and(|p| range.end <= p.tokens.len()))
    }
}

impl Drop for PrefillPause {
    fn drop(&mut self) {
        // SAFETY: The handle is null or came from a stopped prefill call, and nothing else owns it.
        unsafe { vf_dsv41_prefill_pause_free(self.native) };
    }
}

/// Lets a prefill step stop between two layers.
pub struct PrefillUntil<'a> {
    /// Holds the step while it is stopped.
    pub pause: &'a mut PrefillPause,
    /// The step calls this after each layer except the last and stops when it returns true.
    pub poll: &'a mut dyn FnMut() -> bool,
}

unsafe extern "C" fn poll_prefill(context: *mut c_void) -> bool {
    // SAFETY: The context points to the `poll` field, which outlives the native call.
    let poll = unsafe { &mut *context.cast::<&mut dyn FnMut() -> bool>() };
    poll()
}

#[cfg(test)]
fn cohort_layout(
    pending: &[&TextPrefill],
    rounds: usize,
    budget: usize,
) -> Vec<(usize, std::ops::Range<usize>)> {
    cohort_layout_with_max(pending, rounds, budget, 1024, true)
}

fn flash_cohort_tail_layout(
    pending: &[&TextPrefill],
    max_segment: usize,
) -> Option<Vec<(usize, std::ops::Range<usize>)>> {
    if pending.len() < 2 {
        return None;
    }
    let rems: Vec<usize> = pending
        .iter()
        .map(|p| p.segment_end(p.cursor).saturating_sub(p.cursor))
        .collect();
    if rems.iter().all(|&rem| (1..=1024).contains(&rem)) && rems.iter().sum::<usize>() <= 4096 {
        return Some(
            pending
                .iter()
                .enumerate()
                .map(|(lane, p)| (lane, p.cursor..p.segment_end(p.cursor)))
                .collect(),
        );
    }
    if max_segment > 1024 {
        let (target, head) = rems
            .iter()
            .copied()
            .enumerate()
            .max_by_key(|&(lane, rem)| (rem, std::cmp::Reverse(lane)))?;
        // A trimmed head never exceeds the lane's own prefill chunk.
        let cap = match pending[target].schedule {
            PrefillChunks::Full(width) => max_segment.min(width),
            _ => 0,
        };
        if cap > 1024
            && (1025..=cap).contains(&head)
            && rems
                .iter()
                .enumerate()
                .any(|(lane, &rem)| lane != target && (1..=2 * max_segment).contains(&rem))
        {
            let step = ((head - 512) & !63).max(64);
            if step < head {
                return Some(vec![(target, pending[target].cursor..pending[target].cursor + step)]);
            }
        }
    }
    None
}

fn fair_cohort_layout(
    kind: ModelKind,
    pending: &[&TextPrefill],
    rounds: usize,
    rows: usize,
    max_segment: usize,
    full_segments: bool,
) -> Vec<(usize, std::ops::Range<usize>)> {
    if kind == ModelKind::DeepSeek41 {
        return pending.iter().enumerate().map(|(lane, p)| (lane, p.deepseek_chunk(p.cursor, max_segment))).collect();
    }
    fair_cohort_tail_layout(pending, rows, max_segment, full_segments).unwrap_or_else(|| {
        rotation_layout_with_order(pending, rounds, rows, max_segment, full_segments, CohortOrder::Fair)
    })
}

fn fair_cohort_tail_layout(
    pending: &[&TextPrefill],
    rows: usize,
    max_segment: usize,
    full_segments: bool,
) -> Option<Vec<(usize, std::ops::Range<usize>)>> {
    if max_segment < 1024 {
        return None;
    }
    let mut used_rows = 0;
    let mut tails = Vec::new();
    for (lane, p) in pending.iter().enumerate() {
        if (1..=1024).contains(&p.remaining())
            && matches!(p.schedule, PrefillChunks::Full(width) if width >= 1024)
        {
            let step = cohort_step_rows(p, p.cursor, max_segment, full_segments);
            if p.cursor + step == p.segment_end(p.cursor) && used_rows + step <= rows {
                used_rows += step;
                tails.push((lane, p.cursor..p.cursor + step));
                continue;
            }
        }
        // Tail packing must serve the scheduler's lead before any other lane.
        if lane == 0 {
            return None;
        }
    }
    (tails.len() >= 2).then_some(tails)
}

fn cohort_layout_with_max(
    pending: &[&TextPrefill],
    rounds: usize,
    budget: usize,
    max_segment: usize,
    full_segments: bool,
) -> Vec<(usize, std::ops::Range<usize>)> {
    if pending.len() >= 2 && cohort_lrf_enabled() {
        longest_remaining_layout(pending, rounds, budget, max_segment, full_segments)
    } else {
        rotation_layout(pending, rounds, budget, max_segment, full_segments)
    }
}

/// `VESPERFORGE_COHORT_LRF=0` restores the fixed lane rotation for multi-session prefill.
fn cohort_lrf_enabled() -> bool {
    env::var_os("VESPERFORGE_COHORT_LRF").is_none_or(|value| value != "0")
}

fn cohort_step_rows(p: &TextPrefill, cursor: usize, max_segment: usize, full_segments: bool) -> usize {
    let limit = p.segment_end(cursor);
    let end = if full_segments && matches!(p.schedule, PrefillChunks::Full(_)) {
        limit
    } else {
        p.schedule.end(cursor, p.tokens.len()).min(limit)
    };
    (end - cursor).min(max_segment)
}

/// Fixed lane rotation: each round gives every unfinished lane one segment in lane order.
fn rotation_layout(
    pending: &[&TextPrefill],
    rounds: usize,
    budget: usize,
    max_segment: usize,
    full_segments: bool,
) -> Vec<(usize, std::ops::Range<usize>)> {
    rotation_layout_with_order(
        pending, rounds, budget, max_segment, full_segments, CohortOrder::LongestRemaining,
    )
}

fn rotation_layout_with_order(
    pending: &[&TextPrefill],
    rounds: usize,
    mut budget: usize,
    max_segment: usize,
    full_segments: bool,
    order: CohortOrder,
) -> Vec<(usize, std::ops::Range<usize>)> {
    let fair = order == CohortOrder::Fair;
    let step_rows = |p: &TextPrefill, cursor| {
        let full_segments = full_segments
            && (!fair || matches!(p.schedule, PrefillChunks::Full(width) if width >= 1024));
        cohort_step_rows(p, cursor, max_segment, full_segments)
    };
    let mut cursors: Vec<_> = pending.iter().map(|p| p.cursor).collect();
    let mut layout = Vec::new();
    for _ in 0..rounds {
        let before = layout.len();
        for (lane, (p, cursor)) in pending.iter().zip(&mut cursors).enumerate() {
            // Leave a boundary reached during this step available for snapshot export.
            if *cursor == p.tokens.len()
                || (fair && *cursor != p.cursor && p.stop == Some(*cursor))
            {
                continue;
            }
            let step = step_rows(p, *cursor);
            // A reduced row budget must still advance the lead before any other lane.
            let step = if fair && lane == 0 && layout.is_empty() { step.min(budget) } else { step };
            let unaligned_tail = *cursor + step == p.tokens.len() && step % 64 != 0;
            if unaligned_tail {
                if layout.is_empty() && step <= budget {
                    layout.push((lane, *cursor..*cursor + step));
                    return layout;
                }
                continue;
            }
            if step > budget {
                continue;
            }
            let end = *cursor + step;
            layout.push((lane, *cursor..end));
            *cursor = end;
            budget -= step;
            if budget == 0 {
                return layout;
            }
        }
        if layout.len() == before {
            break;
        }
    }
    if layout.is_empty()
        && let Some((lane, p)) = pending.iter().enumerate().find(|(_, p)| p.cursor < p.tokens.len())
    {
        let rows = step_rows(p, p.cursor).min(budget.max(1));
        layout.push((lane, p.cursor..p.cursor + rows));
    }
    layout
}

/// Longest-remaining-first: every segment goes to the lane with the most unprefilled
/// tokens (ties to the lower lane), so unequal prompts reach their ends together and
/// decode as one wide cohort instead of draining early finishers one lane at a time.
/// Segment sizes, the per-lane `rounds` limit and the rule that an unaligned final tail
/// runs alone are those of the rotation, so every native segment keeps its row count.
fn longest_remaining_layout(
    pending: &[&TextPrefill],
    rounds: usize,
    mut budget: usize,
    max_segment: usize,
    full_segments: bool,
) -> Vec<(usize, std::ops::Range<usize>)> {
    let step_rows = |p: &TextPrefill, cursor| cohort_step_rows(p, cursor, max_segment, full_segments);
    let mut cursors: Vec<_> = pending.iter().map(|p| p.cursor).collect();
    let mut taken = vec![0usize; pending.len()];
    let mut skipped = vec![false; pending.len()];
    let mut layout = Vec::new();
    let order = |cursors: &[usize]| {
        let mut lanes: Vec<_> = (0..pending.len()).collect();
        lanes.sort_by_key(|&lane| (std::cmp::Reverse(pending[lane].tokens.len().saturating_sub(cursors[lane])), lane));
        lanes
    };
    'pick: while budget > 0 {
        for lane in order(&cursors) {
            let (p, cursor) = (pending[lane], cursors[lane]);
            if cursor == p.tokens.len() || taken[lane] == rounds || skipped[lane] {
                continue;
            }
            let step = step_rows(p, cursor);
            let final_tail =
                cursor + step == p.tokens.len() && (step % 64 != 0 || step < max_segment);
            if final_tail {
                if layout.is_empty() && step <= budget {
                    return vec![(lane, cursor..cursor + step)];
                }
                skipped[lane] = true;
                continue;
            }
            if step > budget {
                skipped[lane] = true;
                continue;
            }
            layout.push((lane, cursor..cursor + step));
            cursors[lane] += step;
            taken[lane] += 1;
            budget -= step;
            continue 'pick;
        }
        break;
    }
    if layout.is_empty()
        && let Some(&lane) = order(&cursors).iter().find(|&&lane| cursors[lane] < pending[lane].tokens.len())
    {
        let p = pending[lane];
        let rows = step_rows(p, p.cursor).min(budget.max(1));
        layout.push((lane, p.cursor..p.cursor + rows));
    }
    // Keep each session's segments adjacent and in cursor order.
    layout.sort_by_key(|(lane, range)| (*lane, range.start));
    layout
}

/// Bounded whole-chunk right-alignment for DeepSeek-V4.1 cohort prefill.
///
/// Advances only the lanes with the maximum count of chunks of up to `rows` tokens
/// (measured to `tokens.len()`, never `stop`, so snapshot holds do not hide the
/// final tail) while the prompt spread stays within `max(4096, min_rem / 2)`.
/// Every chunk starts on the snapshot grid (`SNAPSHOT_BLOCK`-aligned), nearby
/// prompts finish on the same final cohort step with zero stagger, and bimodal
/// mixes fall back to advancing every lane so short requests do not starve behind
/// long prompts.
fn deepseek_cohort_layout(pending: &[&TextPrefill], rows: usize) -> Vec<(usize, std::ops::Range<usize>)> {
    if pending.len() >= 2 && rows >= DEEPSEEK_PREFILL_CHUNK_MIN {
        let mut min_rem = usize::MAX;
        let mut max_rem = 0usize;
        for p in pending {
            let rem = p.tokens.len().saturating_sub(p.cursor);
            min_rem = min_rem.min(rem);
            max_rem = max_rem.max(rem);
        }
        let align_window = 4096usize.max(min_rem / 2);
        if max_rem > min_rem && max_rem - min_rem <= align_window {
            let chunks: Vec<usize> = pending.iter().map(|p| p.deepseek_chunks_left(rows)).collect();
            let max_chunks = chunks.iter().copied().max().unwrap_or(0);
            if chunks.iter().any(|&c| c < max_chunks) {
                return pending
                    .iter()
                    .enumerate()
                    .filter(|&(lane, _)| chunks[lane] == max_chunks)
                    .map(|(lane, p)| (lane, p.deepseek_chunk(p.cursor, rows)))
                    .collect();
            }
        }
    }
    pending.iter().enumerate().map(|(lane, p)| (lane, p.deepseek_chunk(p.cursor, rows))).collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ForwardMode {
    Prefill,
    GroupedPrefill,
    Decode,
}

enum Readout<'a> {
    None,
    Logits(&'a mut TextOutput),
    Token(&'a mut u32),
}

impl TextSession<'_> {
    /// Precision plan of every later forward call of this session.
    pub fn plan(&self) -> Plan {
        self.plan
    }

    /// Select the precision plan for later calls. Prefill calls drop decode-only knobs.
    pub fn set_plan(&mut self, plan: Plan) -> Result<(), TextError> {
        let plan = plan.validate().map_err(TextError::other)?;
        self.plan = plan;
        self.guard_nax_width = false;
        Ok(())
    }

    /// Install an admitted plan, keeping explicit candidate runs active at any width.
    pub fn set_scheduled_plan(&mut self, plan: Plan) -> Result<(), TextError> {
        let mut plan = plan.validate().map_err(TextError::other)?;
        let override_plan = crate::precision::candidate_plan_override().map_err(TextError::other)?;
        let mut guard = plan.contains(Plan::C_VERIFY_NAX_QMV)
            && override_plan
                .is_none_or(|candidate| !candidate.contains(Plan::C_VERIFY_NAX_QMV));
        if guard && !self.model.has_nax_verify() {
            plan = plan.without(Plan::C_VERIFY_NAX_QMV);
            guard = false;
        }
        plan = plan.admit_nax_sdpa(|| self.model.has_nax_sdpa());
        plan = plan.admit_dsv41_prefill(self.model.kind, self.model.has_dsv41_prefill_nax());
        self.plan = plan;
        self.guard_nax_width = guard;
        Ok(())
    }

    pub fn guards_nax_width(&self) -> bool {
        self.guard_nax_width
    }

    pub fn decode_plan_for_width(&self, width: usize) -> Plan {
        self.plan
            .for_active_decode_width(width, self.guard_nax_width)
    }

    pub(crate) fn plain_decode_plan(&self) -> Plan {
        if self.plan.contains(Plan::C_VERIFY_NAX_QMV)
            && (self.dflash2_active() || self.model.dflash2_loaded())
        {
            Plan::EXACT
        } else {
            self.plan
        }
    }

    /// Precision mode governing adaptive cohort scheduling defaults.
    pub fn precision_mode(&self) -> PrecisionMode {
        self.precision_mode
    }

    /// Record the requested/admitted precision mode for this session.
    pub fn set_precision_mode(&mut self, mode: PrecisionMode) {
        self.precision_mode = mode;
        if self.model.kind == ModelKind::DeepSeek41 {
            unsafe {
                vf_dsv41_session_set_bos_sink_guard(
                    self.native.as_ptr(),
                    mode != PrecisionMode::Exact,
                );
            }
        }
    }

    pub fn prefill(&mut self, token_ids: &[u32]) -> Result<TextOutput, TextError> {
        self.prefill_with_vision(token_ids, &[])
    }

    /// Record a savepoint of a ready session. Append-only caches record lengths only and
    /// overwritten states keep their current handles, so no cache bytes are copied.
    pub fn savepoint(&mut self) -> Result<SavepointId, TextError> {
        self.begin_savepoint(false)
    }

    /// Record a savepoint for one decode row, using DeepSeek's rollback slack.
    pub(crate) fn step_savepoint(&mut self) -> Result<SavepointId, TextError> {
        self.begin_savepoint(true)
    }

    fn begin_savepoint(&mut self, single_step: bool) -> Result<SavepointId, TextError> {
        if !self.ready || self.pending_prefill.is_some() {
            return Err(TextError::other("a savepoint needs a ready session".into()));
        }
        if self.savepoints.len() >= MAX_SAVEPOINT_DEPTH {
            return Err(TextError::other("session transactions nest at most two levels".into()));
        }
        let mut id = 0;
        native_call(|err, cap| unsafe {
            vf_text_session_savepoint(self.native.as_ptr(), single_step, &mut id, err, cap)
        })?;
        let id = SavepointId(id);
        self.savepoints.push(Savepoint {
            id,
            consumed: self.consumed,
            next_position: self.next_position,
            seen_output_words: self.seen_output_words.clone(),
        });
        Ok(id)
    }

    /// Restore the session to `id`. The savepoint stays active; newer ones are released.
    /// A rollback also recovers a session whose last forward call failed.
    pub fn rollback(&mut self, id: SavepointId) -> Result<(), TextError> {
        let index = self.savepoint_index(id)?;
        if let Some(engram) = &self.model.deepseek_engram {
            engram.cancel();
        }
        native_call(|err, cap| unsafe {
            vf_text_session_rollback(self.native.as_ptr(), id.0, err, cap)
        })?;
        let mark = self.savepoints[index].clone();
        self.savepoints.truncate(index + 1);
        self.consumed = mark.consumed;
        self.next_position = mark.next_position;
        self.seen_output_words = mark.seen_output_words;
        self.pending_prefill = None;
        self.ready = true;
        Ok(())
    }

    /// Keep the current state and release `id` and every newer savepoint.
    pub fn commit(&mut self, id: SavepointId) -> Result<(), TextError> {
        let index = self.savepoint_index(id)?;
        native_call(|err, cap| unsafe {
            vf_text_session_commit(self.native.as_ptr(), id.0, err, cap)
        })?;
        self.savepoints.truncate(index);
        Ok(())
    }

    /// Number of active savepoints.
    pub fn savepoint_depth(&self) -> usize {
        self.savepoints.len()
    }

    /// Tokens consumed so far (prompt and decoded inputs).
    pub fn consumed(&self) -> usize {
        self.consumed
    }

    /// Whether this session can accept another decode step.
    pub fn is_decode_ready(&self) -> bool {
        self.ready
            && self.pending_prefill.is_none()
            && self.consumed < self.context_len
            && self.next_position < i32::MAX
    }

    /// Context slots left for decoded tokens.
    pub fn context_left(&self) -> usize {
        self.context_len - self.consumed
    }

    /// Keep a bounded session within its lease and raise the limit as the lease grows.
    pub fn set_context_limit(&mut self, context_len: usize) -> Result<(), TextError> {
        if context_len < self.context_len || context_len < self.consumed || context_len > self.model.max_context {
            return Err(TextError::context_limit(format!(
                "context limit must be within {}..={}",
                self.context_len, self.model.max_context
            )));
        }
        native_call(|err, cap| unsafe {
            vf_text_session_set_context_limit(self.native.as_ptr(), context_len, self.consumed, err, cap)
        })?;
        if self.consumed == 0 {
            self.prior_kv_limit = self.prior_kv_limit.map(|_| context_len);
        } else if self.prior_kv_limit.is_some_and(|limit| self.consumed > limit) {
            self.prior_kv_limit = Some(self.context_len);
        }
        self.context_len = context_len;
        Ok(())
    }

    /// Keep cohort segments of the running prefill from crossing the start of its last
    /// chunk, so a snapshot of the prompt can be exported there.
    pub fn hold_snapshot_point(&mut self) {
        let layout = self.model.layout();
        if let Some(p) = &mut self.pending_prefill {
            p.stop = layout.snapshot_point(p.tokens.len()).filter(|&at| at > p.cursor);
        }
    }

    pub fn set_preserve_dflash_on_savepoint(&mut self, preserve: bool) {
        unsafe { vf_text_session_set_preserve_dflash_on_savepoint(self.native.as_ptr(), preserve) }
    }

    pub fn qwen27_dflash2_bypass_backoff(&mut self) {
        unsafe { vf_text_session_qwen27_dflash2_bypass_backoff(self.native.as_ptr()) }
    }

    pub fn qwen27_dflash2_pending_inputs(&self, anchor: u32, rows: usize) -> Option<Vec<u32>> {
        if !(2..=8).contains(&rows) {
            return None;
        }
        let mut ids = vec![0; rows];
        unsafe {
            vf_text_session_qwen27_dflash2_pending_inputs(
                self.native.as_ptr(), anchor, self.next_position, rows, ids.as_mut_ptr(),
            )
        }.then_some(ids)
    }

    /// Compare full verify blocks from one frontier and advance only the exact prefix.
    pub fn qwen27_dflash2_dual_block(
        &mut self, ids: &[u32], targets: &[u32], commit_rows: usize, candidate: Plan,
    ) -> Result<(Vec<u32>, Vec<DualStats>), TextError> {
        if !self.ready || !(2..=8).contains(&ids.len()) || commit_rows == 0
            || commit_rows > ids.len() || targets.len() != commit_rows
        {
            return Err(TextError::other("invalid Qwen27 DFlash2 dual block".into()));
        }
        self.check_ids(ids, self.consumed)?;
        self.probe_kv_growth(self.consumed, self.consumed + ids.len())?;
        let mut stats = vec![DualStats::default(); commit_rows];
        let mut tokens = vec![0; commit_rows];
        native_call(|err, cap| unsafe {
            vf_text_session_qwen27_dflash2_dual_block(
                self.native.as_ptr(), ids.as_ptr(), targets.as_ptr(), ids.len(), commit_rows, self.next_position,
                candidate.for_decode().bits(), stats.as_mut_ptr(), tokens.as_mut_ptr(), err, cap,
            )
        })?;
        self.consumed += commit_rows;
        self.next_position += commit_rows as i32;
        Ok((tokens, stats))
    }

    /// Decode `token` once with `candidate` and once with the exact plan from the same state,
    /// compare both readouts on the device and keep the exact state. Returns the exact greedy
    /// token. `target`, when given, scores the next token's likelihood under both plans.
    pub fn dual_decode(
        &mut self, token: u32, candidate: Plan, target: Option<u32>,
    ) -> Result<(u32, DualStats), TextError> {
        let previous = self.plan;
        let previous_guard = self.guard_nax_width;
        let step = self.savepoint()?;
        let result = (|| {
            self.set_plan(candidate)?;
            self.capture_scores(1)?;
            self.decode_greedy(token)?;
            self.rollback(step)?;
            self.set_plan(Plan::EXACT)?;
            self.capture_scores(0)?;
            let next = self.decode_greedy(token)?;
            self.capture_scores(-1)?;
            self.commit(step)?;
            let stats = self.compare_decode_captures(target)?;
            Ok((next, stats))
        })();
        if result.is_err() {
            // Leave a usable session: drop captures and return to the state before the call.
            let _ = self.capture_scores(-1);
            if self.savepoint_index(step).is_ok() {
                let _ = self.rollback(step);
                let _ = self.commit(step);
            }
        }
        self.plan = previous;
        self.guard_nax_width = previous_guard;
        result
    }

    /// Compare and release the exact and candidate score slots on this session.
    pub fn compare_decode_captures(&mut self, target: Option<u32>) -> Result<DualStats, TextError> {
        let mut stats = DualStats::default();
        native_call(|err, cap| unsafe {
            vf_text_session_compare(self.native.as_ptr(), target.unwrap_or(u32::MAX), &mut stats, err, cap)
        })?;
        Ok(stats)
    }

    /// Feed more tokens into a ready session (a follow-up turn or a probe question) in
    /// prefill chunks and return the greedy next token. Prefill drops decode-only knobs.
    pub fn extend_greedy(&mut self, tokens: &[u32]) -> Result<u32, TextError> {
        if !self.ready || self.pending_prefill.is_some() {
            return Err(TextError::other("extending needs a ready session".into()));
        }
        self.check_ids(tokens, self.consumed)?;
        let first = self.next_position;
        if self.model.kind == ModelKind::Inkling2 && self.dflash2_active() {
            self.set_dflash2_expected_prompt_tokens(first as usize + tokens.len())?;
        }
        let positions: Vec<[i32; 3]> = (0..tokens.len())
            .map(|offset| i32::try_from(offset).ok().and_then(|offset| first.checked_add(offset)).map(|p| [p; 3]))
            .collect::<Option<_>>()
            .ok_or_else(|| TextError::context_limit("text position overflow".into()))?;
        let schedule = self.prefill_schedule();
        self.ready = false;
        let mut token = 0;
        let mut start = 0;
        while start < tokens.len() {
            let end = schedule.end(start, tokens.len());
            self.probe_kv_growth(self.consumed + start, self.consumed + end)?;
            let readout = if end == tokens.len() { Readout::Token(&mut token) } else { Readout::None };
            let remaining = tokens.len().saturating_sub(end).min(i32::MAX as usize) as i32;
            let _inkling2_remaining = (self.model.kind == ModelKind::Inkling2 && remaining > 0)
                .then(|| inkling2_runtime::PrefillRemainingGuard::single(remaining));
            let _ple_lookahead = (self.model.is_flash_next() && end < tokens.len()).then(|| {
                let next_end = schedule.end(end, tokens.len());
                PlePrefillLookaheadGuard::single(&tokens[end..next_end])
            });
            self.forward(&tokens[start..end], &positions[start..end], &[], ForwardMode::Prefill, readout)?;
            start = end;
        }
        self.consumed += tokens.len();
        self.next_position = first + tokens.len() as i32;
        self.ready = true;
        Ok(token)
    }

    /// Keep the current recurrent states in probe `slot` (handles only).
    pub fn state_probe_capture(&mut self, slot: u32) -> Result<(), TextError> {
        let mut unused = 0.0;
        native_call(|err, cap| unsafe {
            vf_text_session_state_probe(self.native.as_ptr(), 0, slot, &mut unused, err, cap)
        })
    }

    /// Read and release the captured FP32 logits in `slot` (0 or 1).
    pub fn take_captured_logits(&mut self, slot: i32) -> Result<Vec<f32>, TextError> {
        let mut logits = vec![0.0f32; self.model.vocab_size()];
        native_call(|err, cap| unsafe {
            vf_text_session_take_captured(
                self.native.as_ptr(), slot, logits.as_mut_ptr(), logits.len(), err, cap,
            )
        })?;
        Ok(logits)
    }

    /// Relative Frobenius distance between probe `slot` and the current recurrent states.
    pub fn state_probe_distance(&mut self, slot: u32) -> Result<f32, TextError> {
        let mut distance = 0.0;
        native_call(|err, cap| unsafe {
            vf_text_session_state_probe(self.native.as_ptr(), 1, slot, &mut distance, err, cap)
        })?;
        Ok(distance)
    }

    pub fn state_probe_equal(&mut self, slot: u32) -> Result<bool, TextError> {
        let mut equal = 0.0;
        native_call(|err, cap| unsafe {
            vf_text_session_state_probe(self.native.as_ptr(), 3, slot, &mut equal, err, cap)
        })?;
        Ok(equal == 1.0)
    }

    /// Release all recurrent-state probe handles.
    pub fn state_probe_clear(&mut self) -> Result<(), TextError> {
        let mut unused = 0.0;
        native_call(|err, cap| unsafe {
            vf_text_session_state_probe(self.native.as_ptr(), 2, 0, &mut unused, err, cap)
        })
    }

    /// Prefill `token_ids` while capturing the final readout logits in `slot` (0 exact, 1 cand).
    pub fn prefill_capture(&mut self, token_ids: &[u32], slot: i32) -> Result<u32, TextError> {
        self.capture_scores(slot)?;
        let res = self.prefill(token_ids);
        let _ = self.capture_scores(-1);
        res.map(|out| out.token_id)
    }

    /// Decode `token` greedily while capturing the readout logits in `slot` (0 exact, 1 cand).
    pub fn decode_greedy_capture(&mut self, token: u32, slot: i32) -> Result<u32, TextError> {
        self.capture_scores(slot)?;
        let res = self.decode_greedy(token);
        let _ = self.capture_scores(-1);
        res
    }

    /// Decode `token` and return full logits while capturing them in `slot` (0 exact, 1 cand).
    pub fn decode_capture(&mut self, token: u32, slot: i32) -> Result<TextOutput, TextError> {
        self.capture_scores(slot)?;
        let res = self.decode(token);
        let _ = self.capture_scores(-1);
        res
    }

    /// Compare `exact` (slot 0) against `cand` (slot 1) on the device and release both captures.
    pub fn compare_captured(
        exact: &mut Self, cand: &mut Self, target: Option<u32>,
    ) -> Result<DualStats, TextError> {
        let mut stats = DualStats::default();
        native_call(|err, cap| unsafe {
            vf_text_sessions_compare(
                exact.native.as_ptr(), cand.native.as_ptr(), target.unwrap_or(u32::MAX), &mut stats, err, cap,
            )
        })?;
        Ok(stats)
    }

    /// Relative Frobenius distance `||S_cand - S_exact|| / ||S_exact||` across two sessions.
    pub fn compare_state(exact: &Self, cand: &Self) -> Result<f32, TextError> {
        let mut distance = 0.0;
        native_call(|err, cap| unsafe {
            vf_text_sessions_state_distance(
                exact.native.as_ptr(), cand.native.as_ptr(), &mut distance, err, cap,
            )
        })?;
        Ok(distance)
    }

    fn capture_scores(&mut self, slot: i32) -> Result<(), TextError> {
        native_call(|err, cap| unsafe { vf_text_session_capture(self.native.as_ptr(), slot, err, cap) })
    }

    fn savepoint_index(&self, id: SavepointId) -> Result<usize, TextError> {
        self.savepoints
            .iter()
            .position(|mark| mark.id == id)
            .ok_or_else(|| TextError::other("unknown or released session savepoint".into()))
    }

    pub fn prefill_with_vision(
        &mut self,
        token_ids: &[u32],
        vision: &[VisionSpan<'_>],
    ) -> Result<TextOutput, TextError> {
        self.prefill_observed(token_ids, vision, |_| {})
    }

    /// Report the number of completed input tokens after each evaluated chunk.
    pub fn prefill_with_progress(
        &mut self,
        token_ids: &[u32],
        progress: impl FnMut(usize),
    ) -> Result<TextOutput, TextError> {
        self.prefill_observed(token_ids, &[], progress)
    }

    /// Start a text-only prefill that advances one normal model chunk at a time.
    pub fn start_text_prefill(&mut self, tokens: Vec<u32>) -> Result<(), TextError> {
        self.check_ids(&tokens, 0)?;
        let (positions, next_position, _) = prompt_positions(
            tokens.len(),
            &[],
            self.model.spatial_merge_size,
            self.model.uses_mrope(),
        )?;
        self.reset_prefill()?;
        if self.dflash2_active() {
            self.set_dflash2_expected_prompt_tokens(tokens.len())?;
        }
        self.pending_prefill = Some(TextPrefill {
            schedule: self.prefill_schedule(),
            tokens,
            positions,
            next_position,
            cursor: 0,
            stop: None,
            vision_spans: Vec::new(),
            multimodal: false,
        });
        Ok(())
    }

    /// Start an incremental multimodal prefill carrying owned vision spans across chunks.
    pub fn start_multimodal_prefill(
        &mut self,
        tokens: Vec<u32>,
        spans: Vec<OwnedVisionSpan>,
    ) -> Result<(), TextError> {
        if spans.is_empty() {
            return self.start_text_prefill(tokens);
        }
        self.check_ids(&tokens, 0)?;
        let (positions, next_position, _) = prompt_positions_owned(
            tokens.len(),
            &spans,
            self.model.spatial_merge_size,
            self.model.uses_mrope(),
        )?;
        self.reset_prefill()?;
        self.pending_prefill = Some(TextPrefill {
            schedule: self.prefill_schedule(),
            tokens,
            positions,
            next_position,
            cursor: 0,
            stop: None,
            vision_spans: spans,
            multimodal: true,
        });
        Ok(())
    }

    /// Returns true when the session's active prefill is multimodal (sticky across chunks).
    pub fn has_media_prefill(&self) -> bool {
        self.pending_prefill
            .as_ref()
            .is_some_and(|p| p.multimodal)
    }

    /// Chunk boundaries of a `len`-token text prefill where a snapshot can start: the
    /// 256-aligned starts of every chunk after the first, in ascending order. A session
    /// restored at one of them and prefilled from there runs the same chunks as a prefill
    /// from zero, so its outputs match bit for bit.
    pub fn prefill_boundaries(&self, len: usize) -> Vec<usize> {
        self.model.layout().prefill_boundaries(len)
    }

    /// The token count at a 256-aligned chunk boundary of a running text prefill, and whether
    /// the next chunk is the last chunk. Callers stream attention blocks into the write-behind
    /// ring at these boundaries. The text engine can also capture a shared prefix anchor at
    /// an early canonical boundary and captures the prompt anchor before the last chunk.
    pub fn snapshot_boundary(&self) -> Option<(usize, bool)> {
        let p = self.pending_prefill.as_ref()?;
        if p.cursor == 0 || !p.cursor.is_multiple_of(SNAPSHOT_BLOCK) {
            return None;
        }
        let last = p.schedule.end(p.cursor, p.tokens.len()) == p.tokens.len();
        Some((p.cursor, last))
    }

    /// The token count at which a running text prefill can export a complete snapshot (blocks
    /// and anchor): the start of its last chunk, when that start is a 256-aligned boundary.
    pub fn snapshot_point(&self) -> Option<usize> {
        self.snapshot_boundary().and_then(|(at, last)| last.then_some(at))
    }

    /// Bytes that decide whether a snapshot of this session fits another session: the
    /// prefill precision plan, the chunk schedule, the MTP head and the model's effective
    /// weight identity.
    pub fn snapshot_identity(&self) -> Vec<u8> {
        self.model.layout().snapshot_identity_for_mode(
            self.plan,
            self.precision_mode,
            self.mtp,
            false,
        )
    }

    /// Export the session at the snapshot point `length`: one block record for each end in
    /// `ends` (each covers the 256 tokens before it), then the anchor when `anchor` is set.
    /// The sink returns `false` to stop early. The export fails without an anchor once a
    /// streamed weight file changed.
    pub fn export_snapshot(
        &mut self,
        length: usize,
        ends: &[u64],
        anchor: bool,
        mut sink: impl FnMut(SnapshotRecord<'_>) -> bool,
    ) -> Result<(), TextError> {
        if self.snapshot_boundary().map(|(at, _)| at) != Some(length) {
            return Err(TextError::other(
                "a snapshot needs a running prefill at a 256-aligned chunk boundary".into(),
            ));
        }
        let model = self.model;
        model.verify_streaming_weights()?;
        let mut changed = None;
        let mut sink = |record: SnapshotRecord<'_>| {
            if matches!(record, SnapshotRecord::Anchor { .. })
                && let Err(err) = model.verify_streaming_weights()
            {
                changed = Some(err);
                return false;
            }
            sink(record)
        };
        type Sink<'s> = &'s mut dyn FnMut(SnapshotRecord<'_>) -> bool;
        unsafe extern "C" fn trampoline(
            user: *mut c_void, kind: u32, end: u64, data: *const u8, size: usize, cells: u32,
        ) -> bool {
            // SAFETY: `user` is the sink below and `data` holds `size` bytes for this call.
            let sink = unsafe { &mut *user.cast::<Sink<'_>>() };
            let bytes = unsafe { std::slice::from_raw_parts(data, size) };
            let end = end as usize;
            sink(if kind == 1 { SnapshotRecord::Anchor { end, bytes } } else { SnapshotRecord::Block { end, bytes, cells: cells as usize } })
        }
        let mut sink: Sink<'_> = &mut sink;
        let user = (&mut sink as *mut Sink<'_>).cast::<c_void>();
        let exported = native_call(|err, cap| unsafe {
            vf_text_session_snapshot_export(
                self.native.as_ptr(), length as u64, ends.as_ptr(), ends.len(), anchor, trampoline, user,
                err, cap,
            )
        });
        changed.map_or(exported, Err)
    }

    /// Restore `restored` tokens of `tokens` from their snapshot (`blocks` in order, then the
    /// anchor) and start a text prefill of the rest. `restored` must be one of
    /// [`Self::prefill_boundaries`] of `tokens.len()`.
    pub fn start_text_prefill_restored(
        &mut self,
        tokens: Vec<u32>,
        restored: usize,
        blocks: &[&[u8]],
        anchor: &[u8],
    ) -> Result<(), TextError> {
        self.start_text_prefill_snapshot(tokens, restored, blocks.len(), anchor, None, false, None, |index, stage| {
            let block = blocks.get(index).ok_or_else(|| TextError::other("missing snapshot block".into()))?;
            stage(block)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn start_text_prefill_snapshot<F>(
        &mut self,
        tokens: Vec<u32>,
        restored: usize,
        block_count: usize,
        anchor: &[u8],
        paging: Option<PagedFaultContext>,
        live_promote: bool,
        forced_pages: Option<usize>,
        mut stream_block: F,
    ) -> Result<(), TextError>
    where
        F: FnMut(usize, &mut dyn FnMut(&[u8]) -> Result<(), TextError>) -> Result<(), TextError>,
    {
        struct ImportGuard(*mut c_void);
        impl Drop for ImportGuard {
            fn drop(&mut self) {
                if !self.0.is_null() {
                    // SAFETY: The handle came from vf_text_session_snapshot_begin and was not consumed by finish.
                    unsafe { vf_text_session_snapshot_abort(self.0) };
                }
            }
        }

        self.check_ids(&tokens, 0)?;
        if !self.prefill_boundaries(tokens.len()).contains(&restored) {
            return Err(TextError::other("a restored prefix must end at a chunk boundary".into()));
        }
        self.model.verify_streaming_weights()?;
        let (positions, next_position, _) = prompt_positions(
            tokens.len(),
            &[],
            self.model.spatial_merge_size,
            self.model.uses_mrope(),
        )?;
        self.reset_prefill()?;
        let paged_layers = paging.as_ref().map(|provider| provider.layers() as u64);
        let live_promote = live_promote
            && paging
                .as_ref()
                .is_some_and(PagedFaultContext::can_persist_cold_blocks);
        let locked_pages = match forced_pages {
            Some(pages) => {
                if !live_promote || paged_layers.is_none_or(|layers| layers == 0) {
                    return Err(TextError::other(
                        "live QSA paging required but snapshot cannot persist paged blocks".into(),
                    ));
                }
                let locked = i32::try_from(pages)
                    .ok()
                    .filter(|&p| p > 0)
                    .ok_or_else(|| TextError::other("invalid QSA paging pool size".into()))?;
                Some(locked)
            }
            None => None,
        };
        let chunk_rows = self.prefill_schedule().max_chunk_rows();
        let configured = forced_pages.or_else(configured_qsa_snapshot_slots);
        let available = crate::bench_memory::live_memory_pressure().map(|(available, _)| available);
        let plan = plan_snapshot_prefill_growth_with(
            self.model.kind,
            self.kv_limits(0),
            self.mtp,
            restored,
            &tokens,
            paged_layers,
            configured,
            available,
            live_promote,
            chunk_rows,
        );
        self.model.maybe_evict_resident_tables(false, plan.projected_tokens, plan.growth)?;
        let pages = if let Some(locked) = locked_pages {
            locked
        } else if let Some(layers) = paged_layers {
            let post_evict_available =
                crate::bench_memory::live_memory_pressure().map(|(available, _)| available);
            plan.finalize_pages(layers, configured, post_evict_available)
        } else {
            0
        };
        let live_paging = paging.as_ref().filter(|_| pages > 0).cloned();
        let mut raw_importer: *mut c_void = std::ptr::null_mut();
        native_call(|err, cap| unsafe {
            // Native takes ownership of the paging provider on entry, including when begin fails.
            let (fault, context, drop_context) = match paging {
                Some(provider) if pages > 0 => (
                    Some(fault_snapshot_cells as SnapshotFault),
                    Box::into_raw(Box::new(provider)).cast(),
                    Some(drop_snapshot_context as unsafe extern "C" fn(*mut c_void)),
                ),
                _ => (None, std::ptr::null_mut(), None),
            };
            vf_text_session_snapshot_begin(
                self.native.as_ptr(), restored as u64, anchor.as_ptr(), anchor.len(),
                pages, fault, context, drop_context, &mut raw_importer, err, cap,
            )
        })?;
        let mut guard = ImportGuard(raw_importer);
        for index in 0..block_count {
            let importer = guard.0;
            let mut staged = false;
            stream_block(index, &mut |bytes| {
                staged = true;
                native_call(|err, cap| unsafe {
                    vf_text_session_snapshot_block(importer, index, bytes.as_ptr(), bytes.len(), err, cap)
                })
            })?;
            if !staged {
                return Err(TextError::other("snapshot block reader produced no bytes".into()));
            }
        }
        let importer = std::mem::replace(&mut guard.0, std::ptr::null_mut());
        native_call(|err, cap| unsafe {
            vf_text_session_snapshot_finish(importer, tokens.as_ptr(), err, cap)
        })?;
        let active_paged_layers = self.qsa_paged_stats().paged_layers;
        if locked_pages.is_some() && active_paged_layers == 0 {
            return Err(TextError::other(
                "live QSA paging required but did not activate on restored session".into(),
            ));
        }
        if live_promote
            && let Some(ctx) = live_paging
            && active_paged_layers > 0
        {
            self.qsa_paging = Some(LiveQsaPaging {
                context: ctx,
                promoted_blocks: restored / SNAPSHOT_BLOCK,
            });
        }
        if self.dflash2_active() {
            self.set_dflash2_expected_prompt_tokens(tokens.len())?;
        }
        self.pending_prefill = Some(TextPrefill {
            schedule: self.prefill_schedule(),
            tokens,
            positions,
            next_position,
            cursor: restored,
            stop: None,
            vision_spans: Vec::new(),
            multimodal: false,
        });
        Ok(())
    }

    /// Return the size of the next scheduled text prefill chunk.
    pub fn next_prefill_chunk_tokens(&self) -> Option<usize> {
        self.next_prefill_chunk_tokens_with_cap(None)
    }

    pub(crate) fn next_prefill_chunk_tokens_with_cap(&self, max_chunk_rows: Option<usize>) -> Option<usize> {
        let p = self.pending_prefill.as_ref()?;
        let (end, _) = self.lone_chunk_end_with_cap(p, max_chunk_rows);
        Some(end - p.cursor)
    }

    /// Remaining prompt tokens before this session completes prefill (`0` once ready).
    pub fn remaining_prefill_tokens(&self) -> usize {
        self.prefill_remaining()
    }

    /// Remaining prompt tokens across snapshot boundaries.
    pub fn prefill_remaining(&self) -> usize {
        self.pending_prefill.as_ref().map_or(0, TextPrefill::remaining)
    }

    pub fn next_prefill_chunk(&self) -> Option<(usize, bool)> {
        let p = self.pending_prefill.as_ref()?;
        let end = self.lone_chunk_end(p);
        Some((end - p.cursor, end == p.tokens.len()))
    }

    /// Where the next chunk of `p` ends when this session prefills alone.
    fn lone_chunk_end(&self, p: &TextPrefill) -> usize {
        let deepseek_rows = self.model.deepseek_engram.as_ref().map(|e| e.rows_per_lane(1));
        lone_natural_chunk_end(p, p.cursor, self.precision_mode, deepseek_rows)
    }

    fn lone_chunk_end_with_cap(&self, p: &TextPrefill, max_chunk_rows: Option<usize>) -> (usize, bool) {
        let natural_end = self.lone_chunk_end(p);
        let (end, cap_truncated) = concurrent_lone_chunk_end(
            self.model.kind,
            self.precision_mode,
            p.multimodal,
            p.cursor,
            natural_end,
            max_chunk_rows,
        );
        let schedule_end = p.schedule.end(p.cursor, p.tokens.len());
        let realigned_or_stopped = !p.multimodal
            && self.precision_mode.allows_certified_defaults()
            && self.model.kind != ModelKind::DeepSeek41
            && end < schedule_end;
        (end, cap_truncated || realigned_or_stopped)
    }

    fn kv_limits(&self, current: usize) -> Option<(usize, usize)> {
        self.prior_kv_limit.map(|old| {
            let allocated_limit = if current <= old { old } else { self.context_len };
            (allocated_limit, self.context_len)
        })
    }

    fn projected_kv_growth(&self, current: usize, projected: usize) -> u64 {
        projected_kv_growth(self.model.kind, current, projected, self.kv_limits(current), self.mtp)
    }

    fn probe_kv_growth(&self, current: usize, projected: usize) -> Result<(), TextError> {
        self.model.maybe_evict_resident_tables(
            false, projected, self.projected_kv_growth(current, projected),
        )
    }

    /// Whether the next decode step fits the session's cache buffers.
    fn decode_room(&self) -> bool {
        // SAFETY: The native handle stays valid for the life of the session.
        unsafe { vf_text_session_decode_room(self.native.as_ptr(), MTP_VERIFY_ROWS) }
    }

    /// The shared prefill cohort whose deferred device state this session still holds.
    /// The device frees that state once no open session reports the id.
    pub fn prefill_cohort_id(&self) -> Option<u64> {
        // SAFETY: The native handle stays valid for the life of the session.
        NonZeroU64::new(unsafe { vf_text_session_prefill_cohort_id(self.native.as_ptr()) }).map(NonZeroU64::get)
    }

    /// Evaluate one chunk. The last chunk returns the greedy seed.
    pub fn prefill_step_greedy(&mut self) -> Result<Option<u32>, TextError> {
        self.prefill_step_readout(None)
    }

    /// Read the seed's top-two margin when the last scheduled chunk finishes.
    pub fn prefill_step_greedy_with_margin(&mut self) -> Result<Option<(u32, f32)>, TextError> {
        let mut margin = 0.0;
        Ok(self.prefill_step_readout(Some(&mut margin))?.map(|id| (id, margin)))
    }

    fn prefill_step_readout(&mut self, margin: Option<&mut f32>) -> Result<Option<u32>, TextError> {
        self.prefill_step_readout_with_cap(margin, None).map(|(seed, _, _)| seed)
    }

    fn prefill_step_readout_with_cap(
        &mut self,
        margin: Option<&mut f32>,
        max_chunk_rows: Option<usize>,
    ) -> Result<(Option<u32>, usize, bool), TextError> {
        let needs_margin = margin.is_some() && self.pending_prefill.as_ref().is_some_and(|p| {
            self.lone_chunk_end_with_cap(p, max_chunk_rows).0 == p.tokens.len()
        });
        if self.model.kind == ModelKind::DeepSeek41 && !needs_margin && !self.has_media_prefill() {
            if self.pending_prefill.is_none() {
                return Err(TextError::other("no text prefill is in progress".into()));
            }
            return self
                .model
                .prefill_cohort_with_order(&mut [self], CohortOrder::LongestRemaining)
                .map(|outcomes| (outcomes[0].seed, outcomes[0].chunks.iter().sum(), false));
        }
        let mut p = self.pending_prefill.take()
            .ok_or_else(|| TextError::other("no text prefill is in progress".into()))?;
        let multimodal = p.multimodal;
        let (end, capped) = self.lone_chunk_end_with_cap(&p, max_chunk_rows);
        if let Err(err) = self.probe_kv_growth(p.cursor, end) {
            self.pending_prefill = Some(p);
            return Err(err);
        }
        let complete = end == p.tokens.len();
        let rows = end - p.cursor;
        let tokens = &p.tokens[p.cursor..end];
        let positions = &p.positions[p.cursor..end];
        let mode = if self.model.is_flash_next() && !multimodal && p.schedule.qwen4_grouped()
        {
            PrefillChunks::Full(1024).forward_mode(p.tokens.len(), true)
        } else {
            p.schedule.forward_mode(p.tokens.len(), self.model.is_flash_next() && !multimodal)
        };
        let mut token = 0;
        let limit = p.stop.filter(|&at| end <= at).unwrap_or(p.tokens.len());
        let remaining = limit.saturating_sub(end).min(i32::MAX as usize) as i32;
        let _inkling2_remaining = (self.model.kind == ModelKind::Inkling2 && remaining > 0)
            .then(|| inkling2_runtime::PrefillRemainingGuard::single(remaining));
        let _ple_lookahead = (self.model.is_flash_next() && !multimodal && !complete).then(|| {
            let next_natural = lone_natural_chunk_end(&p, end, self.precision_mode, None);
            let (next_end, _) = concurrent_lone_chunk_end(
                self.model.kind,
                self.precision_mode,
                multimodal,
                end,
                next_natural,
                max_chunk_rows,
            );
            PlePrefillLookaheadGuard::single(&p.tokens[end..next_end])
        });
        let chunk_spans: Vec<NativeSpan> = p
            .vision_spans
            .iter()
            .filter_map(|span| {
                NativeSpan {
                    embedding: span.embedding.as_raw(),
                    offset: span.offset,
                    first_row: span.first_row,
                    rows: span.rows,
                }
                .intersect(p.cursor, end)
            })
            .collect();
        match (complete, margin) {
            (true, Some(margin)) => {
                let mut out = self.output();
                self.forward(tokens, positions, &chunk_spans, mode, Readout::Logits(&mut out))?;
                token = out.token_id;
                *margin = top_two_margin(&out.logits);
            }
            (true, None) => {
                self.forward(tokens, positions, &chunk_spans, mode, Readout::Token(&mut token))?
            }
            (false, _) => self.forward(tokens, positions, &chunk_spans, mode, Readout::None)?,
        }
        drop(_ple_lookahead);
        if complete {
            self.complete_prefill(end, p.next_position);
            Ok((Some(token), rows, capped))
        } else {
            p.cursor = end;
            // Release Arc<ImageEmbedding> references for any image whose last chunk just completed.
            p.vision_spans.retain(|span| span.offset + span.rows > end);
            self.pending_prefill = Some(p);
            Ok((None, rows, capped))
        }
    }

    fn reset_prefill(&mut self) -> Result<(), TextError> {
        if let Some(engram) = &self.model.deepseek_engram {
            engram.cancel();
        }
        self.ready = false;
        self.pending_prefill = None;
        self.savepoints.clear();
        self.seen_output_words.clear();
        self.qsa_paging = None;
        native_call(|err, cap| unsafe { vf_text_session_reset(self.native.as_ptr(), err, cap) })?;
        self.consumed = 0;
        self.prior_kv_limit = self.prior_kv_limit.map(|_| self.context_len);
        Ok(())
    }

    fn prefill_schedule(&self) -> PrefillChunks {
        self.model.prefill_schedule()
    }

    fn complete_prefill(&mut self, consumed: usize, next_position: i32) {
        self.consumed = consumed;
        self.next_position = next_position;
        self.seen_output_words.clear();
        self.ready = true;
    }

    fn prefill_observed(
        &mut self,
        token_ids: &[u32],
        vision: &[VisionSpan<'_>],
        mut progress: impl FnMut(usize),
    ) -> Result<TextOutput, TextError> {
        self.check_ids(token_ids, 0)?;
        let (positions, next_position, spans) = prompt_positions(
            token_ids.len(),
            vision,
            self.model.spatial_merge_size,
            self.model.uses_mrope(),
        )?;

        if vision.is_empty()
            && self.model.deepseek_engram.as_ref().is_some_and(|engram| token_ids.len() > engram.prefill_rows)
        {
            self.start_text_prefill(token_ids.to_vec())?;
            loop {
                crate::signal::check().map_err(|_| TextError::interrupted())?;
                let more_than_one = self.pending_prefill.as_ref()
                    .is_some_and(|p| self.lone_chunk_end(p) < p.tokens.len());
                if !more_than_one {
                    break;
                }
                self.model.prefill_cohort_with_order(&mut [self], CohortOrder::LongestRemaining)?;
                let done = self.pending_prefill.as_ref().map_or(token_ids.len(), |p| p.cursor);
                progress(done);
            }
            let start = self.pending_prefill.take().map_or(0, |p| p.cursor);
            let mut output = self.output();
            self.probe_kv_growth(start, token_ids.len())?;
            let mode = self.prefill_schedule().forward_mode(token_ids.len(), false);
            self.forward(
                &token_ids[start..],
                &positions[start..],
                &[],
                mode,
                Readout::Logits(&mut output),
            )?;
            progress(token_ids.len());
            self.complete_prefill(token_ids.len(), next_position);
            return Ok(output);
        }

        self.reset_prefill()?;
        if vision.is_empty() && self.dflash2_active() {
            self.set_dflash2_expected_prompt_tokens(token_ids.len())?;
        }
        let mut output = self.output();
        let schedule = self.prefill_schedule();
        let mode = if self.model.is_flash_next()
            && vision.is_empty()
            && schedule.qwen4_grouped()
        {
            PrefillChunks::Full(1024).forward_mode(token_ids.len(), true)
        } else {
            schedule.forward_mode(token_ids.len(), self.model.is_flash_next() && vision.is_empty())
        };
        let mut start = 0;
        while start < token_ids.len() {
            crate::signal::check().map_err(|_| TextError::interrupted())?;
            let end = schedule.end(start, token_ids.len());
            self.probe_kv_growth(start, end)?;
            let chunk = &token_ids[start..end];
            let native_spans: Vec<_> = spans
                .iter()
                .filter_map(|span| span.intersect(start, end))
                .collect();
            let remaining = token_ids.len().saturating_sub(end).min(i32::MAX as usize) as i32;
            let _inkling2_remaining = (self.model.kind == ModelKind::Inkling2 && remaining > 0)
                .then(|| inkling2_runtime::PrefillRemainingGuard::single(remaining));
            let _ple_lookahead =
                (self.model.is_flash_next() && vision.is_empty() && end < token_ids.len())
                    .then(|| {
                        let next_end = schedule.end(end, token_ids.len());
                        PlePrefillLookaheadGuard::single(&token_ids[end..next_end])
                    });
            self.forward(
                chunk,
                &positions[start..end],
                &native_spans,
                mode,
                if end == token_ids.len() {
                    Readout::Logits(&mut output)
                } else {
                    Readout::None
                },
            )?;
            progress(end);
            start = end;
        }
        self.complete_prefill(token_ids.len(), next_position);
        Ok(output)
    }

    /// Decode one token and return the full logits for sampling or inspection.
    pub fn decode(&mut self, token_id: u32) -> Result<TextOutput, TextError> {
        let mut output = self.output();
        self.decode_with_readout(token_id, Readout::Logits(&mut output), None, false)?;
        Ok(output)
    }

    /// Decode one token and return the highest-scoring token ID.
    /// The argmax and finite check run on the device and only the token ID returns;
    /// set VESPERFORGE_DECODE_DEVICE_ARGMAX=0 before creating the session to read the
    /// full logits back and pick on the host. Both reject non-finite logits and break
    /// ties toward the lower token ID.
    pub fn decode_greedy(&mut self, token_id: u32) -> Result<u32, TextError> {
        self.decode_greedy_observed(token_id, None)
    }

    /// Decode one greedy token and fill a device-side health record when one is given.
    pub fn decode_greedy_observed(
        &mut self, token_id: u32, health: Option<&mut VfHealth>,
    ) -> Result<u32, TextError> {
        if !self.device_argmax {
            let mut output = self.output();
            self.decode_with_readout(token_id, Readout::Logits(&mut output), health, false)?;
            return Ok(output.token_id);
        }
        let mut next_token = 0;
        self.decode_with_readout(token_id, Readout::Token(&mut next_token), health, false)?;
        Ok(next_token)
    }

    fn record_seen_output_token_undo(&mut self, token_id: u32) -> Option<SeenUndo> {
        record_seen_bit_undo(&mut self.seen_output_words, self.model.vocab_size, token_id)
    }

    fn undo_seen_output_token(&mut self, undo: SeenUndo) {
        undo_seen_bit(&mut self.seen_output_words, undo);
    }

    fn seen_output_slice(&self, spec: &SamplingSpec) -> Option<&[u32]> {
        (spec.presence_penalty != 0.0 && !self.seen_output_words.is_empty())
            .then_some(self.seen_output_words.as_slice())
    }

    /// Decode `token_id` and draw the next token with the stateless sampling readout:
    /// `Philox4x32-10(seed, abs_pos, vocab_idx)` Gumbel-max over the `mask`-allowed tokens
    /// after presence penalty, temperature, top-k and top-p, reduced on the device (8 bytes return).
    /// `abs_pos` is the drawn token's absolute index (`consumed() + 1`), so a rollback, a replay or a
    /// continuation draws the same token. `mask` holds `ceil(vocab_size / 32)` words. A greedy
    /// spec without a mask or presence penalty takes the plain greedy path.
    pub fn decode_sampled(
        &mut self, token_id: u32, spec: &SamplingSpec, mask: Option<&[u32]>, health: Option<&mut VfHealth>,
    ) -> Result<u32, TextError> {
        if !spec.uses_sampled_readout(mask.is_some()) {
            return self.decode_greedy_observed(token_id, health);
        }
        if !self.ready {
            return Err(TextError::other("prefill is required before decode".into()));
        }
        self.check_ids(&[token_id], self.consumed)?;
        self.probe_kv_growth(self.consumed, self.consumed + 1)?;
        let abs_pos = self.consumed as u64 + 1;
        let expected_seen = (spec.presence_penalty != 0.0).then_some(self.model.vocab_size.div_ceil(32));
        self.validate_sampling_inputs(spec, abs_pos, mask, expected_seen)?;
        let undo = if spec.presence_penalty != 0.0 {
            self.record_seen_output_token_undo(token_id)
        } else {
            None
        };
        let use_seen = spec.presence_penalty != 0.0 && !self.seen_output_words.is_empty();
        let result = self.with_sampling(spec, abs_pos, mask, use_seen, |session| {
            let mut next_token = 0;
            session.decode_with_readout(token_id, Readout::Token(&mut next_token), health, true)?;
            Ok(next_token)
        });
        if result.is_err() && let Some(undo) = undo {
            self.undo_seen_output_token(undo);
        }
        result
    }

    /// [`Self::prefill_step_greedy`] with the seed drawn like [`Self::decode_sampled`]
    /// (`abs_pos` = prompt length). Prompt tokens are never subject to `presence_penalty`.
    pub fn prefill_step_sampled(
        &mut self, spec: &SamplingSpec, mask: Option<&[u32]>,
    ) -> Result<Option<u32>, TextError> {
        self.prefill_step_sampled_with_cap(spec, mask, None).map(|(seed, _, _)| seed)
    }

    fn prefill_step_sampled_with_cap(
        &mut self,
        spec: &SamplingSpec,
        mask: Option<&[u32]>,
        max_chunk_rows: Option<usize>,
    ) -> Result<(Option<u32>, usize, bool), TextError> {
        if spec.temperature <= 0.0 && mask.is_none() {
            return self.prefill_step_readout_with_cap(None, max_chunk_rows);
        }
        let abs_pos = self.pending_prefill.as_ref()
            .ok_or_else(|| TextError::other("no text prefill is in progress".into()))?
            .tokens.len() as u64;
        self.with_sampling(spec, abs_pos, mask, false, |session| {
            session.prefill_step_readout_with_cap(None, max_chunk_rows)
        })
    }

    /// Like [`Self::prefill_step_sampled`], with a chunk that `until` can stop between two layers.
    /// A stopped chunk returns `None`. Call again to run the rest of it.
    pub fn prefill_step_until(
        &mut self, spec: &SamplingSpec, mask: Option<&[u32]>, until: PrefillUntil<'_>,
    ) -> Result<Option<Option<u32>>, TextError> {
        self.prefill_step_until_capped(spec, mask, until, None)
            .map(|outcome| outcome.map(|outcome| outcome.seed))
    }

    /// Like [`Self::prefill_step_until`], optionally capping non-yieldable certified-default
    /// chunks to `max_chunk_rows` and reporting capped steps in [`CohortPrefill::chunks`].
    pub(crate) fn prefill_step_until_capped(
        &mut self,
        spec: &SamplingSpec,
        mask: Option<&[u32]>,
        until: PrefillUntil<'_>,
        max_chunk_rows: Option<usize>,
    ) -> Result<Option<CohortPrefill>, TextError> {
        let Some(pending) = self.pending_prefill.as_ref()
            .filter(|_| self.model.kind == ModelKind::DeepSeek41 && !self.has_media_prefill())
        else {
            let (seed, rows, capped) = self.prefill_step_sampled_with_cap(spec, mask, max_chunk_rows)?;
            let chunks = if capped { vec![rows] } else { Vec::new() };
            return Ok(Some(CohortPrefill { chunks, seed }));
        };
        let abs_pos = pending.tokens.len() as u64;
        let step = |session: &mut Self| {
            session.model.prefill_cohort_until(&mut [session], CohortOrder::LongestRemaining, Some(until))
                .map(|outcomes| outcomes.map(|outcomes| CohortPrefill {
                    chunks: Vec::new(),
                    seed: outcomes[0].seed,
                }))
        };
        if spec.temperature <= 0.0 && mask.is_none() {
            step(self)
        } else {
            self.with_sampling(spec, abs_pos, mask, false, step)
        }
    }

    fn validate_sampling_inputs(
        &self, spec: &SamplingSpec, abs_pos: u64, mask: Option<&[u32]>, seen_len: Option<usize>,
    ) -> Result<SampleParams, TextError> {
        let mut params = SampleParams::new(spec, abs_pos);
        let words = self.model.vocab_size.div_ceil(32);
        if let Some(mask) = mask {
            if mask.len() != words {
                return Err(TextError::other(format!("sampling mask has {} words, expected {words}", mask.len())));
            }
            params.flags |= FLAG_MASK;
        }
        if let Some(len) = seen_len {
            if len != words {
                return Err(TextError::other(format!("sampling seen bitmap has {len} words, expected {words}")));
            }
            params.flags |= FLAG_SEEN;
        }
        Ok(params)
    }

    fn sampling_params(
        &self, spec: &SamplingSpec, abs_pos: u64, mask: Option<&[u32]>, seen: Option<&[u32]>,
    ) -> Result<SampleParams, TextError> {
        self.validate_sampling_inputs(spec, abs_pos, mask, seen.map(<[u32]>::len))
    }

    /// Run `step` with this thread's single-lane readouts routed through the sampling readout.
    fn with_sampling<T>(
        &mut self, spec: &SamplingSpec, abs_pos: u64, mask: Option<&[u32]>, use_seen: bool,
        step: impl FnOnce(&mut Self) -> Result<T, TextError>,
    ) -> Result<T, TextError> {
        let seen = use_seen.then_some(self.seen_output_words.as_slice());
        let params = self.sampling_params(spec, abs_pos, mask, seen)?;
        struct Scope;
        impl Drop for Scope {
            fn drop(&mut self) {
                unsafe {
                    vf_text_sampled_readout(
                        std::ptr::null(),
                        std::ptr::null(),
                        0,
                        std::ptr::null(),
                        0,
                    )
                };
            }
        }
        let (mask_ptr, words) = mask.map_or((std::ptr::null(), 0), |m| (m.as_ptr(), m.len()));
        let (seen_ptr, seen_words) = seen.map_or((std::ptr::null(), 0), |s| (s.as_ptr(), s.len()));
        unsafe { vf_text_sampled_readout(&params, mask_ptr, words, seen_ptr, seen_words) };
        let _scope = Scope;
        step(self)
    }

    /// Terminal tokens of the running request (EOS unless ignored, `stop_token_ids`). An
    /// MTP verification whose row 0 yields one of them commits only row 0 and rolls the
    /// trunk (KV, GDN / KDA recurrent state, PLE history) back to that `S1` frontier, so a
    /// continuation of the turn sees exactly the cache a plain decode leaves.
    pub fn set_stop_ids(&mut self, ids: &[u32]) {
        unsafe { vf_text_session_set_stops(self.native.as_ptr(), ids.as_ptr(), ids.len()) };
    }

    fn decode_with_readout(
        &mut self, token_id: u32, output: Readout<'_>, health: Option<&mut VfHealth>, sampled: bool,
    ) -> Result<(), TextError> {
        if !self.ready {
            return Err(TextError::other("prefill is required before decode".into()));
        }
        self.check_ids(&[token_id], self.consumed)?;
        self.probe_kv_growth(self.consumed, self.consumed + 1)?;
        self.ready = false;
        self.forward_observed(
            &[token_id],
            &[[self.next_position; 3]],
            &[],
            ForwardMode::Decode,
            output,
            health,
            sampled,
        )?;
        self.consumed += 1;
        self.next_position += 1;
        self.ready = true;
        Ok(())
    }

    fn check_glm_nextn_plan(&self) -> Result<(), TextError> {
        if self.glm_decode_schedule.is_some() && !self.plan.for_decode().is_exact() {
            return Err(TextError::other("GLM NextN requires an exact precision plan".into()));
        }
        Ok(())
    }

    /// Start an MTP head timeline. Call before prefill on a model from
    /// [`TextModel::load_mtp`]. The head folds every committed trunk row.
    pub fn enable_mtp(&mut self) -> Result<(), TextError> {
        if !self.model.mtp {
            return Err(TextError::other("the model was loaded without its MTP head".into()));
        }
        self.check_glm_nextn_plan()?;
        native_call(|err, cap| unsafe { vf_text_mtp_enable(self.native.as_ptr(), err, cap) })?;
        self.mtp = true;
        Ok(())
    }

    /// Whether the session has at least two context slots left for a two-row MTP verify.
    pub fn can_verify_mtp_pair(&self) -> bool {
        !matches!(self.model.kind, ModelKind::Inkling2 | ModelKind::Ernie55)
            && self.context_len - self.consumed >= 2
    }

    /// Propose the token that follows `token`, the next trunk input.
    pub fn mtp_draft(&mut self, token: u32) -> Result<u32, TextError> {
        if !self.ready {
            return Err(TextError::other("prefill is required before an MTP draft".into()));
        }
        self.check_ids(&[token], self.consumed)?;
        let mut draft = 0;
        if let Some(flags) = self.glm_decode_schedule {
            self.check_glm_nextn_plan()?;
            native_call(|err, cap| unsafe {
                vf_glm_mtp_draft_p(
                    self.native.as_ptr(),
                    token,
                    &mut draft,
                    flags,
                    crate::glm53::decode_async_interval(),
                    err,
                    cap,
                )
            })?;
            return Ok(draft);
        }
        native_call(|err, cap| unsafe {
            vf_text_mtp_draft(self.native.as_ptr(), token, &mut draft, err, cap)
        })?;
        Ok(draft)
    }

    /// Rows a verification step may take: the caller's `max_rows` within the context left
    /// and [`MTP_VERIFY_ROWS`]. Verifying a `[token, draft]` pair commits up to two tokens,
    /// so `max_rows` must be at least two.
    fn verify_rows(&self, max_rows: usize) -> Result<usize, TextError> {
        if max_rows < 2 {
            return Err(TextError::other(format!(
                "MTP verification requires max_rows >= 2, got {max_rows}"
            )));
        }
        let rows = max_rows.min(self.context_left()).min(MTP_VERIFY_ROWS);
        if rows < 2 {
            return Err(TextError::context_limit(format!(
                "text input exceeds session context length {}",
                self.context_len
            )));
        }
        Ok(rows)
    }

    /// Verify `[token, draft]` in one trunk step. `max_rows` counts the tokens the caller can
    /// still take and must be at least two (use `decode` when fewer than two tokens remain).
    /// A Flash or Ling-3.2 session adds copy rows within it. Returns the committed greedy tokens, which
    /// equal those of as many plain decode steps, and the head's next proposal.
    pub fn mtp_verify(&mut self, token: u32, draft: u32, max_rows: usize) -> Result<MtpStep, TextError> {
        self.mtp_verify_observed(token, draft, max_rows, None)
    }

    /// Verify `[token, draft]` in one trunk step with lazy greedy grammar enforcement.
    /// The target runs unconstrained `verify_readout` first and slices a single-row `TokenMask`
    /// only on the first row that violates the grammar or has any non-finite logit.
    pub fn mtp_verify_constrained(
        &mut self,
        token: u32,
        draft: u32,
        max_rows: usize,
        constraint: &mut crate::grammar::Constraint,
    ) -> Result<MtpStep, TextError> {
        if self.model.kind == ModelKind::Bailing || self.glm_decode_schedule.is_some() {
            return Err(TextError::other(
                "constrained MTP verification is unsupported for this model".into(),
            ));
        }
        let plan = self.decode_plan_for_width(1).for_decode();
        if !plan.allows_mtp(self.model.kind) {
            return Err(TextError::other("unsupported precision plan for MTP verification".into()));
        }
        if !self.ready {
            return Err(TextError::other("prefill is required before MTP verification".into()));
        }
        let rows = self.verify_rows(max_rows)?;
        self.check_ids(&[token, draft], self.consumed)?;
        self.probe_kv_growth(self.consumed, self.consumed + rows)?;
        let mut step = NativeMtpStep { tokens: [0; MTP_VERIFY_ROWS], count: 0, draft: 0 };
        let mut working = constraint.clone();
        let mut state = GrammarOracleState { constraint: &mut working };
        let oracle = make_grammar_oracle(&mut state);
        self.ready = false;
        native_call(|err, cap| unsafe {
            vf_text_verify_mtp2_constrained(
                self.native.as_ptr(),
                token,
                draft,
                self.next_position,
                rows as u32,
                &mut step,
                std::ptr::null_mut(),
                0,
                plan.bits(),
                std::ptr::null_mut(),
                &oracle,
                err,
                cap,
            )
        })?;
        let count = step.count as usize;
        if count > 0 {
            *constraint = working;
            self.consumed += count;
            self.next_position += count as i32;
        }
        self.ready = true;
        Ok(MtpStep { tokens: step.tokens, count, draft: step.draft })
    }

    /// Verify a pair and optionally return the top-token probability of each committed row.
    /// Pass a probability buffer only for a non-exact MTP plan.
    pub fn mtp_verify_observed(
        &mut self, token: u32, draft: u32, max_rows: usize,
        probabilities: Option<&mut [f32; MTP_VERIFY_ROWS]>,
    ) -> Result<MtpStep, TextError> {
        if probabilities.is_some() && (!self.model.supports_observed_mtp() || self.glm_decode_schedule.is_some()) {
            return Err(TextError::other("observed MTP probabilities are unsupported for this model".into()));
        }
        let plan = self.decode_plan_for_width(1).for_decode();
        if !plan.allows_mtp(self.model.kind) {
            return Err(TextError::other("unsupported precision plan for MTP verification".into()));
        }
        if !self.ready {
            return Err(TextError::other("prefill is required before MTP verification".into()));
        }
        let rows = self.verify_rows(max_rows)?;
        self.check_ids(&[token, draft], self.consumed)?;
        self.probe_kv_growth(self.consumed, self.consumed + rows)?;
        let mut step = NativeMtpStep { tokens: [0; MTP_VERIFY_ROWS], count: 0, draft: 0 };
        if self.model.kind == ModelKind::Bailing {
            self.ready = false;
            native_call(|err, cap| unsafe {
                bailing_runtime::vf_bailing_mtp_step(
                    self.native.as_ptr(), token, draft, self.next_position, rows as u32, &mut step, err, cap,
                )
            })?;
        } else if let Some(flags) = self.glm_decode_schedule {
            self.ready = false;
            native_call(|err, cap| unsafe {
                vf_glm_verify_mtp2_p(
                    self.native.as_ptr(),
                    token,
                    draft,
                    self.consumed as i32,
                    &mut step,
                    flags,
                    crate::glm53::decode_async_interval(),
                    err,
                    cap,
                )
            })?;
        } else {
            self.ready = false;
            native_call(|err, cap| unsafe {
                vf_text_verify_mtp2(
                    self.native.as_ptr(),
                    token,
                    draft,
                    self.next_position,
                    rows as u32,
                    &mut step,
                    std::ptr::null_mut(),
                    0,
                    plan.bits(),
                    probabilities.map_or(std::ptr::null_mut(), |rows| rows.as_mut_ptr()),
                    err,
                    cap,
                )
            })?;
        }
        let count = step.count as usize;
        self.consumed += count;
        self.next_position += count as i32;
        self.ready = true;
        Ok(MtpStep { tokens: step.tokens, count, draft: step.draft })
    }

    /// Whether the next decode step can draft: the session's MTP timeline follows the
    /// trunk. A rollback or failed readout ends the timeline so the lane decodes plainly.
    pub fn mtp_ready(&self) -> bool {
        if !self.ready {
            return false;
        }
        if self.model.kind == ModelKind::Bailing {
            let mut ready = false;
            return native_call(|err, cap| unsafe {
                bailing_runtime::vf_bailing_mtp_ready(self.native.as_ptr(), &mut ready, err, cap)
            }).is_ok() && ready;
        }
        unsafe { vf_text_mtp_ready(self.native.as_ptr()) }
    }

    /// Enable external DFlash2 drafting on this session.
    pub fn enable_dflash2(&mut self) -> Result<(), TextError> {
        if !self.model.dflash2_loaded() {
            return Err(TextError::other(
                "the model was loaded without an external DFlash2 draft".into(),
            ));
        }
        validate_dflash2_lane_plan(self.model.kind, self.plan, 1, false, false, "DFlash2 drafting")?;
        native_call(|err, cap| unsafe { vf_text_session_dflash2_enable(self.native.as_ptr(), err, cap) })
    }

    /// Whether external DFlash2 drafting is active on this session.
    pub fn dflash2_active(&self) -> bool {
        unsafe { vf_text_session_dflash2_active(self.native.as_ptr()) }
    }

    /// Whether this session currently holds an armed DFlash2 draft block at `next_position`.
    pub fn dflash2_has_draft(&self) -> bool {
        self.ready && unsafe { vf_text_session_dflash2_has_draft(self.native.as_ptr(), self.next_position) }
    }

    /// Declare total prompt token length before chunked prefill so only the tail window is tapped.
    pub fn set_dflash2_expected_prompt_tokens(&mut self, expected_tokens: usize) -> Result<(), TextError> {
        let count = u32::try_from(expected_tokens)
            .map_err(|_| TextError::other("prompt length exceeds u32 DFlash2 limit".into()))?;
        native_call(|err, cap| unsafe {
            vf_text_session_dflash2_set_expected_prompt_tokens(self.native.as_ptr(), count, err, cap)
        })
    }

    /// Propose the next DFlash2 draft block anchored at `anchor_token`.
    pub fn dflash2_propose(
        &mut self,
        anchor_token: u32,
        spec: &SamplingSpec,
    ) -> Result<bool, TextError> {
        validate_dflash2_sampling(spec, true)?;
        if !self.ready {
            return Err(TextError::other(
                "prefill is required before DFlash2 proposal".into(),
            ));
        }
        self.check_ids(&[anchor_token], self.consumed)?;
        let sample = SampleParams::new(spec, self.consumed as u64 + 1);
        let mut armed = false;
        native_call(|err, cap| unsafe {
            vf_text_session_dflash2_propose(
                self.native.as_ptr(),
                anchor_token,
                self.next_position,
                &sample,
                &mut armed,
                err,
                cap,
            )
        })?;
        Ok(armed)
    }

    /// Run one DFlash2 verification step (falling back cleanly to plain 1-token decode when unarmed).
    pub fn dflash2_verify_step(
        &mut self,
        token: u32,
        max_rows: usize,
        spec: &SamplingSpec,
    ) -> Result<DFlash2Step, TextError> {
        self.dflash2_verify_step_inner(token, max_rows, spec, None)
    }

    /// Run one greedy DFlash2 verification step with lazy `0-ULP` grammar enforcement.
    /// Non-greedy sampling (`temperature > 0`) is rejected and keeps the plain sampled path.
    pub fn dflash2_verify_step_constrained(
        &mut self,
        token: u32,
        max_rows: usize,
        spec: &SamplingSpec,
        constraint: &mut crate::grammar::Constraint,
    ) -> Result<DFlash2Step, TextError> {
        self.dflash2_verify_step_inner(token, max_rows, spec, Some(constraint))
    }

    fn dflash2_verify_step_inner(
        &mut self,
        token: u32,
        max_rows: usize,
        spec: &SamplingSpec,
        constraint: Option<&mut crate::grammar::Constraint>,
    ) -> Result<DFlash2Step, TextError> {
        let has_grammar = constraint.is_some();
        validate_dflash2_sampling(spec, has_grammar)?;
        if has_grammar && spec.temperature > 0.0 {
            return Err(TextError::other(
                "invalid or constrained DFlash2 sampling".into(),
            ));
        }
        if self.model.kind == ModelKind::Inkling2 && (spec.temperature > 0.0 || has_grammar) {
            return Err(TextError::other(
                "Inkling-2 DFlash2 supports greedy exact decoding only".into(),
            ));
        }
        validate_dflash2_lane_plan(
            self.model.kind,
            self.plan,
            1,
            spec.temperature > 0.0,
            has_grammar,
            "DFlash2 verification",
        )?;
        if !self.ready {
            return Err(TextError::other(
                "prefill is required before DFlash2 verification".into(),
            ));
        }
        if max_rows == 0 {
            return Err(TextError::other("DFlash2 verification requires max_rows >= 1".into()));
        }
        let max_verify_rows = dflash2_single_verify_rows(self.model.kind);
        let budget = max_rows.min(self.context_left()).min(max_verify_rows);
        if budget == 0 {
            return Err(TextError::context_limit(format!(
                "text input exceeds session context length {}",
                self.context_len
            )));
        }
        self.check_ids(&[token], self.consumed)?;
        self.probe_kv_growth(self.consumed, self.consumed + budget)?;
        let mut tokens = [0u32; DFLASH2_SINGLE_VERIFY_ROWS];
        let mut count = 0usize;
        let mut next_armed = false;
        let mut stopped = false;
        let sample = SampleParams::new(spec, self.consumed as u64 + 1);
        let plan = self.plan.for_decode();
        self.ready = false;
        let mut working = constraint.as_deref().cloned();
        let result = if let Some(ref mut working_constraint) = working {
            let mut state = GrammarOracleState { constraint: working_constraint };
            let oracle = make_grammar_oracle(&mut state);
            native_call(|err, cap| unsafe {
                vf_text_session_dflash2_verify_step_constrained(
                    self.native.as_ptr(),
                    token,
                    self.next_position,
                    budget as u32,
                    plan.bits(),
                    &sample,
                    &oracle,
                    tokens.as_mut_ptr(),
                    tokens.len(),
                    &mut count,
                    &mut next_armed,
                    &mut stopped,
                    err,
                    cap,
                )
            })
        } else {
            native_call(|err, cap| unsafe {
                vf_text_session_dflash2_verify_step(
                    self.native.as_ptr(),
                    token,
                    self.next_position,
                    budget as u32,
                    plan.bits(),
                    &sample,
                    tokens.as_mut_ptr(),
                    tokens.len(),
                    &mut count,
                    &mut next_armed,
                    &mut stopped,
                    err,
                    cap,
                )
            })
        };
        if let Err(err) = result {
            let inkling2_rolled_back = self.model.kind == ModelKind::Inkling2
                && plan.is_exact()
                && matches!(
                    err.message.as_str(),
                    "non-finite Inkling2 verification logits"
                        | "non-finite Inkling2 DFlash2 decode logits"
                );
            self.ready = inkling2_rolled_back
                || (plan.intersects(Plan::DFLASH2_NAX_VERIFY) && err.is_dflash2_nonfinite());
            return Err(err);
        }
        if count > 0
            && let (Some(dst), Some(src)) = (constraint, working)
        {
            *dst = src;
        }
        self.consumed += count;
        self.next_position += count as i32;
        self.ready = true;
        Ok(DFlash2Step {
            tokens,
            count,
            next_armed,
            stopped,
            nonfinite: false,
        })
    }

    /// Read cumulative DFlash2 statistics recorded on this session.
    pub fn dflash2_stats(&self) -> DFlash2Stats {
        let mut out = [0u64; 5];
        unsafe { vf_text_session_dflash2_stats(self.native.as_ptr(), out.as_mut_ptr()) };
        DFlash2Stats {
            verify_steps: out[0],
            draft_tokens: out[1],
            accepted: out[2],
            committed: out[3],
            sentinel_disabled_steps: out[4],
        }
    }

    /// Whether this lane can run a lossless copy or DSpark step.
    pub fn copy_ready(&self) -> bool {
        self.ready && self.context_left() >= 2 && unsafe {
            match self.model.kind {
                ModelKind::DeepSeek41 => vf_dsv41_copy_ready(self.native.as_ptr(), false),
                ModelKind::Inkling2 => inkling2_runtime::vf_inkling2_dspark_ready(self.native.as_ptr()),
                ModelKind::Ernie55 => ernie55_runtime::vf_ernie55_dspark_ready(self.native.as_ptr()),
                _ => false,
            }
        }
    }

    pub fn deepseek_copy_ready(&self) -> bool {
        self.model.kind == ModelKind::DeepSeek41 && self.copy_ready()
    }

    /// Run one lossless single-lane DeepSeek greedy step with unanchored n-gram copy drafting.
    /// `max_emit` bounds the number of tokens committed in this call. On an n-gram miss this
    /// falls straight through to a plain single-row decode with zero rollback overhead.
    pub fn deepseek_copy_step(&mut self, token: u32, max_emit: usize) -> Result<DeepSeekCopyStep, TextError> {
        if self.model.kind != ModelKind::DeepSeek41 {
            return Err(TextError::other("this model does not support DeepSeek copy drafting".into()));
        }
        self.copy_step_wide(token, max_emit)
    }

    /// Verify deterministic copy drafts with the ordinary target draws at their absolute
    /// positions. Returns `None` if sampled copy drafting is unavailable.
    pub fn copy_step_sampled(
        &mut self, token: u32, max_emit: usize, spec: &SamplingSpec,
    ) -> Result<Option<DeepSeekCopyStep>, TextError> {
        if self.model.kind != ModelKind::DeepSeek41
            || !spec.supports_dflash2()
            || spec.temperature <= 0.0
            || !self.ready
            || max_emit.min(self.context_left()) < 2
            || !unsafe { vf_dsv41_copy_ready(self.native.as_ptr(), true) }
        {
            return Ok(None);
        }
        self.with_sampling(spec, self.consumed as u64 + 1, None, false, |session| {
            session.copy_step_wide(token, max_emit).map(Some)
        })
    }

    pub fn copy_step(&mut self, token: u32, max_emit: usize) -> Result<CopyStep, TextError> {
        self.copy_step_into(token, max_emit).map(|(step, _)| step)
    }

    /// Run a single-lane copy or DSpark step with room for DeepSeek's widest verify step.
    pub fn copy_step_wide(&mut self, token: u32, max_emit: usize) -> Result<DeepSeekCopyStep, TextError> {
        self.copy_step_into(token, max_emit).map(|(step, _)| step)
    }

    /// Run one copy step and return the number of target rows it verified.
    pub fn copy_step_wide_with_rows(&mut self, token: u32, max_emit: usize)
        -> Result<(DeepSeekCopyStep, usize), TextError>
    {
        self.copy_step_into(token, max_emit)
    }

    fn copy_step_into<const N: usize>(&mut self, token: u32, max_emit: usize)
        -> Result<(CopyStep<N>, usize), TextError>
    {
        let step = match self.model.kind {
            ModelKind::DeepSeek41 => None,
            ModelKind::Inkling2 => Some(inkling2_runtime::vf_inkling2_dspark_step as CopyStepFn),
            ModelKind::Ernie55 => Some(ernie55_runtime::vf_ernie55_dspark_step as CopyStepFn),
            _ => return Err(TextError::other("this model does not support copy or DSpark drafting".into())),
        };
        if !self.ready {
            return Err(TextError::other("prefill is required before decoding".into()));
        }
        if max_emit == 0 {
            return Err(TextError::other("copy step requires max_emit >= 1".into()));
        }
        self.check_ids(&[token], self.consumed)?;
        let native_cap = if self.model.kind == ModelKind::DeepSeek41 { DEEPSEEK_COPY_ROWS } else { 8 };
        let cap = max_emit.min(self.context_left()).min(native_cap).min(N);
        let plan = match self.model.kind {
            ModelKind::Inkling2 | ModelKind::DeepSeek41 => self.plan.for_decode(),
            _ => self.plan,
        };
        self.probe_kv_growth(self.consumed, self.consumed + cap)?;
        let mut tokens = [0u32; N];
        let mut count = 0usize;
        let mut rows = 0usize;
        self.ready = false;
        let _engram = self.model.deepseek_engram.as_deref().map(DeepSeekEngram::begin_decode);
        native_call(|err, capacity| unsafe {
            match step {
                Some(step) => step(self.native.as_ptr(), token, cap as i32, plan.0,
                                   tokens.as_mut_ptr(), &mut count, err, capacity),
                None => vf_dsv41_copy_step(self.native.as_ptr(), token, cap as i32, plan.0,
                                          tokens.as_mut_ptr(), &mut count, &mut rows, err, capacity),
            }
        })?;
        self.ready = true;
        if rows > 0 && count == 0 {
            return Err(TextError::copy_nonfinite(rows, "non-finite text logits"));
        }
        self.consumed += count;
        self.next_position += count as i32;
        Ok((CopyStep { tokens, count }, rows))
    }

    pub(crate) fn finish_generation_profile(&self) {
        if self.model.kind == ModelKind::DeepSeek41 {
            unsafe { vf_dsv41_finish_generation_profile(self.native.as_ptr()) };
        }
    }

    /// DeepSeek n-gram copy-draft counters of this session.
    pub fn deepseek_copy_stats(&self) -> DeepSeekCopyStats {
        let mut out = [0u64; 5];
        unsafe { vf_dsv41_copy_stats(self.native.as_ptr(), out.as_mut_ptr()) };
        DeepSeekCopyStats {
            steps: out[0],
            draft_steps: out[1],
            draft_tokens: out[2],
            accepted: out[3],
            committed: out[4],
        }
    }

    /// History copy counters of this session (DSpark and external DFlash2 heads).
    pub fn history_copy_stats(&self) -> Option<HistoryCopyStats> {
        (matches!(self.model.kind, ModelKind::Inkling2 | ModelKind::Ernie55)
            || self.model.dflash2_loaded())
            .then(|| {
                let mut out = [0u64; 4];
                unsafe { vf_history_copy_stats(self.native.as_ptr(), out.as_mut_ptr()) };
                let [steps, draft_tokens, accepted, committed] = out;
                HistoryCopyStats { steps, draft_tokens, accepted, committed }
            })
    }

    /// Draft counters for the active DSpark head.
    pub fn dspark_stats(&self) -> DeepSeekDsparkStats {
        let mut out = [0u64; 6];
        unsafe {
            match self.model.kind {
                ModelKind::Inkling2 => {
                    inkling2_runtime::vf_inkling2_dspark_stats(self.native.as_ptr(), out.as_mut_ptr());
                }
                ModelKind::Ernie55 => {
                    ernie55_runtime::vf_ernie55_dspark_stats(self.native.as_ptr(), out.as_mut_ptr());
                }
                _ => {
                    vf_dsv41_dspark_stats(self.native.as_ptr(), out.as_mut_ptr());
                }
            }
        };
        DeepSeekDsparkStats {
            steps: out[0],
            draft_tokens: out[1],
            accepted: out[2],
            committed: out[3],
            copy_short_circuits: out[4],
            dspark_loaded: out[5] != 0,
        }
    }

    pub fn deepseek_dspark_stats(&self) -> DeepSeekDsparkStats {
        if self.model.kind == ModelKind::DeepSeek41 { self.dspark_stats() } else { DeepSeekDsparkStats::default() }
    }

    /// Head counters of this session.
    pub fn mtp_stats(&self) -> MtpStats {
        let mut out = [0u64; 8];
        if self.model.kind == ModelKind::Bailing {
            if native_call(|err, cap| unsafe {
                bailing_runtime::vf_bailing_mtp_stats(self.native.as_ptr(), out.as_mut_ptr(), err, cap)
            }).is_err() {
                return MtpStats::default();
            }
        } else {
            unsafe { vf_text_mtp_stats(self.native.as_ptr(), out.as_mut_ptr()) };
        }
        MtpStats {
            drafts: out[0],
            verify_steps: out[1],
            accepted: out[2],
            committed: out[3],
            folded_rows: out[4],
            draft_rows: out[5],
            valid: out[6] != 0,
            norm_repairs: out[7],
        }
    }

    fn output(&self) -> TextOutput {
        TextOutput {
            token_id: 0,
            logits: vec![0.0; self.model.vocab_size],
        }
    }

    fn check_ids(&self, ids: &[u32], consumed: usize) -> Result<(), TextError> {
        if ids.is_empty() {
            return Err(TextError::other(
                "text input must contain at least one token".into(),
            ));
        }
        if ids.len() > self.context_len - consumed {
            return Err(TextError::context_limit(format!(
                "text input exceeds session context length {}",
                self.context_len
            )));
        }
        if let Some(id) = ids.iter().find(|&&id| id as usize >= self.model.vocab_size) {
            return Err(TextError::other(format!(
                "token ID {id} exceeds checkpoint vocabulary"
            )));
        }
        Ok(())
    }

    fn forward(
        &mut self,
        token_ids: &[u32],
        positions: &[[i32; 3]],
        spans: &[NativeSpan],
        mode: ForwardMode,
        output: Readout<'_>,
    ) -> Result<(), TextError> {
        self.forward_observed(token_ids, positions, spans, mode, output, None, false)
    }

    fn forward_observed(
        &mut self,
        token_ids: &[u32],
        positions: &[[i32; 3]],
        spans: &[NativeSpan],
        mode: ForwardMode,
        output: Readout<'_>,
        health: Option<&mut VfHealth>,
        sampled: bool,
    ) -> Result<(), TextError> {
        let decoding = matches!(mode, ForwardMode::Decode);
        // Prefill drops decode-only knobs. Decode applies the current width to the stored plan.
        let plan = if decoding {
            single_decode_plan(self.plain_decode_plan(), self.guard_nax_width, sampled)
        } else {
            self.plan.for_prefill()
        }
        .bits();
        let health = health.map_or(std::ptr::null_mut(), |record| record as *mut VfHealth);
        let (logits, count, token): (*mut f32, usize, *mut u32) = match output {
            Readout::None => (std::ptr::null_mut(), 0, std::ptr::null_mut()),
            Readout::Logits(out) => (out.logits.as_mut_ptr(), out.logits.len(), &mut out.token_id),
            Readout::Token(token) => (std::ptr::null_mut(), self.model.vocab_size, token),
        };
        if matches!(mode, ForwardMode::Decode) && let Some(schedule) = self.glm_decode_schedule {
            return native_call(|err, cap| unsafe {
                vf_glm_decode_p(
                    self.native.as_ptr(),
                    token_ids[0],
                    logits,
                    count,
                    token,
                    schedule,
                    crate::glm53::decode_async_interval(),
                    plan,
                    health,
                    err,
                    cap,
                )
            });
        }
        let (ids, rows, span_ptr, span_count) =
            (token_ids.as_ptr(), token_ids.len(), spans.as_ptr(), spans.len());
        let positions = positions.as_ptr().cast();
        let session = self.native.as_ptr();
        let engram = self.model.deepseek_engram.as_deref();
        let _decode = engram.filter(|_| decoding).map(DeepSeekEngram::begin_decode);
        let result = native_call(|err, cap| unsafe {
            match mode {
                ForwardMode::GroupedPrefill => vf_flash_text_prefill_grouped_p(
                    session, ids, positions, rows, span_ptr, span_count, logits, count, token,
                    plan, health, err, cap,
                ),
                ForwardMode::Decode
                    if matches!(self.model.kind, ModelKind::Qwen27 | ModelKind::DeepSeek41 | ModelKind::Bailing | ModelKind::Inkling2 | ModelKind::Ernie55 | ModelKind::NemoChonk)
                        || self.model.is_flash_next() =>
                {
                    vf_text_decode_p(
                        session, ids, positions, rows, span_ptr, span_count, logits, count, token,
                        plan, health, err, cap,
                    )
                }
                _ => vf_text_forward_p(
                    session, ids, positions, rows, span_ptr, span_count, logits, count, token,
                    plan, u32::from(decoding), health, err, cap,
                ),
            }
        });
        if !decoding && result.is_err() && let Some(engram) = engram {
            engram.cancel();
        }
        result
    }
}

impl<'a> TextSession<'a> {
    /// The model this session belongs to.
    pub fn model(&self) -> &'a TextModel {
        self.model
    }

    /// Build the disk KV snapshot [`Domain`](crate::session_cache::Domain) for this session from
    /// the source checkpoint digest and the owning model's effective post-load weight identity.
    pub fn session_cache_domain(&self, source_weights: [u8; 32]) -> crate::session_cache::Domain {
        self.model.session_cache_domain(source_weights, self)
    }

    /// Return aggregate QSA page-pool telemetry for this session.
    pub fn qsa_paged_stats(&self) -> QsaPagedStats {
        let mut stats = QsaPagedStats::default();
        // SAFETY: `self.native` is a live session handle and `stats` is valid for writes.
        unsafe { vf_text_session_qsa_paged_stats(self.native.as_ptr(), &mut stats) };
        stats
    }

    /// True when this session has active QSA page pools backed by disk leases.
    pub fn has_qsa_paging(&self) -> bool {
        self.qsa_paging.is_some()
    }

    /// Number of 256-token blocks already promoted to disk cold storage for this session.
    pub fn qsa_promoted_blocks(&self) -> usize {
        self.qsa_paging.as_ref().map_or(0, |paging| paging.promoted_blocks)
    }

    pub(crate) fn enable_qsa_paging(
        &mut self,
        physical_pages: usize,
        context: PagedFaultContext,
    ) -> Result<(), TextError> {
        let pages = i32::try_from(physical_pages)
            .ok()
            .filter(|&p| p > 0)
            .ok_or_else(|| TextError::other("invalid QSA paging pool size".into()))?;
        let cloned = context.clone();
        native_call(|err, cap| unsafe {
            vf_text_session_enable_qsa_paging(
                self.native.as_ptr(),
                pages,
                Some(fault_snapshot_cells as SnapshotFault),
                Box::into_raw(Box::new(context)).cast(),
                Some(drop_snapshot_context as unsafe extern "C" fn(*mut c_void)),
                err,
                cap,
            )
        })?;
        self.qsa_paging = Some(LiveQsaPaging {
            context: cloned,
            promoted_blocks: 0,
        });
        Ok(())
    }

    /// Enable live QSA on-disk paging for a cold prefill using an exact admission-bound page
    /// pool size. Skips live memory pressure re-checks and returns an error if paging cannot
    /// activate.
    pub fn enable_live_qsa_paging_exact(
        &mut self,
        scope: &CacheScope,
        pages: usize,
    ) -> Result<(), TextError> {
        let layers = self.model.qsa_layer_count();
        if layers == 0 {
            return Err(TextError::other(
                "model does not support live QSA paging".into(),
            ));
        }
        if !scope.can_persist_cold_blocks() {
            return Err(TextError::other(
                "context scope cannot persist cold QSA blocks".into(),
            ));
        }
        self.enable_qsa_paging(pages, PagedFaultContext::new_live(scope.clone(), layers))?;
        if self.qsa_paged_stats().paged_layers == 0 {
            self.qsa_paging = None;
            return Err(TextError::other(
                "live QSA paging did not activate on session".into(),
            ));
        }
        Ok(())
    }

    /// Enable live QSA on-disk paging for a cold prefill when the scope persists cold blocks
    /// and the memory policy selects paged prefill.
    pub fn maybe_enable_live_qsa_paging(
        &mut self,
        scope: &CacheScope,
        prompt_tokens: usize,
    ) -> Result<bool, TextError> {
        let layers = self.model.qsa_layer_count();
        if layers == 0 || !scope.can_persist_cold_blocks() || self.qsa_paging.is_some() {
            return Ok(false);
        }
        let projected_cold_kv_bytes = qsa_projected_cold_kv_bytes(layers as u64, prompt_tokens);
        if !scope.should_use_paged_prefill(projected_cold_kv_bytes) {
            return Ok(false);
        }
        let chunk_rows = self.next_prefill_chunk_tokens().unwrap_or(4096);
        let pages = qsa_live_prefill_pool_pages(layers as u64, chunk_rows);
        self.enable_qsa_paging(pages, PagedFaultContext::new_live(scope.clone(), layers))?;
        Ok(true)
    }

    /// Flush queued disk blocks, append their durable leases, and promote dirty QSA pages to cold.
    /// Returns `Ok(false)` without mutating state if leasing fails or an active savepoint blocks it.
    pub fn promote_qsa_cold(
        &mut self,
        scope: &CacheScope,
        at: usize,
        keys: &[BlockKey],
    ) -> Result<bool, TextError> {
        if !at.is_multiple_of(SNAPSHOT_BLOCK) || at == 0 {
            return Ok(false);
        }
        let target_blocks = at / SNAPSHOT_BLOCK;
        let Some(promoted_blocks) = self.qsa_paging.as_ref().map(|p| p.promoted_blocks) else {
            return Ok(false);
        };
        if target_blocks <= promoted_blocks || keys.len() != target_blocks - promoted_blocks {
            return Ok(false);
        }
        if self.savepoints.iter().any(|sp| at > sp.consumed) {
            return Ok(false);
        }
        let Some(new_leases) = scope.flush_and_lease_blocks(keys) else {
            return Ok(false);
        };
        if new_leases.is_empty() || new_leases.len() > keys.len() {
            return Ok(false);
        }
        let next_promoted = promoted_blocks + new_leases.len();
        let promote_tokens = next_promoted * SNAPSHOT_BLOCK;
        if self.savepoints.iter().any(|sp| promote_tokens > sp.consumed) {
            return Ok(false);
        }
        let Some(paging) = self.qsa_paging.as_ref() else {
            return Ok(false);
        };
        if !paging.context.append_leases(promoted_blocks, new_leases) {
            return Ok(false);
        }
        let promoted = native_call(|err, cap| unsafe {
            vf_text_session_qsa_promote_cold(self.native.as_ptr(), promote_tokens as u64, err, cap)
        });
        match promoted {
            Ok(()) => {
                if let Some(paging) = self.qsa_paging.as_mut() {
                    paging.promoted_blocks = next_promoted;
                }
                Ok(true)
            }
            Err(_) => {
                if let Some(paging) = self.qsa_paging.as_ref() {
                    paging.context.truncate_leases(promoted_blocks);
                }
                Ok(false)
            }
        }
    }
}

impl Drop for TextSession<'_> {
    fn drop(&mut self) {
        if self.pending_prefill.is_some() && let Some(engram) = &self.model.deepseek_engram {
            engram.cancel();
        }
        unsafe { vf_text_session_free(self.native.as_ptr()) }
    }
}

#[repr(C)]
struct NativeSpan {
    embedding: *const c_void,
    offset: usize,
    first_row: usize,
    rows: usize,
}

impl NativeSpan {
    fn intersect(&self, start: usize, end: usize) -> Option<Self> {
        let lo = self.offset.max(start);
        let hi = (self.offset + self.rows).min(end);
        (lo < hi).then(|| Self {
            embedding: self.embedding,
            offset: lo - start,
            first_row: self.first_row + (lo - self.offset),
            rows: hi - lo,
        })
    }
}

fn prompt_positions(
    len: usize,
    spans: &[VisionSpan<'_>],
    merge: usize,
    uses_mrope: bool,
) -> Result<(Vec<[i32; 3]>, i32, Vec<NativeSpan>), TextError> {
    let mut positions = Vec::with_capacity(len);
    let mut native = Vec::with_capacity(spans.len());
    let mut next = 0;
    for span in spans {
        let [t, h, w] = span.embedding.grid_thw();
        let rows = span.embedding.rows();
        if t != 1 || h == 0 || w == 0 || rows == 0 {
            return Err(TextError::other("invalid merged vision grid".into()));
        }
        if uses_mrope {
            if h % merge != 0 || w % merge != 0 || (h / merge).checked_mul(w / merge) != Some(rows) {
                return Err(TextError::other("invalid merged vision grid".into()));
            }
        }
        if span.offset < positions.len()
            || span.offset.checked_add(rows).is_none_or(|end| end > len)
        {
            return Err(TextError::other(
                "vision spans must be ordered, disjoint and inside the prompt".into(),
            ));
        }
        while positions.len() < span.offset {
            positions.push([next; 3]);
            next += 1;
        }
        if uses_mrope {
            let (mh, mw) = (h / merge, w / merge);
            for y in 0..mh as i32 {
                for x in 0..mw as i32 {
                    positions.push([next, next + y, next + x]);
                }
            }
            next += mh.max(mw) as i32;
        } else {
            for _ in 0..rows {
                positions.push([next; 3]);
                next += 1;
            }
        }
        native.push(NativeSpan {
            embedding: span.embedding.as_raw(),
            offset: span.offset,
            first_row: 0,
            rows,
        });
    }
    while positions.len() < len {
        positions.push([next; 3]);
        next += 1;
    }
    Ok((positions, next, native))
}

fn prompt_positions_owned(
    len: usize,
    spans: &[OwnedVisionSpan],
    merge: usize,
    uses_mrope: bool,
) -> Result<(Vec<[i32; 3]>, i32, Vec<NativeSpan>), TextError> {
    let mut positions = Vec::with_capacity(len);
    let mut native = Vec::with_capacity(spans.len());
    let mut next = 0;
    for span in spans {
        let [t, h, w] = span.grid_thw;
        let [emb_t, emb_h, emb_w] = span.embedding.grid_thw();
        let rows = span.rows;
        if t != 1 || emb_t == 0 || h == 0 || w == 0 || rows == 0 || h != emb_h || w != emb_w {
            return Err(TextError::other("invalid merged vision grid".into()));
        }
        if uses_mrope {
            if h % merge != 0 || w % merge != 0 || (h / merge).checked_mul(w / merge) != Some(rows) {
                return Err(TextError::other("invalid merged vision grid".into()));
            }
        }
        if span.first_row.checked_add(rows).is_none_or(|end| end > span.embedding.rows())
            || span.offset < positions.len()
            || span.offset.checked_add(rows).is_none_or(|end| end > len)
        {
            return Err(TextError::other(
                "vision spans must be ordered, disjoint and inside the prompt".into(),
            ));
        }
        while positions.len() < span.offset {
            positions.push([next; 3]);
            next += 1;
        }
        if uses_mrope {
            let (mh, mw) = (h / merge, w / merge);
            for y in 0..mh as i32 {
                for x in 0..mw as i32 {
                    positions.push([next, next + y, next + x]);
                }
            }
            next += mh.max(mw) as i32;
        } else {
            for _ in 0..rows {
                positions.push([next; 3]);
                next += 1;
            }
        }
        native.push(NativeSpan {
            embedding: span.embedding.as_raw(),
            offset: span.offset,
            first_row: span.first_row,
            rows,
        });
    }
    while positions.len() < len {
        positions.push([next; 3]);
        next += 1;
    }
    Ok((positions, next, native))
}

#[derive(Deserialize)]
struct Config {
    model_type: String,
    text_config: TextConfig,
    vision_config: Option<VisionConfig>,
    eos_token_id: Option<EosIds>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ModelFamily {
    FlashNext,
    Qwen4Moe35B,
    Dense27B,
}

impl ModelFamily {
    fn kind(self) -> ModelKind {
        match self {
            Self::FlashNext => ModelKind::FlashNext,
            Self::Qwen4Moe35B => ModelKind::Qwen4Moe35B,
            Self::Dense27B => ModelKind::Qwen27,
        }
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum EosIds {
    Single(u32),
    Multiple(Vec<u32>),
}

impl EosIds {
    fn as_slice(&self) -> &[u32] {
        match self {
            Self::Single(id) => std::slice::from_ref(id),
            Self::Multiple(ids) => ids,
        }
    }
}

#[derive(Deserialize)]
struct TextConfig {
    model_type: String,
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    linear_num_key_heads: usize,
    linear_num_value_heads: usize,
    linear_key_head_dim: usize,
    linear_value_head_dim: usize,
    linear_conv_kernel_dim: usize,
    #[serde(default = "default_norm_topk_prob")]
    norm_topk_prob: bool,
    vocab_size: usize,
    eos_token_id: Option<EosIds>,
    max_position_embeddings: usize,
    layer_types: Vec<String>,
    rms_norm_eps: f64,
    tie_word_embeddings: bool,
    rope_parameters: Rope,
    intermediate_size: Option<usize>,
    full_attention_interval: Option<usize>,
    attn_output_gate: Option<bool>,
    output_gate_type: Option<String>,
    #[serde(flatten)]
    flash: FlashConfig,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct FlashConfig {
    hc_count: usize,
    hc_lowrank: usize,
    num_experts: usize,
    num_experts_per_tok: usize,
    moe_intermediate_size: Option<usize>,
    shared_expert_intermediate_size: Option<usize>,
    ple_layer_ids: Vec<usize>,
    ngram_size: usize,
    heads_per_ngram: usize,
    ngram_vocab_size_base: usize,
    ple_embed_dim: usize,
    ple_conv_kernel_size: usize,
    split_ngram_parts: usize,
    make_ngram_vocab_size_divisible_by: usize,
    indexer_budget: usize,
    indexer_compress_ratio: usize,
    indexer_head_dim: usize,
    indexer_kv_heads: usize,
    indexer_n_heads: usize,
    /// Head MoE geometry; the head falls back to the trunk's experts and top-k.
    mtp_num_experts: Option<usize>,
    mtp_num_experts_per_tok: Option<usize>,
}

impl FlashConfig {
    fn ple_head_width(&self) -> usize {
        self.ple_embed_dim.checked_div(self.heads_per_ngram).unwrap_or(0) / 2
    }
}

fn default_norm_topk_prob() -> bool {
    true
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Rope {
    rope_theta: f64,
    partial_rotary_factor: f64,
    mrope_interleaved: bool,
    mrope_section: [usize; 3],
    #[serde(rename = "type")]
    kind: Option<String>,
    rope_type: Option<String>,
    factor: Option<f64>,
    original_max_position_embeddings: Option<usize>,
}

impl Rope {
    fn kind(&self) -> Option<&str> {
        self.kind.as_deref().or(self.rope_type.as_deref())
    }

    fn yarn_4x(&self, context: usize) -> bool {
        context == 1_000_000 || self.kind() == Some("yarn")
    }

    fn supports_gguf_context(&self, context: usize) -> bool {
        match self.kind() {
            None | Some("default") => context > 0 && self.factor.is_none() && self.original_max_position_embeddings.is_none(),
            _ => self.supports_context(context),
        }
    }

    fn supports_context(&self, context: usize) -> bool {
        if self
            .kind
            .as_deref()
            .zip(self.rope_type.as_deref())
            .is_some_and(|(kind, rope_type)| kind != rope_type)
        {
            return false;
        }
        match self.kind() {
            None | Some("default") => {
                matches!(context, 262_144 | 1_000_000 | 1_048_576)
                    && self.factor.is_none() && self.original_max_position_embeddings.is_none()
            }
            Some("yarn") => {
                self.factor == Some(4.0) && self.original_max_position_embeddings == Some(262_144)
            }
            _ => false,
        }
    }
}

#[derive(Deserialize)]
struct VisionConfig {
    spatial_merge_size: usize,
}

impl Config {
    fn family(&self) -> Result<ModelFamily, TextError> {
        match (
            self.model_type.as_str(),
            self.text_config.model_type.as_str(),
        ) {
            ("qwen4_exp", "qwen4_exp_text") => Ok(ModelFamily::FlashNext),
            ("qwen4_moe", "qwen4_moe_text") => Ok(ModelFamily::Qwen4Moe35B),
            ("qwen3_5", "qwen3_5_text") => Ok(ModelFamily::Dense27B),
            (_, actual) => Err(TextError::other(format!("unsupported text architecture {actual}"))),
        }
    }

    fn primary_eos(&self) -> Result<u32, TextError> {
        let text = self.text_config.eos_token_id.as_ref().map_or(&[][..], EosIds::as_slice);
        let root = self.eos_token_id.as_ref().map_or(&[][..], EosIds::as_slice);
        if text.iter().chain(root).any(|&id| id as usize >= self.text_config.vocab_size) {
            return Err(TextError::other("checkpoint EOS token is outside the vocabulary".into()));
        }
        text.first()
            .or_else(|| root.first())
            .copied()
            .ok_or_else(|| TextError::other("checkpoint has no EOS token ID".into()))
    }

    fn layer_plan(&self, family: ModelFamily) -> Result<Vec<u8>, TextError> {
        self.checked_layer_plan(family, false)
    }

    fn gguf_layer_plan(&self, family: ModelFamily) -> Result<Vec<u8>, TextError> {
        self.checked_layer_plan(family, true)
    }

    fn checked_layer_plan(&self, family: ModelFamily, gguf: bool) -> Result<Vec<u8>, TextError> {
        let cfg = &self.text_config;
        let rope = &cfg.rope_parameters;
        let flash = &cfg.flash;
        let a3b = family == ModelFamily::Qwen4Moe35B;
        let name = match family {
            ModelFamily::FlashNext => "Flash-Next",
            ModelFamily::Qwen4Moe35B => "Qwen4-35B-A3B",
            ModelFamily::Dense27B => "Qwen3.8-27B",
        };
        let fail = |field: &str, got: &dyn fmt::Display, expected: &dyn fmt::Display| -> TextError {
            TextError::other(format!(
                "unsupported {name} checkpoint geometry: {field} is {got}, expected {expected}"
            ))
        };
        for (field, got, expected) in [
            ("num_attention_heads", cfg.num_attention_heads, if a3b { 16 } else { 24 }),
            ("head_dim", cfg.head_dim, 256),
            ("linear_num_key_heads", cfg.linear_num_key_heads, 16),
            ("linear_num_value_heads", cfg.linear_num_value_heads, if a3b { 32 } else { 48 }),
            ("linear_key_head_dim", cfg.linear_key_head_dim, 128),
            ("linear_value_head_dim", cfg.linear_value_head_dim, 128),
            ("linear_conv_kernel_dim", cfg.linear_conv_kernel_dim, 4),
            ("vocab_size", cfg.vocab_size, 248320),
        ] {
            if got != expected {
                return Err(fail(field, &got, &expected));
            }
        }
        if cfg.layer_types.len() != cfg.num_hidden_layers {
            return Err(fail("layer_types.len()", &cfg.layer_types.len(), &cfg.num_hidden_layers));
        }
        if cfg.rms_norm_eps != 1e-6 {
            return Err(fail("rms_norm_eps", &cfg.rms_norm_eps, &1e-6));
        }
        if !gguf && cfg.tie_word_embeddings {
            return Err(fail("tie_word_embeddings", &cfg.tie_word_embeddings, &false));
        }
        if rope.rope_theta != 1e7 {
            return Err(fail("rope_parameters.rope_theta", &rope.rope_theta, &1e7));
        }
        if rope.partial_rotary_factor != 0.25 {
            return Err(fail("rope_parameters.partial_rotary_factor", &rope.partial_rotary_factor, &0.25));
        }
        if !rope.mrope_interleaved {
            return Err(fail("rope_parameters.mrope_interleaved", &rope.mrope_interleaved, &true));
        }
        if rope.mrope_section != [11, 11, 10] {
            return Err(fail(
                "rope_parameters.mrope_section",
                &format_args!("{:?}", rope.mrope_section),
                &"[11, 11, 10]",
            ));
        }
        if let Some(vision) = self.vision_config.as_ref()
            && vision.spatial_merge_size != 2
        {
            return Err(fail("vision_config.spatial_merge_size", &vision.spatial_merge_size, &2));
        }
        let context_ok = if gguf {
            rope.supports_gguf_context(cfg.max_position_embeddings)
        } else {
            rope.supports_context(cfg.max_position_embeddings)
        };
        if !context_ok {
            if let (Some(kind), Some(rope_type)) = (rope.kind.as_deref(), rope.rope_type.as_deref())
                && kind != rope_type
            {
                return Err(fail("rope_parameters.type", &kind, &rope_type));
            }
            match rope.kind() {
                None | Some("default") => {
                    if gguf && cfg.max_position_embeddings == 0 {
                        return Err(fail("max_position_embeddings", &cfg.max_position_embeddings, &"> 0"));
                    }
                    if !gguf && !matches!(cfg.max_position_embeddings, 262_144 | 1_000_000 | 1_048_576) {
                        return Err(fail(
                            "max_position_embeddings",
                            &cfg.max_position_embeddings,
                            &"262144, 1000000 or 1048576",
                        ));
                    }
                    if let Some(factor) = rope.factor {
                        return Err(fail("rope_parameters.factor", &factor, &"none"));
                    }
                    if let Some(orig) = rope.original_max_position_embeddings {
                        return Err(fail(
                            "rope_parameters.original_max_position_embeddings",
                            &orig,
                            &"none",
                        ));
                    }
                }
                Some("yarn") => {
                    if rope.factor != Some(4.0) {
                        return Err(fail(
                            "rope_parameters.factor",
                            &format_args!("{:?}", rope.factor),
                            &"Some(4.0)",
                        ));
                    }
                    return Err(fail(
                        "rope_parameters.original_max_position_embeddings",
                        &format_args!("{:?}", rope.original_max_position_embeddings),
                        &"Some(262144)",
                    ));
                }
                Some(other) => {
                    return Err(fail("rope_parameters.rope_type", &other, &"default or yarn"));
                }
            }
        }
        match family {
            ModelFamily::FlashNext | ModelFamily::Qwen4Moe35B => {
                for (field, got, expected) in [
                    ("hidden_size", cfg.hidden_size, if a3b { 2048 } else { 2560 }),
                    ("num_hidden_layers", cfg.num_hidden_layers, if a3b { 40 } else { 48 }),
                    ("num_key_value_heads", cfg.num_key_value_heads, 2),
                    ("hc_count", flash.hc_count, 4),
                    ("hc_lowrank", flash.hc_lowrank, if a3b { 256 } else { 320 }),
                    ("num_experts", flash.num_experts, if a3b { 256 } else { 512 }),
                    ("ngram_size", flash.ngram_size, 3),
                    ("heads_per_ngram", flash.heads_per_ngram, 8),
                    ("ngram_vocab_size_base", flash.ngram_vocab_size_base, if a3b { 10_000_000 } else { 20_000_000 }),
                    ("ple_embed_dim", flash.ple_embed_dim, cfg.hidden_size),
                    ("ple_conv_kernel_size", flash.ple_conv_kernel_size, 4),
                    ("split_ngram_parts", flash.split_ngram_parts, 128),
                    ("make_ngram_vocab_size_divisible_by", flash.make_ngram_vocab_size_divisible_by, if a3b { 512 } else { 128 }),
                    ("indexer_budget", flash.indexer_budget, 2048),
                    ("indexer_compress_ratio", flash.indexer_compress_ratio, 4),
                    ("indexer_head_dim", flash.indexer_head_dim, 128),
                    ("indexer_kv_heads", flash.indexer_kv_heads, 1),
                    ("indexer_n_heads", flash.indexer_n_heads, 4),
                ] {
                    if got != expected {
                        return Err(fail(field, &got, &expected));
                    }
                }
                if flash.ple_layer_ids != [2] {
                    return Err(fail("ple_layer_ids", &format_args!("{:?}", flash.ple_layer_ids), &"[2]"));
                }
                if a3b {
                    if flash.num_experts_per_tok != 8 {
                        return Err(fail("num_experts_per_tok", &flash.num_experts_per_tok, &8));
                    }
                    if flash.moe_intermediate_size != Some(512) {
                        return Err(fail(
                            "moe_intermediate_size",
                            &format_args!("{:?}", flash.moe_intermediate_size),
                            &"Some(512)",
                        ));
                    }
                    if flash.shared_expert_intermediate_size != Some(512) {
                        return Err(fail(
                            "shared_expert_intermediate_size",
                            &format_args!("{:?}", flash.shared_expert_intermediate_size),
                            &"Some(512)",
                        ));
                    }
                } else {
                    if !matches!(flash.num_experts_per_tok, 5 | 10) {
                        return Err(fail("num_experts_per_tok", &flash.num_experts_per_tok, &"5 or 10"));
                    }
                    let moe_inter = flash.moe_intermediate_size.unwrap_or(640);
                    if moe_inter != 640 {
                        return Err(fail("moe_intermediate_size", &moe_inter, &640));
                    }
                    let shared_inter = flash.shared_expert_intermediate_size.unwrap_or(640);
                    if !(1..=i32::MAX as usize).contains(&shared_inter) {
                        return Err(fail(
                            "shared_expert_intermediate_size",
                            &shared_inter,
                            &format_args!("1..={}", i32::MAX),
                        ));
                    }
                    if !gguf && cfg.max_position_embeddings == 1_048_576 {
                        return Err(fail(
                            "max_position_embeddings",
                            &cfg.max_position_embeddings,
                            &"262144 or 1000000",
                        ));
                    }
                }
            }
            ModelFamily::Dense27B => {
                for (field, got, expected) in [
                    ("hidden_size", cfg.hidden_size, 5120),
                    ("num_hidden_layers", cfg.num_hidden_layers, 64),
                    ("num_key_value_heads", cfg.num_key_value_heads, 4),
                ] {
                    if got != expected {
                        return Err(fail(field, &got, &expected));
                    }
                }
                if cfg.intermediate_size != Some(17408) {
                    return Err(fail(
                        "intermediate_size",
                        &format_args!("{:?}", cfg.intermediate_size),
                        &"Some(17408)",
                    ));
                }
                if cfg.full_attention_interval != Some(4) {
                    return Err(fail(
                        "full_attention_interval",
                        &format_args!("{:?}", cfg.full_attention_interval),
                        &"Some(4)",
                    ));
                }
                if cfg.attn_output_gate != Some(true) {
                    return Err(fail(
                        "attn_output_gate",
                        &format_args!("{:?}", cfg.attn_output_gate),
                        &"Some(true)",
                    ));
                }
                if cfg.output_gate_type.as_deref() != Some("swish") {
                    return Err(fail(
                        "output_gate_type",
                        &format_args!("{:?}", cfg.output_gate_type),
                        &"Some(\"swish\")",
                    ));
                }
                for (index, layer) in cfg.layer_types.iter().enumerate() {
                    let expected = if (index + 1) % 4 == 0 {
                        "full_attention"
                    } else {
                        "linear_attention"
                    };
                    if layer != expected {
                        return Err(fail(&format!("layer_types[{index}]"), layer, &expected));
                    }
                }
            }
        }
        cfg.layer_types
            .iter()
            .enumerate()
            .map(|(index, layer)| {
                let attention = match layer.as_str() {
                    "full_attention" => 0,
                    "linear_attention" => 1,
                    other => return Err(TextError::other(format!("unsupported attention type {other}"))),
                };
                let has_ple =
                    family != ModelFamily::Dense27B && flash.ple_layer_ids.contains(&(index + 1));
                Ok(attention | (u8::from(has_ple) << 1))
            })
            .collect()
    }
}

#[derive(Deserialize, Default)]
struct IndexMetadata {
    #[serde(default)]
    conversion_target: Option<String>,
}

#[derive(Deserialize)]
struct Index {
    #[serde(default)]
    metadata: Option<Box<IndexMetadata>>,
    weight_map: BTreeMap<String, String>,
}

type IndexedShards = (Option<Box<IndexMetadata>>, Vec<(PathBuf, Vec<String>)>);

/// The tensors of a single-file checkpoint that the model loads, as the native loader picks
/// them when it reads the whole file.
fn single_shard_names<'a>(names: impl Iterator<Item = &'a String>, accepts: &dyn Fn(&str) -> bool) -> Vec<String> {
    names.filter(|name| accepts(name) && *name != "language_model.lm_head").cloned().collect()
}

fn remove_corrupt_gguf_cache(full_cache: &Path, path: &Path, pin: &PinnedShard) -> Result<bool, TextError> {
    let _lock = gguf::lock_cache_key(full_cache).map_err(|err| file_error(full_cache, err))?;
    let replaced = gguf_cache_replaced(path, pin)?;
    if !replaced {
        let _ = fs::remove_file(path);
    }
    Ok(replaced)
}

fn gguf_cache_replaced(path: &Path, pin: &PinnedShard) -> Result<bool, TextError> {
    use std::os::unix::fs::MetadataExt;
    match fs::metadata(path) {
        Ok(meta) => Ok(meta.dev() != pin.identity.dev || meta.ino() != pin.identity.ino),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(true),
        Err(err) => Err(file_error(path, err)),
    }
}

fn packed_head_env_enabled() -> bool {
    // The generic control keeps text heads dense. The DeepSeek control disables both routes.
    env::var_os("VESPERFORGE_PACKED_HEAD").is_none_or(|v| v != "0")
        && env::var_os("VESPERFORGE_DSV41_PACKED_HEAD").is_none_or(|v| v != "0")
}

pub(crate) fn packed_head_geometry(rows: i32, cols: i32) -> bool {
    rows >= 32 && rows % 32 == 0 && cols >= 128 && cols % 128 == 0
        && cols <= u16::MAX as i32 && rows as u64 * cols as u64 <= u32::MAX as u64
}

fn is_head_companion(suffix: &str) -> bool {
    matches!(suffix, ".scales" | ".biases" | ".fast.weight" | ".tq_words" | ".oqh_signs")
}

/// The names under which the model reads `names` (rotated groups lose their `oqh_` prefix).
/// GLM names then take the canonical layout ([`TextModel::model_key`]).
fn loaded_names<'a>(names: impl Iterator<Item = &'a String>) -> Vec<String> {
    names.map(|name| oqh::model_name(name).unwrap_or_else(|| name.clone())).collect()
}

/// The quantization layouts of stored module names under the names the model reads.
fn model_layouts(
    layouts: BTreeMap<String, QuantSpec>,
    glm: bool,
) -> Result<BTreeMap<String, QuantSpec>, TextError> {
    if !glm {
        return Ok(layouts);
    }
    let mut renamed = BTreeMap::new();
    for (prefix, spec) in layouts {
        let key = crate::glm53::model_name(&prefix).unwrap_or_else(|| prefix.clone());
        if renamed.insert(key.clone(), spec).is_some() {
            return Err(TextError::other(format!("two quantized modules load as {key}")));
        }
    }
    Ok(renamed)
}

/// Check the rotation tensors among the accepted `shards`, read and pack the signs of each
/// rotated projection that loads, and drop the signs from the tensors the model loads.
fn take_oqh_masks(
    quant: &Quantization,
    shards: &mut [(PathBuf, Vec<String>)],
    accepts: &dyn Fn(&str) -> bool,
    heads: &[&str],
    pinned: impl Fn(&Path) -> std::io::Result<PinnedShard>,
) -> Result<Vec<oqh::Mask>, TextError> {
    if matches!(&quant.oqh, Some(crate::quant_config::OqhConfig::V2 { .. })) {
        return Err(TextError::other("trellis projections need a DeepSeek checkpoint".into()));
    }
    oqh::check_names(
        quant.oqh.as_ref(),
        shards.iter().flat_map(|(_, names)| names).map(String::as_str),
        accepts,
        heads,
    )
    .map_err(TextError::other)?;
    let Some(crate::quant_config::OqhConfig::V1 { tensors }) = &quant.oqh else {
        return Ok(Vec::new());
    };
    let mut headers = BTreeMap::new();
    let mut tensor = |name: &str| -> Result<(PinnedShard, crate::moss_lora::SafetensorsTensorMeta), TextError> {
        let shard = shards
            .iter()
            .position(|(_, names)| names.iter().any(|candidate| candidate == name))
            .ok_or_else(|| TextError::other(format!("missing tensor {name}")))?;
        let path = &shards[shard].0;
        let file = pinned(path).map_err(|err| file_error(path, err))?;
        if !headers.contains_key(&shard) {
            let header = crate::moss_lora::SafetensorsHeader::read_from_fd(&file.file, path)
                .map_err(|err| file_error(path, err))?;
            headers.insert(shard, header);
        }
        let meta = headers[&shard].tensors.get(name).cloned()
            .ok_or_else(|| file_error(path, format!("missing tensor {name}")))?;
        Ok((file, meta))
    };
    let mut masks = Vec::new();
    for (prefix, spec) in tensors {
        if !oqh::loads(prefix, ".weight", accepts, heads).map_err(TextError::other)? {
            continue;
        }
        let (_, weight) = tensor(&format!("{prefix}.weight"))?;
        let cols = oqh::input_width(prefix, *spec, &weight.raw_dtype, &weight.shape).map_err(TextError::other)?;
        let (file, signs) = tensor(&format!("{prefix}.oqh_signs"))?;
        let mut bytes = vec![0; (signs.file_offset_end - signs.file_offset_start) as usize];
        crate::weight_digest::read_exact_aligned_at(&file.file, signs.file_offset_start, &mut bytes)
            .map_err(|err| TextError::other(format!("{prefix}.oqh_signs: {err}")))?;
        masks.push(
            oqh::pack_signs(prefix, *spec, cols, &signs.raw_dtype, &signs.shape, &bytes)
                .map_err(TextError::other)?,
        );
    }
    for (_, names) in shards.iter_mut() {
        names.retain(|name| !oqh::is_signs(name));
    }
    Ok(masks)
}

/// Read the shard index of the checkpoint in `path` from its bytes `index`.
fn read_text_checkpoint_index(
    path: &Path,
    index: Option<&[u8]>,
    accepts: &dyn Fn(&str) -> bool,
    needs_index: bool,
) -> Result<Option<IndexedShards>, TextError> {
    if let Some(index) = index {
        read_indexed_shards(path, index, accepts).map(Some)
    } else if needs_index {
        Err(TextError::other("GLM checkpoint requires a SafeTensors shard index".into()))
    } else {
        Ok(None)
    }
}

/// Sum the accepted tensor payloads of an unconverted SafeTensors checkpoint.
pub fn safetensors_checkpoint_bytes(
    path: &Path,
    raw: &serde_json::Value,
    accepts: &dyn Fn(&str) -> bool,
) -> Result<u64, TextError> {
    if crate::nemochonk_loader::NemoChonkParams::recognizes(raw)
        || crate::nemochonk_loader::is_nemochonk_dir(path)
    {
        return crate::nemochonk_loader::NemoChonkManifest::inspect(path)
            .map(|manifest| manifest.resident_weight_bytes())
            .map_err(|err| file_error(path, err));
    }
    if crate::ernie55_loader::Ernie55Config::recognizes(raw) {
        crate::ernie55_loader::Ernie55Manifest::inspect(path).map_err(|err| file_error(path, err))?;
        return Ok(crate::load_policy::ernie55_weight_bytes(crate::load_policy::ernie55_mtp_enabled()));
    }
    if crate::inkling2_loader::Inkling2Config::recognizes(raw) {
        let manifest = crate::inkling2_loader::Inkling2Manifest::inspect(path).map_err(|err| file_error(path, err))?;
        return manifest.memory_budget(0, 1, manifest.has_mtp() && crate::load_policy::inkling2_mtp_enabled(),
            crate::inkling2_loader::Inkling2Scratch::default())
            .map(|budget| budget.resident_bytes).map_err(|err| file_error(path, err));
    }
    if crate::bailing_loader::BailingConfig::recognizes(raw) {
        return crate::bailing_loader::BailingManifest::inspect(path, crate::load_policy::bailing_mtp_enabled())
            .map(|manifest| manifest.resident_bytes())
            .map_err(|err| file_error(path, err));
    }
    if DeepSeek41Config::recognizes(raw) {
        return DeepSeek41Manifest::inspect(path, crate::load_policy::deepseek41_dspark_enabled_env())
            .map(|manifest| manifest.device_projection_bytes(false, false, 0))
            .map_err(|err| file_error(path, err));
    }
    let needs_index = raw.get("model_type").and_then(serde_json::Value::as_str) == Some("glm5_next");
    let index_path = path.join("model.safetensors.index.json");
    let index = match fs::read(&index_path) {
        Ok(bytes) => Some(bytes),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
        Err(err) => return Err(file_error(&index_path, err)),
    };
    match read_text_checkpoint_index(path, index.as_deref(), accepts, needs_index)? {
        Some((_, shards)) => accepted_checkpoint_bytes(&shards, PinnedShard::open, &mut 0),
        None => {
            let shard = path.join("model.safetensors");
            let file = fs::File::open(&shard).map_err(|err| file_error(&shard, err))?;
            shard_accepted_bytes(&file, &shard, &[], Some(accepts), &mut 0)
        }
    }
}

/// Read `model.safetensors.index.json` of `path` for planning, without a pinned checkpoint.
fn read_index_file(path: &Path, accepts: impl Fn(&str) -> bool) -> Result<IndexedShards, TextError> {
    let index_path = path.join("model.safetensors.index.json");
    let index = fs::read(&index_path).map_err(|err| file_error(&index_path, err))?;
    read_indexed_shards(path, &index, accepts)
}

fn read_indexed_shards(
    path: &Path,
    index: &[u8],
    accepts: impl Fn(&str) -> bool,
) -> Result<IndexedShards, TextError> {
    let index: Index = serde_json::from_slice(index)
        .map_err(|err| file_error(&path.join("model.safetensors.index.json"), err))?;
    let mut shards: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (name, shard) in index.weight_map {
        if accepts(&name) {
            shards.entry(shard).or_default().push(name);
        }
    }
    let shards = shards
        .into_iter()
        .map(|(filename, names)| Ok((path.join(checkpoint_shard(&filename)?), names)))
        .collect::<Result<Vec<_>, TextError>>()?;
    Ok((index.metadata, shards))
}

pub(crate) fn weight_stream_plan(
    path: &Path, load: load_policy::ModelLoad, target: quant_convert::Target, host: u64,
    gguf: Option<&gguf::Checkpoint>,
) -> Result<(u64, u64, StreamMode), TextError> {
    let mode = StreamMode::from_env();
    let opened = (gguf.is_none() && gguf::is_gguf(path))
        .then(|| gguf::Checkpoint::open(path))
        .transpose()?;
    if let Some(checkpoint) = gguf.or(opened.as_ref()) {
        let mtp = resolves_mtp(path, &checkpoint.config()?, load, Some(checkpoint));
        return Ok((
            checkpoint.resident_bytes_for(mtp)?,
            if mode == StreamMode::Never { 0 } else { checkpoint.streamable_table_bytes().resident },
            mode,
        ));
    }
    let raw: serde_json::Value = read_json(&path.join("config.json"))?;
    let mtp = resolves_mtp(path, &raw, load, None);
    let accepts = checkpoint_accepts(&raw, mtp);
    if let Some(total) = quant_convert::estimated_resident_bytes(path, &raw, &*accepts, target, host)
        .map_err(|err| file_error(path, err))?
    {
        // Direct conversion keeps its output resident. A converted cache can only stream
        // tables once the loader has inspected their output layout.
        return Ok((total, 0, mode));
    }
    let total = safetensors_checkpoint_bytes(path, &raw, &*accepts)?;
    Ok((total, streamable_table_bytes_with_mode(path, mode), mode))
}

fn record_ple_load(
    mode: StreamMode, repacked_bytes: u64, disk_bytes: u64, streamable: u64,
    total: u64, active: bool, encoding: &str,
) -> Option<PleTableMeta> {
    if disk_bytes == 0 {
        return None;
    }
    if !quant_convert::is_quiet() {
        let (decision, reason) = match (mode, active, streamable) {
            (StreamMode::Never, _, _) => ("resident", "mode never"),
            (_, _, 0) => ("resident", "streaming unsupported"),
            (StreamMode::Always, true, _) => ("streaming", "mode always"),
            (_, true, _) => ("streaming", "insufficient memory headroom"),
            _ => ("resident", "sufficient memory headroom"),
        };
        let gib = (1u64 << 30) as f64;
        eprintln!(
            "vesperforge: PLE {decision} ({reason}, {encoding}, table {:.2} GiB, backbone {:.2} GiB)",
            disk_bytes as f64 / gib,
            total.saturating_sub(repacked_bytes) as f64 / gib,
        );
    }
    Some(PleTableMeta { disk_bytes, repacked_bytes, streamable_repacked_bytes: streamable })
}

fn check_startup_weights(
    resident: u64, cache: u64, host: u64, limits: Option<[u64; 4]>, model_limit: Option<u64>,
) -> Result<(), TextError> {
    if let Some(limit) = model_limit && resident > limit {
        let gib = (1u64 << 30) as f64;
        return Err(TextError::wired_admission(format!(
            "The checkpoint needs {:.2} GiB of resident weights, exceeding the {:.2} GiB wired pool budget",
            resident as f64 / gib, limit as f64 / gib,
        )));
    }
    check_resident_fits_host(resident, host, limits)?;
    let available = limits.map(|sample| sample[1].saturating_sub(resident));
    check_stream_cache_fits_host(resident, cache, host, available)
}

fn check_standby_stream_cache_fits_host(
    resident: u64, evictable: u64, cache: u64, host: u64, available: Option<u64>,
) -> Result<(), TextError> {
    let evictable = evictable.min(resident);
    check_stream_cache_fits_host(
        resident - evictable, cache, host,
        available.map(|bytes| bytes.saturating_add(evictable)),
    )
}

fn check_stream_cache_fits_host(
    resident: u64, cache: u64, host: u64, available: Option<u64>,
) -> Result<(), TextError> {
    let hard_room = if host == 0 {
        u64::MAX
    } else {
        (host.saturating_mul(19) / 20).saturating_sub(resident)
    };
    let room = hard_room.min(available.unwrap_or(u64::MAX));
    if cache > room {
        let gib = (1u64 << 30) as f64;
        return Err(TextError::other(format!(
            "The stream cache needs {:.2} GiB with {:.2} GiB of resident weights, for a {:.2} GiB host peak. Only {:.2} GiB is available for the cache. Reduce VESPERFORGE_STREAM_CACHE_MIB or free host memory",
            cache as f64 / gib, resident as f64 / gib, resident.saturating_add(cache) as f64 / gib,
            room as f64 / gib,
        )));
    }
    Ok(())
}

fn check_resident_fits_host(
    expected: u64, host: u64, limits: Option<[u64; 4]>,
) -> Result<(), TextError> {
    let metal = limits.map_or(0, |sample| sample[0]);
    let host_cap = host.saturating_mul(19) / 20;
    let block_limit = if metal > 0 { host_cap.min(metal.saturating_mul(3) / 2) } else { host_cap };
    let gib = (1u64 << 30) as f64;
    if host > 0 && expected > block_limit {
        return Err(TextError::other(format!(
            "Checkpoint needs {:.2} GiB of resident weights, above the {:.2} GiB allocation limit. Use a checkpoint with streamable or smaller weights, enable streaming, or use a host with more memory",
            expected as f64 / gib, block_limit as f64 / gib,
        )));
    }
    if let Some([_, reclaimable, _, _]) = limits
        && expected > reclaimable && !quant_convert::is_quiet()
    {
        eprintln!(
            "vesperforge: warning: {:.2} GiB of resident weights exceed {:.2} GiB of reclaimable memory. The host may compress or swap memory",
            expected as f64 / gib, reclaimable as f64 / gib,
        );
    }
    Ok(())
}

const TEXT_EMBED_PREFIX: &str = "language_model.model.embed_tokens";

#[derive(Clone, Copy)]
struct TextEmbedSpec {
    prefix: &'static str,
    vocab_size: usize,
    hidden_size: usize,
    tie_word_embeddings: bool,
}

/// Bytes of checkpoint tables that may stream from disk instead of staying resident in RAM.
/// Used to bound pre-load startup admission without falsely rejecting streaming hosts.
pub fn streamable_table_bytes(path: &Path) -> u64 {
    streamable_table_bytes_with_mode(path, StreamMode::from_env())
}

/// Return `(streamable_bytes, host_cache_bytes)` for a text checkpoint on `host`.
pub fn streamable_table_budget(
    path: &Path, host: u64, planned_wired: u64, checkpoint_bytes: u64,
) -> (u64, u64) {
    streamable_table_budget_with_mode(path, StreamMode::from_env(), host, planned_wired, checkpoint_bytes)
}

fn streamable_table_budget_with_mode(
    path: &Path, mode: StreamMode, host: u64, planned_wired: u64, checkpoint_bytes: u64,
) -> (u64, u64) {
    let (ple_bytes, glm_bytes, embed_bytes) = streamable_table_breakdown(path, mode);
    let streamable = ple_bytes.saturating_add(glm_bytes).saturating_add(embed_bytes).min(checkpoint_bytes);
    let ple_cache = if ple_bytes > 0 {
        load_policy::ple_cache_limit_bytes(host, planned_wired, checkpoint_bytes.saturating_sub(streamable)) as u64
    } else { 0 };
    let glm_cache = if glm_bytes > 0 { load_policy::glm_cache_limit_bytes() as u64 } else { 0 };
    let embed_cache = if embed_bytes > 0 { engram_stream::embed_cache_limit_for_host(host) as u64 } else { 0 };
    (streamable, ple_cache.saturating_add(glm_cache).saturating_add(embed_cache))
}

fn streamable_table_bytes_with_mode(path: &Path, mode: StreamMode) -> u64 {
    let (ple, glm, embed) = streamable_table_breakdown(path, mode);
    ple.saturating_add(glm).saturating_add(embed)
}

fn streamable_table_breakdown(path: &Path, mode: StreamMode) -> (u64, u64, u64) {
    if mode == StreamMode::Never {
        return (0, 0, 0);
    }
    if gguf::is_gguf(path) {
        let Ok(checkpoint) = gguf::Checkpoint::open(path) else { return (0, 0, 0); };
        let (ple, embed) = checkpoint.streamable_table_breakdown().unwrap_or_default();
        return if checkpoint.is_glm() {
            (0, embed.resident, 0)
        } else {
            (ple.resident, 0, embed.resident)
        };
    }
    let Ok(raw) = read_json::<serde_json::Value>(&path.join("config.json")) else { return (0, 0, 0); };
    let Ok(quant) = Quantization::from_config(&raw) else { return (0, 0, 0); };
    if quant.source.needs_conversion() {
        return (0, 0, 0);
    }
    let is_glm = raw.get("model_type").and_then(serde_json::Value::as_str) == Some("glm5_next");
    let accepts = checkpoint_accepts(&raw, false);
    if PinnedSource::open(path).ok().and_then(|s| quant_convert::needs_hf_normalization(&s, &quant, &*accepts, is_glm).ok()).unwrap_or(false) {
        return (0, 0, 0);
    }
    if is_glm {
        let Ok((_, shards)) = read_index_file(path, glm_embed::is_tensor) else { return (0, 0, 0); };
        return (0, glm_embed::load_indexed(&quant, &shards, PinnedShard::open).ok().flatten().map_or(0, |(_, b)| b.resident), 0);
    }
    let Ok(cfg) = serde_json::from_value::<Config>(raw) else { return (0, 0, 0); };
    let Ok(plan) = cfg.family().and_then(|f| cfg.layer_plan(f)) else { return (0, 0, 0); };
    let ple_layers = ple::eligible_layers(&plan, cfg.text_config.flash.ple_head_width(), &quant);
    let tc = &cfg.text_config;
    if path.join("model.safetensors.index.json").is_file() {
        let Ok((_, shards)) = read_index_file(path, is_text_tensor) else { return (0, 0, 0); };
        let ple_b = (!ple_layers.is_empty()).then(|| {
            ple::load_indexed(&ple_layers, &shards, ple::default_cache_bytes(), PinnedShard::open)
                .ok().flatten().map_or(0, |(_, _, b)| b.resident)
        }).unwrap_or(0);
        let emb_b = glm_embed::load_text_embed_indexed(
            TEXT_EMBED_PREFIX, tc.vocab_size, tc.hidden_size, tc.tie_word_embeddings,
            &quant, &shards, 0, PinnedShard::open,
        ).ok().flatten().map_or(0, |e| e.bytes.resident);
        (ple_b, 0, emb_b)
    } else {
        let Ok(shard) = PinnedShard::open(&path.join("model.safetensors")) else { return (0, 0, 0); };
        let ple_b = (!ple_layers.is_empty()).then(|| {
            ple::load_single(&ple_layers, &shard, ple::default_cache_bytes())
                .ok().flatten().map_or(0, |(_, _, _, b)| b.resident)
        }).unwrap_or(0);
        let emb_b = glm_embed::load_text_embed_single(
            TEXT_EMBED_PREFIX, tc.vocab_size, tc.hidden_size, tc.tie_word_embeddings,
            &quant, &shard, 0,
        ).ok().flatten().map_or(0, |e| e.bytes.resident);
        (ple_b, 0, emb_b)
    }
}

fn is_flash_model_type(raw: &serde_json::Value) -> bool {
    let root = raw.get("model_type").and_then(serde_json::Value::as_str);
    let text = raw
        .get("text_config")
        .and_then(|t| t.get("model_type"))
        .and_then(serde_json::Value::as_str);
    matches!(root, Some("qwen4_exp" | "qwen4_moe"))
        || matches!(text, Some("qwen4_exp_text" | "qwen4_moe_text"))
}

fn has_checkpoint_mtp(path: &Path, flash_next: bool, gguf: Option<&gguf::Checkpoint>) -> bool {
    gguf.map_or_else(
        || {
            let projection = if flash_next { "fc_embedding.weight" } else { "fc.weight" };
            let contains_head = |contains: &dyn Fn(&str) -> bool| {
                DENSE_MTP_ROOTS.iter().any(|root| contains(&format!("{root}{projection}")))
            };
            match fs::File::open(path.join("model.safetensors.index.json")) {
                Ok(file) => serde_json::from_reader::<_, Index>(std::io::BufReader::new(file))
                    .is_ok_and(|index| contains_head(&|name| index.weight_map.contains_key(name))),
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                    crate::moss_lora::SafetensorsHeader::read(&path.join("model.safetensors"))
                        .is_ok_and(|header| contains_head(&|name| header.tensors.contains_key(name)))
                }
                Err(_) => false,
            }
        },
        gguf::Checkpoint::has_mtp,
    )
}

fn non_glm_accepts(mtp: bool) -> impl Fn(&str) -> bool {
    move |name| is_text_tensor(name)
        || (mtp && DENSE_MTP_ROOTS.iter().any(|root| name.starts_with(root)))
}

/// Resolve whether loading `path` under `load` enables the checkpoint's MTP head.
pub fn resolves_mtp(
    path: &Path,
    raw: &serde_json::Value,
    load: crate::load_policy::ModelLoad,
    gguf: Option<&gguf::Checkpoint>,
) -> bool {
    use crate::load_policy::ModelLoad;
    let (explicit, auto_dense, auto_flash) = match load {
        ModelLoad::Mtp => (true, false, false),
        ModelLoad::AutoMtp { dense, flash } => (false, dense, flash),
        ModelLoad::Plain => (false, false, false),
    };
    if raw.get("model_type").and_then(serde_json::Value::as_str) == Some("glm5_next") {
        return explicit;
    }
    if explicit {
        return true;
    }
    let flash_next = is_flash_model_type(raw);
    let auto = if flash_next { auto_flash } else { auto_dense };
    auto && has_checkpoint_mtp(path, flash_next, gguf)
}

/// Build the tensor-name filter used when loading or sizing a SafeTensors checkpoint.
pub fn checkpoint_accepts(raw: &serde_json::Value, mtp: bool) -> Box<dyn Fn(&str) -> bool> {
    if raw.get("model_type").and_then(serde_json::Value::as_str) == Some("glm5_next") {
        return Box::new(move |name| crate::glm53::text_tensor_with_mtp(name, mtp));
    }
    Box::new(non_glm_accepts(mtp))
}

fn is_text_tensor(name: &str) -> bool {
    name.starts_with("language_model.model.")
        || name.starts_with("language_model.lm_head.")
        || name == "language_model.lm_head"
}

fn checkpoint_shard(filename: &str) -> Result<&Path, TextError> {
    let shard = Path::new(filename);
    if !matches!(
        shard.components().collect::<Vec<_>>().as_slice(),
        [Component::Normal(_)]
    ) || shard.extension().and_then(|ext| ext.to_str()) != Some("safetensors")
    {
        return Err(TextError::other(format!("invalid checkpoint shard name {filename:?}")));
    }
    Ok(shard)
}

/// Count the on-disk bytes of a checkpoint across its unique shards.
pub fn indexed_checkpoint_bytes(path: &Path) -> Result<u64, TextError> {
    if gguf::is_gguf(path) {
        return gguf::Checkpoint::open(path)?.file_bytes();
    }
    if fs::read(path.join("config.json")).ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        .is_some_and(|raw| DeepSeek41Config::recognizes(&raw))
    {
        let manifest = DeepSeek41Manifest::inspect(path, false).map_err(|err| file_error(path, err))?;
        return manifest.adopted_files().iter().try_fold(0u64, |bytes, file| {
            let size = fs::metadata(file).map_err(|err| file_error(file, err))?.len();
            bytes.checked_add(size).ok_or_else(|| TextError::other("The checkpoint is too large".into()))
        });
    }
    let index_path = path.join("model.safetensors.index.json");
    if index_path
        .try_exists()
        .map_err(|err| file_error(&index_path, err))?
    {
        let index: Index = read_json(&index_path)?;
        let names = index.weight_map.values().collect::<std::collections::BTreeSet<_>>();
        if names.is_empty() {
            return Err(TextError::other("The checkpoint index has no shards".into()));
        }
        return names.into_iter().try_fold(0_u64, |bytes, filename| {
            let shard = path.join(checkpoint_shard(filename)?);
            let size = fs::metadata(&shard).map_err(|err| file_error(&shard, err))?.len();
            bytes.checked_add(size).ok_or_else(|| TextError::other("The checkpoint is too large".into()))
        });
    }
    let single = path.join("model.safetensors");
    fs::metadata(&single)
        .map(|m| m.len())
        .map_err(|err| file_error(&single, err))
}

pub fn glm_checkpoint_bytes(path: &Path) -> Result<u64, TextError> {
    if gguf::is_gguf(path) {
        let checkpoint = gguf::Checkpoint::open(path)?;
        if checkpoint.is_glm() {
            return checkpoint.file_bytes();
        }
        return Err(TextError::other("Expected a GLM-5.3 checkpoint".into()));
    }
    let cfg: serde_json::Value = read_json(&path.join("config.json"))?;
    if cfg.get("model_type").and_then(serde_json::Value::as_str) != Some("glm5_next") {
        return Err(TextError::other("Expected a GLM-5.3 checkpoint".into()));
    }
    indexed_checkpoint_bytes(path)
}

const QSA_PAGE_ROWS: usize = 32;
const QSA_MIN_LIVE_PAGES: usize = 640;
const QSA_MAX_LIVE_PAGES: usize = 2048;
/// Reserve pages in `vf-serve` required live-paged pools for MTP 2-row sparse selection union
/// (`2 * 512 + 1`).
pub(crate) const QSA_SERVE_SELECTION_RESERVE_PAGES: usize = 1025;
const QSA_SNAPSHOT_RESERVE_PAGES: usize = 256;
const QSA_SNAPSHOT_FALLBACK_MAX_BYTES: u64 = 8 << 30;

/// Projected cold KV bytes for `prompt_tokens` across `layers` QSA layers.
pub fn qsa_projected_cold_kv_bytes(layers: u64, prompt_tokens: usize) -> u64 {
    let blocks = prompt_tokens / SNAPSHOT_BLOCK;
    (blocks as u64)
        .saturating_mul(layers)
        .saturating_mul((SNAPSHOT_BLOCK / QSA_PAGE_ROWS) as u64)
        .saturating_mul(CELL_BYTES as u64)
}

/// Compute the per-layer physical page pool size for `vf-serve` admission-bound QSA paging.
/// Enforces the MTP 2-row selection union floor plus chunk dirty pages even when
/// `VESPERFORGE_QSA_PAGED_SLOTS` specifies a smaller override.
pub fn qsa_serve_required_pool_pages(layers: u64, chunk_rows: usize) -> usize {
    let available = crate::bench_memory::live_memory_pressure().map(|(avail, _)| avail);
    qsa_serve_required_pool_pages_with(
        layers,
        chunk_rows,
        configured_qsa_snapshot_slots(),
        available,
    )
}

fn qsa_serve_required_pool_pages_with(
    layers: u64,
    chunk_rows: usize,
    configured: Option<usize>,
    available_memory: Option<u64>,
) -> usize {
    let max_pages = i32::MAX as usize / QSA_PAGE_ROWS;
    let min_pages = QSA_MIN_LIVE_PAGES
        .max(QSA_SERVE_SELECTION_RESERVE_PAGES + chunk_rows.div_ceil(QSA_PAGE_ROWS));
    if let Some(pages) = configured.filter(|&pages| pages > 0) {
        return pages.max(min_pages).min(max_pages);
    }
    let per_page = layers.max(1).saturating_mul(CELL_BYTES as u64);
    let target = available_memory.map_or(1024, |available| {
        (available / 16 / per_page) as usize
    });
    target.clamp(min_pages, QSA_MAX_LIVE_PAGES.max(min_pages)).min(max_pages)
}

/// Check whether unpromoted dirty QSA rows plus the next prefill chunk and selection reserve
/// still fit within `pool_pages` without triggering native pool growth.
pub(crate) fn qsa_required_pool_fits(
    boundary_rows: usize,
    promoted_blocks: usize,
    next_chunk_rows: usize,
    pool_pages: usize,
) -> bool {
    let promoted_rows = promoted_blocks.saturating_mul(SNAPSHOT_BLOCK);
    let unpromoted_rows = boundary_rows.saturating_sub(promoted_rows);
    let unpromoted_pages = unpromoted_rows.div_ceil(QSA_PAGE_ROWS);
    let next_chunk_pages = next_chunk_rows.div_ceil(QSA_PAGE_ROWS);
    unpromoted_pages
        .saturating_add(next_chunk_pages)
        .saturating_add(QSA_SERVE_SELECTION_RESERVE_PAGES)
        <= pool_pages
}

fn qsa_live_prefill_pool_pages(layers: u64, chunk_rows: usize) -> usize {
    let available = crate::bench_memory::live_memory_pressure().map(|(avail, _)| avail);
    qsa_live_prefill_pages(layers, chunk_rows, configured_qsa_snapshot_slots(), available)
}

fn qsa_live_prefill_pages(
    layers: u64,
    chunk_rows: usize,
    configured: Option<usize>,
    available_memory: Option<u64>,
) -> usize {
    let max_pages = i32::MAX as usize / QSA_PAGE_ROWS;
    if let Some(pages) = configured.filter(|&pages| pages > 0) {
        return pages.min(max_pages);
    }
    let min_pages = QSA_MIN_LIVE_PAGES.max(513 + chunk_rows.div_ceil(QSA_PAGE_ROWS));
    let per_page = layers.max(1).saturating_mul(CELL_BYTES as u64);
    let target = available_memory.map_or(1024, |available| {
        (available / 16 / per_page) as usize
    });
    target.clamp(min_pages, QSA_MAX_LIVE_PAGES.max(min_pages)).min(max_pages)
}

fn configured_qsa_snapshot_slots() -> Option<usize> {
    // VESPERFORGE_QSA_PAGED_SLOTS sets the initial per-layer budget for cold and dirty slots.
    env::var("VESPERFORGE_QSA_PAGED_SLOTS")
        .ok()
        .and_then(|raw| raw.parse::<usize>().ok())
        .filter(|&pages| pages > 0)
}

fn qsa_snapshot_slots_demand(
    restored: usize,
    total_tokens: usize,
    layers: u64,
    configured: Option<usize>,
    available_memory: Option<u64>,
    live_promote: bool,
    chunk_rows: usize,
) -> i32 {
    let max_pages = i32::MAX as usize / QSA_PAGE_ROWS;
    if let Some(pages) = configured.filter(|&pages| pages > 0) {
        return pages.min(max_pages) as i32;
    }
    if live_promote {
        return qsa_live_prefill_pages(layers, chunk_rows, None, available_memory)
            .min(max_pages) as i32;
    }
    let per_page = layers.max(1).saturating_mul(CELL_BYTES as u64);
    let default = available_memory.map_or(2048, |available| {
        (available / 16 / per_page).clamp(1, 8192) as usize
    });
    let cold_slots = default.min((restored / QSA_PAGE_ROWS).saturating_add(QSA_SNAPSHOT_RESERVE_PAGES));
    let dirty_pages = total_tokens.saturating_sub(restored).div_ceil(QSA_PAGE_ROWS);
    cold_slots.saturating_add(dirty_pages).min(max_pages) as i32
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SnapshotPrefillPlan {
    demand_pages: i32,
    projected_tokens: usize,
    growth: u64,
}

impl SnapshotPrefillPlan {
    fn finalize_pages(
        self,
        layers: u64,
        configured: Option<usize>,
        post_evict_available: Option<u64>,
    ) -> i32 {
        let max_pages = i32::MAX as usize / QSA_PAGE_ROWS;
        if let Some(pages) = configured.filter(|&pages| pages > 0) {
            return pages.min(max_pages) as i32;
        }
        let demand = self.demand_pages.max(0) as usize;
        if demand == 0 {
            return 0;
        }
        let per_page = layers.max(1).saturating_mul(CELL_BYTES as u64);
        let max_bytes =
            post_evict_available.map_or(QSA_SNAPSHOT_FALLBACK_MAX_BYTES, |available| available / 2);
        let memory_cap = (max_bytes / per_page).clamp(1, max_pages as u64) as usize;
        demand.min(memory_cap).min(max_pages) as i32
    }
}

fn kv_capacity_growth_rows(old: usize, end: usize, old_limit: usize, limit: usize) -> u64 {
    let rounded = |value: usize| match value {
        0 => 0,
        1..=65536 => value.max(256).next_power_of_two(),
        _ => value.next_multiple_of(65536),
    };
    let held = rounded(old).min(old_limit);
    let wanted = if limit < usize::MAX && end >= limit.div_ceil(2) {
        limit
    } else {
        rounded(end).min(limit)
    };
    if end <= held { 0 } else { wanted.saturating_sub(held) as u64 }
}

fn snapshot_paged_kv_growth(
    restored: usize,
    total_tokens: usize,
    layers: u64,
    pages: i32,
    limits: Option<(usize, usize)>,
    resident_growth: u64,
    live_promote: bool,
) -> u64 {
    let dirty_pages = if live_promote {
        0
    } else {
        total_tokens.saturating_sub(restored).div_ceil(QSA_PAGE_ROWS)
    };
    let projected_pages = (pages.max(0) as usize).max(dirty_pages) as u64;
    let pool_bytes = layers
        .saturating_mul(projected_pages)
        .saturating_mul(CELL_BYTES as u64);
    let (old_limit, limit) = limits.unwrap_or((usize::MAX, usize::MAX));
    let trunk_rows = kv_capacity_growth_rows(0, total_tokens, old_limit, limit);
    let trunk_bytes = layers
        .saturating_mul(trunk_rows)
        .saturating_mul(CELL_BYTES as u64 / QSA_PAGE_ROWS as u64);
    pool_bytes.saturating_add(resident_growth.saturating_sub(trunk_bytes))
}

#[cfg(test)]
fn plan_snapshot_prefill_growth(
    kind: ModelKind,
    limits: Option<(usize, usize)>,
    mtp: bool,
    restored: usize,
    tokens: &[u32],
    paged_layers: Option<u64>,
    configured_slots: Option<usize>,
    available_memory: Option<u64>,
) -> SnapshotPrefillPlan {
    plan_snapshot_prefill_growth_with(
        kind,
        limits,
        mtp,
        restored,
        tokens,
        paged_layers,
        configured_slots,
        available_memory,
        false,
        4096,
    )
}

#[allow(clippy::too_many_arguments)]
fn plan_snapshot_prefill_growth_with(
    kind: ModelKind,
    limits: Option<(usize, usize)>,
    mtp: bool,
    restored: usize,
    tokens: &[u32],
    paged_layers: Option<u64>,
    configured_slots: Option<usize>,
    available_memory: Option<u64>,
    live_promote: bool,
    chunk_rows: usize,
) -> SnapshotPrefillPlan {
    let total_tokens = tokens.len();
    let resident_growth = projected_kv_growth(kind, 0, total_tokens, limits, mtp);
    if let Some(layers) = paged_layers {
        let demand_pages = qsa_snapshot_slots_demand(
            restored,
            total_tokens,
            layers,
            configured_slots,
            available_memory,
            live_promote,
            chunk_rows,
        );
        let growth = snapshot_paged_kv_growth(
            restored,
            total_tokens,
            layers,
            demand_pages,
            limits,
            resident_growth,
            live_promote,
        );
        SnapshotPrefillPlan {
            demand_pages,
            projected_tokens: total_tokens,
            growth,
        }
    } else {
        SnapshotPrefillPlan {
            demand_pages: 0,
            projected_tokens: total_tokens,
            growth: resident_growth,
        }
    }
}

fn recommended_working_set() -> u64 {
    crate::bench_memory::wired_limits().map_or(0, |limits| limits[0])
}

// Use the capacity guaranteed by the initialized rows. A prior resize may have reserved more.
fn projected_kv_growth(
    kind: ModelKind,
    current: usize,
    projected: usize,
    limits: Option<(usize, usize)>,
    mtp: bool,
) -> u64 {
    let (old_limit, limit) = limits.unwrap_or((usize::MAX, usize::MAX));
    let rows = kv_capacity_growth_rows(current, projected, old_limit, limit);
    let mtp = u64::from(mtp);
    match kind {
        ModelKind::Qwen4Moe35B | ModelKind::FlashNext => {
            let layers = if kind == ModelKind::Qwen4Moe35B { 10 } else { 12 };
            // The QSA bank reserves one 128-wide BF16 key per four tokens.
            let blocks = if limit == usize::MAX {
                let bank = |end: usize| (end / 4).next_multiple_of(256);
                bank(projected).saturating_sub(bank(current))
            } else if current < 4 && projected >= 4 {
                limit.div_ceil(4)
            } else if old_limit < limit && current <= old_limit && projected > old_limit {
                limit.div_ceil(4).saturating_sub(old_limit.div_ceil(4))
            } else {
                0
            } as u64;
            (layers + mtp) * (rows * (2 * 256 * 2 * 2) + blocks * 128 * 2)
        }
        ModelKind::Qwen27 => rows * qwen27_kv_bytes_per_token(mtp != 0),
        ModelKind::Glm53 => {
            let pools = kv_capacity_growth_rows(
                current / 4,
                projected / 4,
                old_limit.div_ceil(4),
                limit.div_ceil(4),
            );
            (11 + mtp) * (rows * 512 * 2 + pools * 128 * 2)
        }
        ModelKind::NemoChonk => rows * 5280,
        _ => 0,
    }
}

pub(crate) fn qwen27_kv_bytes_per_token(mtp: bool) -> u64 {
    (16 + u64::from(mtp)) * (4 * 256 * 2 * 2)
}

fn kv_capacity_bucket(end: usize) -> u64 {
    if end < 256 {
        0
    } else if end <= 2048 {
        (end as u64).next_power_of_two()
    } else {
        2048 + (end as u64 / 4096)
    }
}

fn shard_accepted_bytes(
    file: &fs::File,
    shard: &Path,
    names: &[String],
    filter: Option<&dyn Fn(&str) -> bool>,
    ple_bytes: &mut u64,
) -> Result<u64, TextError> {
    let header = StHeader::read(file).map_err(|err| file_error(shard, err))?;
    let mut total = 0u64;
    let mut sum_entry = |name: &str, value: &serde_json::Value| -> Result<u64, TextError> {
        let entry: StEntry =
            Deserialize::deserialize(value).map_err(|err| file_error(shard, err))?;
        let bytes = header.span_bytes(&entry)
            .ok_or_else(|| file_error(shard, format!("invalid data_offsets for {name}")))?;
        if ple::is_table_tensor(name) {
            *ple_bytes = ple_bytes.saturating_add(bytes);
        }
        Ok(bytes)
    };
    if let Some(accepts) = filter {
        for (name, value) in &header.entries {
            if accepts(name) {
                total = total.saturating_add(sum_entry(name, value)?);
            }
        }
    } else {
        for name in names {
            if let Some(value) = header.entries.get(name) {
                total = total.saturating_add(sum_entry(name, value)?);
            }
        }
    }
    Ok(total)
}

/// `open` returns the descriptor of each shard path.
fn accepted_checkpoint_bytes(
    shards: &[(std::path::PathBuf, Vec<String>)],
    open: impl Fn(&Path) -> std::io::Result<PinnedShard>,
    ple_bytes: &mut u64,
) -> Result<u64, TextError> {
    let mut total = 0u64;
    for (shard, names) in shards {
        if !names.is_empty() {
            let file = open(shard).map_err(|err| file_error(shard, err))?;
            total = total.saturating_add(shard_accepted_bytes(&file.file, shard, names, None, ple_bytes)?);
        }
    }
    Ok(total)
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, TextError> {
    let file = fs::File::open(path).map_err(|err| file_error(path, err))?;
    serde_json::from_reader(std::io::BufReader::new(file)).map_err(|err| file_error(path, err))
}

fn file_error(path: &Path, err: impl fmt::Display) -> TextError {
    TextError::other(format!("{}: {err}", path.display()))
}

fn cstring(bytes: &[u8]) -> Result<CString, TextError> {
    CString::new(bytes)
        .map_err(|_| TextError::other("checkpoint path or tensor name contains a NUL byte".into()))
}

pub(crate) fn native_call(call: impl FnOnce(*mut c_char, usize) -> i32) -> Result<(), TextError> {
    let mut error = [0u8; 2048];
    let status = call(error.as_mut_ptr().cast(), error.len());
    if status == 0 {
        return Ok(());
    }
    let end = error
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(error.len());
    let message = String::from_utf8_lossy(&error[..end]).into_owned();
    // A cold QSA read failed in the native text call.
    if status == -3 {
        Err(TextError::snapshot_fault(message))
    } else {
        Err(TextError::other(message))
    }
}

/// Greedy decode reads only the device argmax unless the setting is `0`. Paths that
/// return logits or margins (`decode`, teacher, lossy gate) always read the full row.
fn device_argmax(setting: Option<&OsStr>) -> bool {
    setting.is_none_or(|value| value != "0")
}

fn top_two_margin(scores: &[f32]) -> f32 {
    let (mut first, mut second) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for &score in scores {
        if score > first {
            (first, second) = (score, first);
        } else if score > second {
            second = score;
        }
    }
    first - second
}

/// Matches `vf_cohort_keep_cones`: do not replay the deferred work of other sessions for this lane.
const COHORT_KEEP_CONES: u32 = 2;

#[repr(C)]
struct NativeCohortSegment {
    session: *mut c_void,
    tokens: *const u32,
    positions: *const i32,
    rows: u32,
    flags: u32,
}

#[repr(C)]
struct DeepSeekLookahead {
    tokens: *const u32,
    rows: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct NativeDecodeLane {
    session: *mut c_void,
    token: u32,
    position: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct NativeDeepSeekCopyBatchLane {
    session: *mut c_void,
    token: u32,
    max_emit: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct DeepSeekCopyBatchStep {
    emitted: [u32; DEEPSEEK_COPY_ROWS],
    count: u32,
    drafted: u32,
    accepted: u32,
    nonfinite: bool,
}

impl DeepSeekCopyBatchStep {
    pub fn committed(&self) -> &[u32] {
        &self.emitted[..self.count as usize]
    }

    pub fn verify_rows(&self) -> usize {
        1 + self.drafted as usize
    }

    pub fn into_copy_step(self) -> DeepSeekCopyStep {
        CopyStep { tokens: self.emitted, count: self.count as usize }
    }
}

#[repr(C)]
pub(crate) struct NativeMtpLane {
    session: *mut c_void,
    tok0: u32,
    draft1: u32,
    position: i32,
    max_rows: u32,
}

#[repr(C)]
struct NativeDFlash2BatchLane {
    session: *mut c_void,
    tok0: u32,
    position: i32,
    remaining_budget: u32,
    sample: SampleParams,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NativeDFlash2BatchStep {
    tokens: [u32; MTP_VERIFY_ROWS],
    count: u32,
    next_armed: bool,
    stopped: bool,
    nonfinite: bool,
}

#[repr(C)]
struct NativePleLookahead {
    tokens: *const u32,
    rows: usize,
}

struct PlePrefillLookaheadGuard<'a>(std::marker::PhantomData<&'a [u32]>);

impl<'a> PlePrefillLookaheadGuard<'a> {
    fn new(lanes: &[Option<&'a [u32]>]) -> Self {
        let entries: Vec<NativePleLookahead> = lanes
            .iter()
            .map(|slice| match slice {
                Some(tokens) => NativePleLookahead {
                    tokens: tokens.as_ptr(),
                    rows: tokens.len(),
                },
                None => NativePleLookahead {
                    tokens: std::ptr::null(),
                    rows: 0,
                },
            })
            .collect();
        // SAFETY: `entries` points into `'a` slices that stay live across the native call,
        // and Drop clears the thread-local spans before `'a` ends.
        unsafe { vf_ple_set_prefill_lookahead(entries.as_ptr(), entries.len()) };
        Self(std::marker::PhantomData)
    }

    fn single(next: &'a [u32]) -> Self {
        Self::new(&[Some(next)])
    }
}

impl Drop for PlePrefillLookaheadGuard<'_> {
    fn drop(&mut self) {
        // SAFETY: clearing the thread-local hint with null and zero length is always safe.
        unsafe { vf_ple_set_prefill_lookahead(std::ptr::null(), 0) };
    }
}

fn cohort_ple_lookahead<'a>(
    layout: &[(usize, std::ops::Range<usize>)],
    pending: &[&'a TextPrefill],
    max_segment: usize,
) -> Vec<Option<&'a [u32]>> {
    let mut last_idx_for_lane = std::collections::HashMap::with_capacity(pending.len());
    for (idx, &(lane, _)) in layout.iter().enumerate() {
        last_idx_for_lane.insert(lane, idx);
    }
    layout
        .iter()
        .enumerate()
        .map(|(idx, (lane, range))| {
            if last_idx_for_lane.get(lane) != Some(&idx) {
                return None;
            }
            let p = pending[*lane];
            if range.end >= p.tokens.len() {
                return None;
            }
            let next_end = p
                .schedule
                .end(range.end, p.tokens.len())
                .min(range.end + max_segment);
            (next_end > range.end).then(|| &p.tokens[range.end..next_end])
        })
        .collect()
}

/// Read the total DeepSeek-V4.1 sparse NAX prefill launches in this process.
pub fn dsv41_nax_sparse_prefill_calls() -> u64 {
    unsafe { vf_dsv41_nax_sparse_prefill_calls() }
}

/// Calls and rows for unmasked then masked sharded DeepSeek Indexer selection.
pub fn dsv41_indexer_shard_stats() -> [u64; 4] {
    let mut counts = [0; 4];
    unsafe { vf_dsv41_indexer_shard_stats(counts.as_mut_ptr()) };
    counts
}

/// Read thread-local NAX verify projection launch counts indexed by total rows (1..=8).
pub fn nax_verify_qmv_calls_by_width() -> [u64; 9] {
    let mut calls = [0; 9];
    unsafe { vf_nax_verify_qmv_counts(calls.as_mut_ptr()) };
    calls
}

/// Read thread-local NAX verify projection launch count for wide batches (9..=32 rows).
pub fn nax_verify_qmv_wide_calls() -> u64 {
    unsafe { vf_nax_verify_qmv_wide_calls() }
}

/// Read thread-local NAX decode SDPA launch counts indexed by total rows (1..=32).
pub fn nax_verify_sdpa_calls_by_width() -> [u64; 33] {
    let mut calls = [0u64; 33];
    unsafe { vf_nax_verify_sdpa_counts(calls.as_mut_ptr(), calls.len()) };
    calls
}

unsafe extern "C" {
    fn vf_text_model_has_nax_verify(model: *const c_void) -> bool;
    fn vf_text_model_has_nax_sdpa(model: *const c_void) -> bool;
    fn vf_text_model_has_qwen27_dflash2_nax_qmv(model: *const c_void) -> bool;
    fn vf_nax_verify_qmv_counts(out: *mut u64);
    fn vf_nax_verify_qmv_wide_calls() -> u64;
    fn vf_nax_verify_sdpa_counts(out: *mut u64, len: usize);
    fn vf_text_model_has_dflash2(model: *const c_void) -> bool;
    fn vf_text_model_load_dflash2(
        handle: *mut c_void,
        safetensors_path: *const c_char,
        num_hidden_layers: i32,
        block_size: i32,
        hidden_size: i32,
        intermediate_size: i32,
        num_attention_heads: i32,
        num_key_value_heads: i32,
        head_dim: i32,
        sliding_window: i32,
        conv_kernel_size: i32,
        conv_group_size: i32,
        selector_rank: i32,
        selector_top_k: i32,
        vocab_size: i32,
        valid_vocab_size: i32,
        mask_token_id: i32,
        max_position_embeddings: i32,
        rope_theta: f32,
        rms_norm_eps: f32,
        final_logit_softcapping: f32,
        is_causal: bool,
        target_layer_ids: *const i32,
        target_layer_count: usize,
        tap_adapter: u8,
        quant: u8,
        out_resident_bytes: *mut u64,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_text_session_set_preserve_dflash_on_savepoint(handle: *mut c_void, preserve: bool);
    fn vf_text_session_qwen27_dflash2_bypass_backoff(handle: *mut c_void);
    fn vf_text_session_qwen27_dflash2_pending_inputs(
        handle: *const c_void, anchor: u32, position: i32, rows: usize, ids: *mut u32,
    ) -> bool;
    fn vf_text_session_qwen27_dflash2_dual_block(
        handle: *mut c_void, ids: *const u32, targets: *const u32, rows: usize, commit_rows: usize,
        position: i32, candidate_plan: u32, stats: *mut DualStats, exact_tokens: *mut u32,
        error: *mut c_char, capacity: usize,
    ) -> i32;
    fn vf_text_session_dflash2_enable(handle: *mut c_void, error: *mut c_char, capacity: usize) -> i32;
    fn vf_text_session_dflash2_set_expected_prompt_tokens(
        handle: *mut c_void,
        expected_tokens: u32,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_text_session_dflash2_propose(
        handle: *mut c_void,
        anchor_token: u32,
        position: i32,
        sample: *const SampleParams,
        out_armed: *mut bool,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_text_session_dflash2_verify_step(
        handle: *mut c_void,
        tok0: u32,
        position: i32,
        remaining_budget: u32,
        plan: u32,
        sample: *const SampleParams,
        out_tokens: *mut u32,
        out_capacity: usize,
        out_count: *mut usize,
        out_next_armed: *mut bool,
        out_stopped: *mut bool,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_text_session_dflash2_verify_step_constrained(
        handle: *mut c_void,
        tok0: u32,
        position: i32,
        remaining_budget: u32,
        plan: u32,
        sample: *const SampleParams,
        grammar: *const NativeGreedyGrammarOracle,
        out_tokens: *mut u32,
        out_capacity: usize,
        out_count: *mut usize,
        out_next_armed: *mut bool,
        out_stopped: *mut bool,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_text_dflash2_verify_qwen27_batch(
        lanes: *const NativeDFlash2BatchLane,
        count: usize,
        plan: u32,
        steps: *mut NativeDFlash2BatchStep,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_text_dflash2_verify_flash_batch(
        lanes: *const NativeDFlash2BatchLane,
        count: usize,
        plan: u32,
        steps: *mut NativeDFlash2BatchStep,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_text_dflash2_verify_inkling2_batch(
        lanes: *const NativeDFlash2BatchLane,
        count: usize,
        plan: u32,
        steps: *mut NativeDFlash2BatchStep,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_text_session_dflash2_stats(handle: *const c_void, out: *mut u64);
    fn vf_text_session_dflash2_active(handle: *const c_void) -> bool;
    fn vf_text_session_dflash2_has_draft(handle: *const c_void, position: i32) -> bool;
    fn vf_text_sampled_readout(
        params: *const SampleParams,
        mask: *const u32,
        words: usize,
        seen: *const u32,
        seen_words: usize,
    );
    fn vf_text_session_set_stops(session: *mut c_void, ids: *const u32, count: usize);
    fn vf_text_mtp_request(model: *mut c_void, error: *mut c_char, capacity: usize) -> i32;
    fn vf_text_mtp_enable(session: *mut c_void, error: *mut c_char, capacity: usize) -> i32;
    fn vf_text_mtp_draft(
        session: *mut c_void,
        token: u32,
        draft: *mut u32,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_text_session_decode_room(session: *const c_void, rows: usize) -> bool;
    fn vf_text_verify_mtp2(
        session: *mut c_void,
        token: u32,
        draft: u32,
        position: i32,
        max_rows: u32,
        step: *mut NativeMtpStep,
        logits: *mut f32,
        vocab: usize,
        plan: u32,
        probabilities: *mut f32,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_text_verify_mtp2_constrained(
        session: *mut c_void,
        token: u32,
        draft: u32,
        position: i32,
        max_rows: u32,
        step: *mut NativeMtpStep,
        logits: *mut f32,
        vocab: usize,
        plan: u32,
        probabilities: *mut f32,
        grammar: *const NativeGreedyGrammarOracle,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_text_mtp_stats(session: *const c_void, out: *mut u64);
    fn vf_flash_verify_mtp2_batch(
        lanes: *const NativeMtpLane,
        count: usize,
        steps: *mut NativeMtpStep,
        plan: u32,
        probabilities: *mut f32,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_qwen27_verify_mtp2_batch(
        lanes: *const NativeMtpLane,
        count: usize,
        steps: *mut NativeMtpStep,
        plan: u32,
        probabilities: *mut f32,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_glm_verify_mtp2_batch_p(
        lanes: *const NativeMtpLane,
        count: usize,
        steps: *mut NativeMtpStep,
        flags: u32,
        interval: u32,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_text_mtp_ready(session: *const c_void) -> bool;
    fn vf_flash_geometry_config(
        model: *mut c_void,
        hidden_size: c_int,
        hc_lowrank: c_int,
        q_heads: c_int,
        kv_heads: c_int,
        linear_k_heads: c_int,
        linear_v_heads: c_int,
        experts: c_int,
        moe_intermediate: c_int,
        shared_intermediate: c_int,
        ple_head_width: c_int,
        error: *mut c_char,
        capacity: usize,
    ) -> c_int;
    fn vf_flash_mtp_config(
        model: *mut c_void,
        experts: usize,
        top_k: usize,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_flash_model_hidden_size(model: *const c_void) -> usize;
    fn vf_device_is_ultra() -> bool;
    fn vf_device_gpu_cores() -> i32;
    fn vf_mlx_synchronize_and_clear_cache();
    fn vf_flash_mtp_draft_head_policy(model: *mut c_void, allowed: bool);
    fn vf_glm_mtp_set_eos(
        model: *mut c_void,
        ids: *const u32,
        count: usize,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_glm_mtp_draft_p(
        session: *mut c_void,
        token: u32,
        output: *mut u32,
        flags: u32,
        interval: u32,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_glm_verify_mtp2_p(
        session: *mut c_void,
        token: u32,
        draft: u32,
        consumed: i32,
        step: *mut NativeMtpStep,
        flags: u32,
        interval: u32,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_glm_model_new(
        group_size: i32,
        bits: i32,
        mode: i32,
        output: *mut *mut c_void,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_glm_model_prefill_options(
        handle: *mut c_void,
        sort_experts: bool,
        own_conv_tail: bool,
        verify_conv_tail: bool,
        sparse_prefill_tiles: i32,
        kda_prefill_prework: bool,
        pair_prefill_layers: bool,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_text_model_new(
        plan: *const u8,
        layers: usize,
        eos: u32,
        top_k: usize,
        normalize_top_k: bool,
        group_size: i32,
        bits: i32,
        mode: i32,
        yarn_4x: bool,
        dense_27b: bool,
        output: *mut *mut c_void,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_text_flash_batch_defaults(model: *mut c_void);
    fn vf_text_flash_moe_routes(
        model: *const c_void,
        output: *mut c_char,
        size: usize,
        error: *mut c_char,
        capacity: usize,
    ) -> c_int;
    fn vf_text_model_set_routing(model: *mut c_void, routing: *const KernelRouting);
    fn vf_text_forward_p(
        session: *mut c_void, ids: *const u32, positions: *const i32, len: usize,
        spans: *const NativeSpan, span_count: usize, logits: *mut f32, vocab_size: usize,
        token_id: *mut u32, plan: u32, phase: u32, health: *mut VfHealth,
        error: *mut c_char, capacity: usize,
    ) -> i32;
    fn vf_text_decode_p(
        session: *mut c_void, ids: *const u32, positions: *const i32, len: usize,
        spans: *const NativeSpan, span_count: usize, logits: *mut f32, vocab_size: usize,
        token_id: *mut u32, plan: u32, health: *mut VfHealth, error: *mut c_char, capacity: usize,
    ) -> i32;
    fn vf_flash_text_prefill_grouped_p(
        session: *mut c_void, ids: *const u32, positions: *const i32, len: usize,
        spans: *const NativeSpan, span_count: usize, logits: *mut f32, vocab_size: usize,
        token_id: *mut u32, plan: u32, health: *mut VfHealth, error: *mut c_char, capacity: usize,
    ) -> i32;
    fn vf_text_decode_batch_p(
        lanes: *const NativeDecodeLane, count: usize, next: *mut u32, margins: *mut f32,
        plan: u32, health: *mut VfHealth, error: *mut c_char, capacity: usize,
    ) -> i32;
    fn vf_text_decode_sampled_batch(
        lanes: *const NativeDecodeLane, count: usize, params: *const SampleParams,
        masks: *const *const u32, mask_words: *const usize,
        seen: *const *const u32, seen_words: *const usize,
        next: *mut u32, ok: *mut u8,
        schedule: u32, async_interval: u32, plan: u32, error: *mut c_char, capacity: usize,
    ) -> i32;
    fn vf_flash_decode_batch_p(
        lanes: *const NativeDecodeLane, count: usize, next: *mut u32, margins: *mut f32,
        plan: u32, health: *mut VfHealth, error: *mut c_char, capacity: usize,
    ) -> i32;
    fn vf_glm_decode_batch_p(
        lanes: *const NativeDecodeLane, count: usize, next: *mut u32, margins: *mut f32,
        schedule: u32, async_interval: u32, plan: u32, health: *mut VfHealth,
        error: *mut c_char, capacity: usize,
    ) -> i32;
    fn vf_glm_decode_p(
        session: *mut c_void, input: u32, logits: *mut f32, vocab_size: usize, next: *mut u32,
        schedule: u32, async_interval: u32, plan: u32, health: *mut VfHealth,
        error: *mut c_char, capacity: usize,
    ) -> i32;
    fn vf_text_cohort_prefill_p(
        segments: *const NativeCohortSegment, count: usize, seeds: *mut u32,
        params: *const SampleParams, masks: *const *const u32, mask_words: *const usize,
        plan: u32, error: *mut c_char, capacity: usize,
    ) -> i32;
    fn vf_dsv41_cohort_prefill_p(
        segments: *const NativeCohortSegment, lookahead: *const DeepSeekLookahead, count: usize,
        seeds: *mut u32, params: *const SampleParams, masks: *const *const u32,
        mask_words: *const usize, plan: u32, poll: Option<unsafe extern "C" fn(*mut c_void) -> bool>,
        context: *mut c_void, paused: *mut *mut c_void, error: *mut c_char, capacity: usize,
    ) -> i32;
    fn vf_dsv41_prefill_pause_next_table(paused: *const c_void, session: *const c_void) -> usize;
    fn vf_dsv41_prefill_pause_free(paused: *mut c_void);
    fn vf_text_model_set_max_context(model: *mut c_void, max_context: usize);
    fn vf_text_model_free(model: *mut c_void);
    fn vf_dsv41_model_new(
        max_context: i32, ratios: *const i32, layers: usize, cone: bool, image_token: i32,
        bos_token: i32, prefill_chunk_rows: i32, output: *mut *mut c_void, error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_dsv41_has_bos_sink_guard(model: *const c_void) -> bool;
    fn vf_dsv41_session_set_bos_sink_guard(session: *mut c_void, enabled: bool);
    fn vf_dsv41_set_dspark(
        model: *mut c_void, num_stages: i32, block_size: i32, noise_token_id: i32,
        target_layer_ids: *const i32, target_layer_count: usize, markov_rank: i32,
        n_routed_experts: i32, num_experts_per_tok: i32, error: *mut c_char, capacity: usize,
    ) -> i32;
    fn vf_dsv41_load_shard(
        model: *mut c_void, fd: c_int, path: *const c_char, names: *const *const c_char,
        keys: *const *const c_char, count: usize, error: *mut c_char, capacity: usize,
    ) -> i32;
    fn vf_dsv41_try_woa8(
        model: *mut c_void, layer: i32, codes: *const u8, exponents: *const u8,
        adopted: *mut bool, error: *mut c_char, capacity: usize,
    ) -> i32;
    fn vf_dsv41_try_dspark_woa8(
        model: *mut c_void, stage: i32, codes: *const u8, exponents: *const u8,
        adopted: *mut bool, error: *mut c_char, capacity: usize,
    ) -> i32;
    fn vf_dsv41_calib_unload(model: *mut c_void, prefix: *const c_char, error: *mut c_char, capacity: usize) -> i32;
    fn vf_dsv41_finish(
        model: *mut c_void, reader: *const c_void, read: DeepSeekEngramRead,
        prefetch_decode: Option<DeepSeekEngramPrefetch>, weight_digest: u64, config_digest: u64,
        engram_bits: u32, engram_group_size: u32,
    );

    fn vf_glm_set_stream_embedding(
        model: *mut c_void,
        stream_tables: *const c_void,
        stream_lookup: engram_stream::GlmStreamLookup,
        active: bool,
    );
    fn vf_text_set_stream_embedding(
        model: *mut c_void,
        prefix: *const c_char,
        vocab_size: c_int,
        hidden_size: c_int,
        bits: c_int,
        group_size: c_int,
        f16_data: bool,
        gguf_encoding: u32,
        raw_row_bytes: c_int,
        stream_tables: *const c_void,
        stream_lookup: engram_stream::GlmStreamLookup,
        active: bool,
    ) -> bool;
    fn vf_text_set_ple_stream_layer(
        model: *mut c_void,
        layer_idx: usize,
        tables: *const c_void,
        shard_rows: usize,
        head_width: c_int,
        group_size: c_int,
        bits: c_int,
        gguf_encoding: u32,
        f16_scales: bool,
        pack: ple::PackRows,
        prefetch: ple::PrefetchRows,
        active: bool,
    );
    fn vf_ple_set_prefill_lookahead(lanes: *const NativePleLookahead, count: usize);
    fn vf_text_evict_resident_tables(
        model: *mut c_void,
        evicted_bytes: *mut u64,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_text_resident_table_bytes(model: *const c_void) -> u64;
    fn vf_text_quantization(
        model: *mut c_void,
        name: *const c_char,
        group_size: i32,
        bits: i32,
        mode: i32,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_text_adopt_tensors(
        model: *mut c_void,
        batch: *mut c_void,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_text_trellis_codes(
        model: *mut c_void,
        prefixes: *const *const c_char,
        widths: *const u32,
        count: usize,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_text_oqh_mask(
        model: *mut c_void,
        prefix: *const c_char,
        block: i32,
        cols: i32,
        words: *const u32,
        count: usize,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_text_load_packed_head(
        model: *mut c_void, key: *const c_char, fd: c_int, byte_offset: u64,
        rows: i32, cols: i32, path: *const c_char, packed: *mut bool,
        error: *mut c_char, capacity: usize,
    ) -> i32;
    fn vf_text_shard_load_open(
        fd: c_int, path: *const c_char, output: *mut *mut c_void,
        error: *mut c_char, capacity: usize,
    ) -> i32;
    fn vf_text_shard_load_step(
        model: *mut c_void, handle: *mut c_void, names: *const *const c_char,
        keys: *const *const c_char, count: usize, bytes: *mut u64,
        error: *mut c_char, capacity: usize,
    ) -> i32;
    fn vf_text_shard_load_free(handle: *mut c_void);
    fn vf_text_model_erase_weight(model: *mut c_void, name: *const c_char) -> bool;
    fn vf_text_model_clear_weights(model: *mut c_void);
    fn vf_text_model_check(model: *mut c_void, error: *mut c_char, capacity: usize) -> i32;
    fn vf_text_model_check_gguf(model: *mut c_void, error: *mut c_char, capacity: usize) -> i32;
    fn vf_text_model_prepare_gguf_head(model: *mut c_void, error: *mut c_char, capacity: usize) -> i32;
    fn vf_text_visit_weight_layout(
        handle: *const c_void,
        state: *mut c_void,
        callback: unsafe extern "C" fn(
            *mut c_void, *const c_char, *const c_char, *const i32, usize, u64, i32, i32,
        ),
    ) -> bool;
    fn vf_text_model_weight_bytes(model: *const c_void) -> u64;
    fn vf_text_session_new(
        model: *const c_void,
        output: *mut *mut c_void,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_text_session_new_bounded(
        model: *const c_void,
        context_len: usize,
        output: *mut *mut c_void,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_text_session_set_context_limit(
        session: *mut c_void, new_limit: usize, consumed: usize, error: *mut c_char, capacity: usize,
    ) -> i32;
    fn vf_text_session_free(session: *mut c_void);
    fn vf_text_session_reset(session: *mut c_void, error: *mut c_char, capacity: usize) -> i32;
    fn vf_text_session_prefill_cohort_id(session: *const c_void) -> u64;
    fn vf_text_session_snapshot_export(
        session: *mut c_void, length: u64, ends: *const u64, count: usize, anchor: bool,
        sink: unsafe extern "C" fn(*mut c_void, u32, u64, *const u8, usize, u32) -> bool, user: *mut c_void,
        error: *mut c_char, capacity: usize,
    ) -> i32;
    fn vf_text_session_snapshot_begin(
        session: *mut c_void, length: u64, anchor: *const u8, anchor_size: usize,
        physical_pages: i32, fault: Option<SnapshotFault>, context: *mut c_void,
        drop_context: Option<unsafe extern "C" fn(*mut c_void)>,
        out_importer: *mut *mut c_void, error: *mut c_char, capacity: usize,
    ) -> i32;
    fn vf_text_session_snapshot_block(
        importer: *mut c_void, index: usize, bytes: *const u8, size: usize,
        error: *mut c_char, capacity: usize,
    ) -> i32;
    fn vf_text_session_snapshot_finish(
        importer: *mut c_void, tokens: *const u32, error: *mut c_char, capacity: usize,
    ) -> i32;
    fn vf_text_session_snapshot_abort(importer: *mut c_void);
    fn vf_text_session_enable_qsa_paging(
        session: *mut c_void, physical_pages: i32, fault: Option<SnapshotFault>,
        context: *mut c_void, drop_context: Option<unsafe extern "C" fn(*mut c_void)>,
        error: *mut c_char, capacity: usize,
    ) -> i32;
    fn vf_text_session_qsa_promote_cold(
        session: *mut c_void, cold_tokens: u64, error: *mut c_char, capacity: usize,
    ) -> i32;
    fn vf_text_session_qsa_paged_stats(session: *const c_void, out_stats: *mut QsaPagedStats);
    fn vf_text_session_savepoint(
        session: *mut c_void, single_step: bool, id: *mut u64, error: *mut c_char, capacity: usize,
    ) -> i32;
    fn vf_text_session_rollback(session: *mut c_void, id: u64, error: *mut c_char, capacity: usize) -> i32;
    fn vf_text_session_commit(session: *mut c_void, id: u64, error: *mut c_char, capacity: usize) -> i32;
    fn vf_text_session_capture(session: *mut c_void, slot: i32, error: *mut c_char, capacity: usize) -> i32;
    fn vf_text_session_compare(
        session: *mut c_void, target: u32, out: *mut DualStats, error: *mut c_char, capacity: usize,
    ) -> i32;
    fn vf_text_sessions_compare(
        exact: *mut c_void, cand: *mut c_void, target: u32, out: *mut DualStats,
        error: *mut c_char, capacity: usize,
    ) -> i32;
    fn vf_text_session_take_captured(
        session: *mut c_void, slot: i32, out: *mut f32, len: usize,
        error: *mut c_char, capacity: usize,
    ) -> i32;
    fn vf_text_sessions_state_distance(
        exact: *mut c_void, cand: *mut c_void, out: *mut f32, error: *mut c_char, capacity: usize,
    ) -> i32;
    fn vf_text_session_state_probe(
        session: *mut c_void, op: u32, slot: u32, out: *mut f32, error: *mut c_char, capacity: usize,
    ) -> i32;
    fn vf_dsv41_copy_ready(session: *const c_void, sampled: bool) -> bool;
    fn vf_dsv41_nax_sparse_prefill_calls() -> u64;
    fn vf_dsv41_indexer_shard_stats(out: *mut u64);
    fn vf_dsv41_finish_generation_profile(session: *mut c_void);
    fn vf_dsv41_copy_stats(session: *const c_void, out: *mut u64);
    fn vf_history_copy_stats(session: *const c_void, out: *mut u64);
    fn vf_dsv41_dspark_stats(session: *const c_void, out: *mut u64);
    fn vf_dsv41_copy_batch_max_rows(model: *const c_void, count: usize, plan: u32) -> i32;
    fn vf_dsv41_copy_batch_step(
        lanes: *const NativeDeepSeekCopyBatchLane,
        count: usize,
        plan: u32,
        out: *mut DeepSeekCopyBatchStep,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_dsv41_copy_step(
        session: *mut c_void, token: u32, max_emit: i32, plan: u32,
        out_emitted: *mut u32, out_emitted_count: *mut usize, out_verify_rows: *mut usize,
        error: *mut c_char, capacity: usize,
    ) -> i32;
}

/// Fail when a pinned source file may no longer hold the bytes it held at open.
fn verify_unchanged(source: &PinnedSource) -> Result<(), TextError> {
    source
        .verify()
        .map_err(|err| TextError::other(format!("weights changed during load: {err}")))
}

#[cfg(test)]
#[path = "../tests/support/deepseek41.rs"]
pub(crate) mod deepseek41_fixture;

#[cfg(test)]
pub(crate) static CACHE_LIMIT_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
#[allow(dead_code)]
#[path = "../tests/support/bailing.rs"]
mod bailing_fixture;

#[cfg(test)]
fn synthetic_bf16_embedding(
    path: &Path, name: &str, vocab: usize, hidden: usize, bytes: &[u8], mode: StreamMode,
) -> Option<Box<StreamEmbed>> {
    use std::io::Write;
    let mut header = serde_json::to_vec(&serde_json::json!({
        name: { "dtype": "BF16", "shape": [vocab, hidden], "data_offsets": [0, bytes.len()] }
    })).unwrap();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut file = std::fs::File::create(path).unwrap();
    file.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
    file.write_all(&header).unwrap();
    file.write_all(bytes).unwrap();
    drop(file);
    (mode != StreamMode::Never).then(|| {
        let shard = PinnedShard::open(path).unwrap();
        glm_embed::dense_bf16(&shard, 8 + header.len() as u64, vocab, hidden, 1 << 20).unwrap()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_child_passed(output: &std::process::Output, context: &str) {
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success() && stdout.contains("1 passed"),
            "{context}\nstatus: {}\nstdout:\n{stdout}\nstderr:\n{stderr}",
            output.status
        );
    }

    fn head_test_model(kind: ModelKind) -> TextModel {
        let mut native = std::ptr::null_mut();
        native_call(|err, cap| unsafe {
            match kind {
                ModelKind::Glm53 => vf_glm_model_new(64, 4, 0, &mut native, err, cap),
                ModelKind::DeepSeek41 => vf_dsv41_model_new(
                    2048, [0, 2, 1, 1].as_ptr(), 4, false, -1, 0, 64, &mut native, err, cap,
                ),
                _ => vf_text_model_new(
                    [0].as_ptr(), 1, 0, 1, false, 64, 4, 0, false, false, &mut native, err, cap,
                ),
            }
        }).unwrap();
        TextModel {
            native: NonNull::new(native).unwrap(), kind,
            routing: KernelRouting::from_env(), vocab_size: 4128, max_context: 64,
            spatial_merge_size: 2, ple_tables: None, ple_table_meta: None, glm_embedding: None,
            text_embedding: None, deepseek_engram: None, stream_mode: StreamMode::Never,
            low_watermark_bytes: 0, ignore_live_host_pressure: true, has_standby_tables: false,
            resident_tables_evicted: Arc::new(AtomicBool::new(true)), loaded_weight_bytes: 0,
            streamed_table_bytes: 0, evicted_table_bytes: AtomicU64::new(0),
            last_memory_probe_ns: AtomicU64::new(0), last_kv_probe_bucket: AtomicU64::new(0),
            glm_prefill_width: (kind == ModelKind::Glm53).then_some(128),
            streams: 1, mtp: false, policy_cap_bytes: None, source_weight_fingerprint: None,
            _allocator_lease: None, source: None, effective_weight_fingerprint: [0; 32],
            has_bos_sink_guard: false, defers_prefill: false,
        }
    }

    fn write_head_test_shard(path: &Path, header: serde_json::Value, bytes: &[u8]) {
        use std::io::Write;
        let mut header = serde_json::to_vec(&header).unwrap();
        header.resize(header.len().next_multiple_of(8), b' ');
        let mut out = fs::File::create(path).unwrap();
        out.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        out.write_all(&header).unwrap();
        out.write_all(bytes).unwrap();
    }

    #[test]
    fn streamed_head_safetensors_selection_and_fallbacks() {
        use serde_json::json;
        const HEAD: &str = "language_model.lm_head";
        const WEIGHT: &str = "language_model.lm_head.weight";
        const CHILD: &str = "VESPERFORGE_TEST_STREAMED_HEAD";
        if env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(env::current_exe().unwrap())
                .args(["--exact", "text::tests::streamed_head_safetensors_selection_and_fallbacks", "--nocapture"])
                .env(CHILD, "1")
                .env_remove("VESPERFORGE_PACKED_HEAD")
                .env_remove("VESPERFORGE_DSV41_PACKED_HEAD")
                .output().unwrap();
            assert_child_passed(&output, "SafeTensors head selection");
            return;
        }
        let (fixture, _) = deepseek41_fixture::Fixture::new();
        let path = fixture.0.join("head-test.safetensors");
        let other = fixture.0.join("other-test.safetensors");
        let shape = [4128, 128];
        let bits: Vec<_> = (0..shape[0] * shape[1])
            .flat_map(|i| (0x3e00 + ((i * 13 + i / 128) % 127) as u16).to_le_bytes()).collect();
        let entry = |dtype, shape, len| json!({"dtype":dtype,"shape":shape,"data_offsets":[0,len]});
        let refresh = || write_head_test_shard(&path, json!({WEIGHT: entry("BF16", shape, bits.len())}), &bits);
        refresh();

        for (kind, head, indexed) in [
            (ModelKind::Qwen27, HEAD, false),
            (ModelKind::Qwen4Moe35B, HEAD, true),
            (ModelKind::Glm53, "lm_head", true),
        ] {
            let mut model = head_test_model(kind);
            let mut shards = vec![(path.clone(), vec![WEIGHT.into()])];
            if indexed {
                let name = "model.norm.weight";
                write_head_test_shard(&other, json!({name: entry("BF16", [1, 1], 2)}), &[0x80, 0x3f]);
                shards.insert(0, (other.clone(), vec![name.into()]));
            }
            LOAD_STEP_BYTES.with(|step| step.set(Some(0)));
            assert!(model.try_pack_safetensors_head(head, false, &mut shards, PinnedShard::open).unwrap());
            assert!(shards.last().unwrap().1.is_empty());
            for (path, names) in shards.iter().filter(|(_, names)| !names.is_empty()) {
                model.load_shard(&PinnedShard::open(path).unwrap(), path, names).unwrap();
            }
            assert_eq!(LOAD_STEP_BYTES.with(|step| step.replace(None)), Some(bits.len() as u64 + u64::from(indexed) * 2));
            let mut heads = 0;
            assert!(model.visit_weight_layout(|name, encoding, dims, bytes, _, _| {
                if name == format!("{head}.weight") {
                    assert_eq!(encoding, "PACKED_BF16");
                    assert_eq!(dims, shape.map(|dim| dim as i32));
                    assert_eq!(bytes as usize, bits.len() * 3 / 4 + (shape[0] + 1) * 4 + 64);
                    heads += 1;
                }
            }));
            assert_eq!(heads, 1);
            model.loaded_weight_bytes = unsafe { vf_text_model_weight_bytes(model.native.as_ptr()) };
            assert_eq!(model.loaded_weight_bytes as usize, bits.len() * 3 / 4 + (shape[0] + 1) * 4 + 64 + usize::from(indexed) * 2);
        }

        let model = head_test_model(ModelKind::Qwen27);
        let mut shards = vec![(path.clone(), vec![WEIGHT.into()])];
        let rejects = |shards: &mut Vec<(PathBuf, Vec<String>)>, tied| {
            let original = shards.clone();
            assert!(!model.try_pack_safetensors_head(HEAD, tied, shards, PinnedShard::open).unwrap());
            assert_eq!(*shards, original);
            assert_eq!(unsafe { vf_text_model_weight_bytes(model.native.as_ptr()) }, 0);
        };
        rejects(&mut shards, true);
        for suffix in [".scales", ".biases", ".fast.weight", ".tq_words", ".oqh_scales", ".oqh_signs", ".weight"] {
            shards.push((other.clone(), vec![format!("{HEAD}{suffix}")]));
            rejects(&mut shards, false);
            shards.pop();
        }
        for dtype in ["F8_E4M3", "F16", "F32"] {
            write_head_test_shard(&path, json!({WEIGHT: entry(dtype, shape, bits.len())}), &bits);
            rejects(&mut shards, false);
        }
        write_head_test_shard(&path, json!({WEIGHT: entry("BF16", [4128, 127], bits.len())}), &bits);
        rejects(&mut shards, false);
        write_head_test_shard(&path, json!({
            WEIGHT: entry("BF16", shape, bits.len()),
            "ignored.weight": {"dtype":"BF16","shape":[1,1],"data_offsets":[2,4]},
        }), &bits);
        rejects(&mut shards, false);
        for invalid in [0x7f80u16, 0x7fc0] {
            let mut poisoned = bits.clone();
            let end = poisoned.len();
            poisoned[end - 2..].copy_from_slice(&invalid.to_le_bytes());
            write_head_test_shard(&path, json!({WEIGHT: entry("BF16", shape, bits.len())}), &poisoned);
            rejects(&mut shards, false);
        }

        // The NaN rejects the FD pack after reading. The ordinary loader still adopts the
        // whole tensor and reports its bytes once.
        LOAD_STEP_BYTES.with(|step| step.set(Some(0)));
        rejects(&mut shards, false);
        assert_eq!(LOAD_STEP_BYTES.with(|step| step.get()), Some(0));
        model.load_shard(&PinnedShard::open(&path).unwrap(), &path, &shards[0].1).unwrap();
        assert_eq!(LOAD_STEP_BYTES.with(|step| step.replace(None)), Some(bits.len() as u64));
        assert_eq!(unsafe { vf_text_model_weight_bytes(model.native.as_ptr()) }, bits.len() as u64);

        // Appending preserves the head payload and offsets, so the pin must reject the
        // changed descriptor before the native reader can install the packed head.
        use std::io::Write;
        refresh();
        let pinned = PinnedShard::open(&path).unwrap();
        fs::OpenOptions::new().append(true).open(&path).unwrap().write_all(&[0]).unwrap();
        let model = head_test_model(ModelKind::Qwen27);
        let error = model.try_pack_safetensors_head(HEAD, false, &mut shards, |_| Ok(pinned.clone()))
            .unwrap_err();
        assert!(error.to_string().contains("a weight file changed"), "{error}");
        assert_eq!(shards[0].1, [WEIGHT]);
        assert_eq!(unsafe { vf_text_model_weight_bytes(model.native.as_ptr()) }, 0);
    }

    #[test]
    fn streamed_deepseek_head_respects_its_own_control() {
        const CHILD: &str = "VESPERFORGE_TEST_DSV41_STREAMED_HEAD";
        if env::var_os(CHILD).is_none() {
            for enabled in ["0", "1"] {
                let output = std::process::Command::new(env::current_exe().unwrap())
                    .args(["--exact", "text::tests::streamed_deepseek_head_respects_its_own_control", "--nocapture"])
                    .env(CHILD, enabled)
                    .env("VESPERFORGE_PACKED_HEAD", "0")
                    .env("VESPERFORGE_DSV41_PACKED_HEAD", enabled)
                    .output().unwrap();
                assert_child_passed(&output, "DeepSeek head controls");
            }
            return;
        }
        let (fixture, _) = deepseek41_fixture::Fixture::new();
        let pinned = DeepSeek41Manifest::inspect_pinned(&fixture.0, false).unwrap();
        let head = &pinned.manifest.tensors()["head.weight"];
        let shard = &pinned.files[&head.path];
        let path = &head.path;
        let raw = StHeader::read(&shard.file).unwrap();
        let mut entries = raw.entries;
        let first = raw.file_len - entries.values().map(|value| value["data_offsets"][1].as_u64().unwrap() as usize).max().unwrap();
        let mut bytes = fs::read(path).unwrap().split_off(first);
        let offset = bytes.len();
        bytes.extend([0x80, 0x3e].into_iter().cycle().take(256 * 128 * 2));
        entries.insert(head.name.clone(), serde_json::json!({
            "dtype":"BF16", "shape":[256,128], "data_offsets":[offset,bytes.len()]
        }));
        write_head_test_shard(path, serde_json::to_value(entries).unwrap(), &bytes);
        let pinned = DeepSeek41Manifest::inspect_pinned(&fixture.0, false).unwrap();

        let model = head_test_model(ModelKind::DeepSeek41);
        let enabled = env::var_os(CHILD).unwrap() == "1";
        assert_eq!(model.try_pack_deepseek_head(&pinned.manifest, &pinned.files).unwrap(), enabled);
        let mut found = false;
        assert!(model.visit_weight_layout(|name, encoding, shape, _, _, _| {
            assert_eq!(name, "head.weight");
            assert_eq!(encoding, "PACKED_BF16");
            assert_eq!(shape, [256, 128]);
            found = true;
        }));
        assert_eq!(found, enabled);
    }

    #[test]
    fn deepseek_embedding_eviction_excludes_disk_engram_from_host_peak() {
        use engram_stream::EMBEDDING_TEST_POLICY;
        let gib = 1 << 30;
        EMBEDDING_TEST_POLICY.set(Some((StreamMode::Auto, 1 << 20)));
        let (fixture, _) = deepseek41_fixture::Fixture::new();
        let mut model = TextModel::load_deepseek41_for_test(&fixture.0, 1, None, Some(false)).unwrap();
        let disk = 189 * gib;
        model.streamed_table_bytes += disk;
        model.loaded_weight_bytes += disk + 60 * gib;
        let rows = &model.deepseek_engram.as_ref().unwrap().rows;
        rows.fetch_rows_ordered(0, 1, &[0]).unwrap();
        assert!(rows.cache_memory().1 > 0);
        GGUF_TEST_MEMORY.set(Some(GgufTestMemory {
            host: 256 * gib, limits: [256 * gib, gib, 1, 0], cache_bytes: 1 << 20,
        }));
        let resident = model.resident_table_bytes();
        assert!(resident > 0);
        assert_eq!(model.evict_gpu_resident_tables_bytes().unwrap(), resident);
        assert_eq!(model.resident_table_bytes(), 0);
        GGUF_TEST_MEMORY.set(None);
        EMBEDDING_TEST_POLICY.set(None);
    }

    #[test]
    fn specialized_embeddings_match_bits_and_reclaim_resident_bytes() {
        use engram_stream::EMBEDDING_TEST_POLICY;
        use std::io::Write;

        let weight_bytes = |model: &TextModel| unsafe { vf_text_model_weight_bytes(model.native.as_ptr()) };
        let bits = |out: TextOutput| {
            assert!(out.logits.iter().all(|v| v.is_finite()));
            (out.token_id, out.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>())
        };
        GGUF_TEST_MEMORY.set(Some(GgufTestMemory {
            host: 16 << 30, limits: [16 << 30, 16 << 30, 1, 0], cache_bytes: 1 << 20,
        }));

        for (family, affine) in [
            (ModelKind::DeepSeek41, false), (ModelKind::DeepSeek41, true),
            (ModelKind::Inkling2, false), (ModelKind::Ernie55, false),
        ] {
            let fixture = match affine {
                true => deepseek41_fixture::Fixture::with_affine_dense(64),
                false => deepseek41_fixture::Fixture::new().0,
            };
            let load = |mode, tag: &str| {
                EMBEDDING_TEST_POLICY.set(Some((mode, 1 << 20)));
                let shard = fixture.0.join(format!("{tag}.safetensors"));
                let mut model = match family {
                    ModelKind::DeepSeek41 =>
                        TextModel::load_deepseek41_for_test(&fixture.0, 1, None, Some(false)).unwrap(),
                    ModelKind::Inkling2 => TextModel::synthetic_inkling2_with_embedding(false, Some((&shard, mode))),
                    ModelKind::Ernie55 => TextModel::synthetic_ernie55_with_embedding(false, Some((&shard, mode))),
                    _ => unreachable!(),
                };
                model.ignore_live_host_pressure = true;
                model
            };
            let resident = load(StreamMode::Never, "resident");
            let auto = load(StreamMode::Auto, "standby");
            let always = load(StreamMode::Always, "active");
            let bytes = auto.resident_table_bytes();
            assert!(bytes > 0);
            assert_eq!(always.streamed_table_bytes(), resident.streamed_table_bytes() + bytes);
            assert!(!resident.has_standby_tables && resident.text_embedding.is_none());
            assert!(auto.has_standby_tables);
            assert!(!always.has_standby_tables);
            assert_eq!(always.resident_table_bytes(), 0);
            assert_eq!(weight_bytes(&always) + bytes, weight_bytes(&resident));
            assert_eq!(weight_bytes(&auto), weight_bytes(&resident));
            assert_eq!(always.loaded_weight_bytes, resident.loaded_weight_bytes);

            let (mut r, mut a, mut s) = (resident.session(128).unwrap(), auto.session(128).unwrap(), always.session(128).unwrap());
            let tokens = [4, 11, 3, 11, 7];
            let logits = bits(r.prefill(&tokens).unwrap());
            assert_eq!(bits(a.prefill(&tokens).unwrap()), logits);
            assert_eq!(bits(s.prefill(&tokens).unwrap()), logits);
            let engram = auto.deepseek_engram.as_ref().map(|e| e.rows.cache_memory()).unwrap_or_default();
            assert_eq!(auto.host_cache_memory(), Some(engram));
            if let Some(engram) = &always.deepseek_engram {
                let (limit, allocated) = engram.rows.cache_memory();
                let embed = always.text_embedding.as_ref().unwrap();
                assert_eq!(always.host_cache_memory(), Some((
                    limit + embed.cache_limit() as u64, allocated + embed.cache_allocated_bytes() as u64,
                )));
            }
            assert_eq!(auto.evict_resident_tables_bytes().unwrap(), bytes + engram.1);
            assert_eq!(auto.evict_resident_tables_bytes().unwrap(), 0);
            assert_eq!(weight_bytes(&auto) + bytes, weight_bytes(&resident));
            assert_eq!(auto.resident_table_bytes(), 0);
            let next = bits(r.decode(logits.0).unwrap());
            assert_eq!(bits(a.decode(logits.0).unwrap()), next);
            assert_eq!(bits(s.decode(logits.0).unwrap()), next);
            for token in [u32::MAX, resident.vocab_size as u32] {
                assert!(auto.session(128).unwrap().prefill(&[token]).is_err());
            }

            let tamper = load(StreamMode::Auto, "tamper");
            let corrupt = |name| fs::OpenOptions::new().append(true).open(fixture.0.join(name))
                .unwrap().write_all(&[1]).unwrap();
            if family == ModelKind::DeepSeek41 {
                corrupt("model.safetensors");
            } else {
                corrupt("tamper.safetensors");
                corrupt("active.safetensors");
            }
            assert!(tamper.verify_streaming_weights().is_ok());
            assert!(always.verify_streaming_weights().is_err());
            assert!(tamper.evict_resident_tables_bytes().is_err());
            assert_eq!(tamper.resident_table_bytes(), bytes);
        }
        EMBEDDING_TEST_POLICY.set(None);
        GGUF_TEST_MEMORY.set(None);
    }

    #[test]
    fn ernie55_dspark_streamed_and_evicted_embedding_matches_resident_single_and_batch() {
        const CHILD: &str = "VESPERFORGE_TEST_ERNIE55_DSPARK_EMBEDDING";
        if env::var_os(CHILD).is_none() {
            for batch in ["0", "1"] {
                let output = std::process::Command::new(env::current_exe().unwrap())
                    .args(["--exact", concat!("text::tests::",
                        "ernie55_dspark_streamed_and_evicted_embedding_matches_resident_single_and_batch")])
                    .env(CHILD, batch)
                    .env("VESPERFORGE_ERNIE55_BATCH_PROPOSE", batch)
                    .env("VESPERFORGE_COPY_DRAFT", "0")
                    .output()
                    .unwrap();
                let stdout = String::from_utf8_lossy(&output.stdout);
                let stderr = String::from_utf8_lossy(&output.stderr);
                assert!(output.status.success() && stdout.contains("1 passed"), "{stdout}\n{stderr}");
            }
            return;
        }

        let (fixture, _) = deepseek41_fixture::Fixture::new();
        let load = |name, mode| {
            TextModel::synthetic_ernie55_with_embedding(
                true, Some((&fixture.0.join(name), mode)),
            )
        };
        let resident = load("resident.safetensors", StreamMode::Never);
        let streamed = load("streamed.safetensors", StreamMode::Always);
        let bits = |out: TextOutput| {
            assert!(out.logits.iter().all(|v| v.is_finite()));
            (out.token_id, out.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>())
        };
        let run = |model: &TextModel, width, evict| {
            let mut sessions = (0..width).map(|_| model.session(128).unwrap()).collect::<Vec<_>>();
            let prefill = sessions.iter_mut().enumerate().map(|(lane, session)| {
                bits(session.prefill(&[4, 11, 3, 11, 7 + lane as u32]).unwrap())
            }).collect::<Vec<_>>();
            if evict {
                let bytes = model.resident_table_bytes();
                assert!(bytes > 0);
                assert_eq!(model.evict_resident_tables_bytes().unwrap(), bytes);
                assert_eq!(model.resident_table_bytes(), 0);
            }
            let first = prefill.iter().map(|out| out.0).collect::<Vec<_>>();
            let drafted = draft_run(model, &mut sessions, &first, 8);
            let expect_dspark = width == 1 || env::var_os(CHILD).unwrap() == "1";
            assert!(sessions.iter().all(|s| (s.dspark_stats().steps > 0) == expect_dspark));
            let decode = sessions.iter_mut().zip(&drafted.tokens).map(|(session, tokens)| {
                bits(session.decode(*tokens.last().unwrap()).unwrap())
            }).collect::<Vec<_>>();
            (prefill, drafted.tokens, decode)
        };
        for width in 1..=3 {
            let auto = load("standby.safetensors", StreamMode::Auto);
            let expected = run(&resident, width, false);
            assert_eq!(run(&auto, width, false), expected);
            assert_eq!(run(&auto, width, true), expected);
            assert_eq!(run(&streamed, width, false), expected);
        }
        for token in [u32::MAX, streamed.vocab_size as u32] {
            assert!(streamed.session(128).unwrap().prefill(&[token]).is_err());
        }
    }

    #[test]
    fn dual_decode_restores_the_nax_width_guard_on_error() {
        let fixture = bailing_fixture::session_fixture("dual-decode-guard", false, false);
        let model = TextModel::load(fixture.root()).unwrap();
        let mut session = model.session(64).unwrap();
        session.prefill(&[1, 3, 7]).unwrap();
        session.plan = Plan::C_VERIFY_NAX_QMV;
        session.guard_nax_width = true;

        assert!(session.dual_decode(u32::MAX, Plan::EXACT, None).is_err());
        assert_eq!(session.plan(), Plan::C_VERIFY_NAX_QMV);
        assert!(session.guards_nax_width());
    }

    #[test]
    fn sampled_batch_native_error_leaves_all_sessions_not_decode_ready() {
        let fixture = bailing_fixture::session_fixture("sampled-native-error", false, false);
        let model = TextModel::load(fixture.root()).unwrap();
        let mut first = model.session(64).unwrap();
        let mut second = model.session(64).unwrap();
        let first_seed = first.prefill(&[1, 3, 7]).unwrap().token_id;
        let second_seed = second.prefill(&[1, 3, 7, 1]).unwrap().token_id;
        assert!(first.is_decode_ready() && second.is_decode_ready());
        // Only the native session checks that this position matches the cache.
        second.next_position += 1;
        let spec = SamplingSpec {
            temperature: 0.7,
            ..SamplingSpec::default()
        };
        let err = model
            .decode_sampled_batch(
                &mut [(&mut first, first_seed), (&mut second, second_seed)],
                &[(&spec, None); 2],
            )
            .unwrap_err();
        assert_eq!(err.to_string(), "invalid Bailing token or position");
        assert!(!first.is_decode_ready() && !second.is_decode_ready());
        assert_eq!((first.consumed(), second.consumed()), (3, 4));
    }

    #[test]
    fn observed_mtp_rejects_bailing_without_touching_the_session() {
        let fixture = bailing_fixture::session_fixture("unsupported-mtp-readout", false, false);
        let model = TextModel::load(fixture.root()).unwrap();
        let mut session = model.session(64).unwrap();
        let seed = session.prefill(&[1, 3, 7]).unwrap().token_id;
        let consumed = session.consumed();
        let mut probabilities = [[0.0; MTP_VERIFY_ROWS]];
        let error = "observed MTP probabilities are unsupported for this model";
        let single = session.mtp_verify_observed(seed, seed, 2, Some(&mut probabilities[0]));
        assert_eq!(single.unwrap_err().to_string(), error);
        let batch = model.mtp_verify_batch_observed(&mut [(&mut session, seed, seed, 2)], Some(&mut probabilities));
        assert_eq!(batch.unwrap_err().to_string(), error);
        assert!(session.ready);
        assert_eq!(session.consumed(), consumed);
        assert_eq!(probabilities, [[0.0; MTP_VERIFY_ROWS]]);
    }

    #[test]
    fn dflash2_sampling_rejects_constraints_and_invalid_temperatures() {
        use crate::protocol::OutputContract;

        for (temperature, contract, allowed) in [
            (0.0, OutputContract::Unconstrained, true),
            (0.8, OutputContract::Unconstrained, true),
            (0.0, OutputContract::JsonObject, false),
            (0.8, OutputContract::JsonObject, false),
            (-1.0, OutputContract::Unconstrained, false),
            (f32::NAN, OutputContract::Unconstrained, false),
            (f32::INFINITY, OutputContract::Unconstrained, false),
        ] {
            let spec = SamplingSpec {
                temperature,
                top_p: 0.8,
                top_k: Some(24),
                contract,
                ..SamplingSpec::default()
            };
            assert_eq!(validate_dflash2_sampling(&spec, false).is_ok(), allowed);
        }
    }

    #[test]
    fn qwen27_dflash2_sampling_ffi_layout() {
        use std::mem::{align_of, offset_of, size_of};

        assert_eq!(size_of::<SampleParams>(), 40);
        assert_eq!(align_of::<SampleParams>(), 8);
        assert_eq!(offset_of!(SampleParams, abs_pos), 8);
        assert_eq!(offset_of!(SampleParams, flags), 28);
        assert_eq!(offset_of!(SampleParams, presence_penalty), 32);
        assert_eq!(offset_of!(SampleParams, padding), 36);
        assert_eq!(offset_of!(NativeDFlash2BatchLane, tok0), 8);
        assert_eq!(offset_of!(NativeDFlash2BatchLane, position), 12);
        assert_eq!(offset_of!(NativeDFlash2BatchLane, remaining_budget), 16);
        assert_eq!(offset_of!(NativeDFlash2BatchLane, sample), 24);
        assert_eq!(size_of::<NativeDFlash2BatchLane>(), 64);
    }

    #[test]
    fn presence_penalty_ignores_prompt_penalizes_outputs_and_matches_batch() {
        use crate::sampling::reference_sample;

        let fixture = bailing_fixture::session_fixture("presence-penalty", false, false);
        let model = TextModel::load(fixture.root()).unwrap();
        let prompt = [1u32, 3, 7, 1, 3];
        let words = model.vocab_size().div_ceil(32);

        // 1. Prefill first token is unaffected by presence_penalty (prompt tokens are never penalized).
        for temp in [0.0f32, 0.8] {
            let base_spec = SamplingSpec { temperature: temp, seed: 11, ..SamplingSpec::default() };
            let pen_spec = SamplingSpec { presence_penalty: 2.0, ..base_spec.clone() };
            let mut s_base = model.session(64).unwrap();
            let mut s_pen = model.session(64).unwrap();
            s_base.start_text_prefill(prompt.to_vec()).unwrap();
            s_pen.start_text_prefill(prompt.to_vec()).unwrap();
            let tok_base = loop {
                if let Some(tok) = s_base.prefill_step_sampled(&base_spec, None).unwrap() {
                    break tok;
                }
            };
            let tok_pen = loop {
                if let Some(tok) = s_pen.prefill_step_sampled(&pen_spec, None).unwrap() {
                    break tok;
                }
            };
            assert_eq!(tok_pen, tok_base, "prefill first token must not penalize prompt tokens (temp={temp})");
            assert!(s_pen.seen_output_words.is_empty(), "prefill must leave seen_output_words empty");
        }

        // 2. Decode penalizes committed output tokens only and matches reference_sample bit-for-bit.
        for (temp, penalty) in [(0.0f32, 2.0f32), (0.8f32, 1.5f32), (0.8f32, -1.25f32)] {
            let spec = SamplingSpec {
                temperature: temp,
                top_p: 0.95,
                seed: 29,
                presence_penalty: penalty,
                ..SamplingSpec::default()
            };
            let mut sampled = model.session(64).unwrap();
            let mut oracle = model.session(64).unwrap();
            sampled.start_text_prefill(prompt.to_vec()).unwrap();
            let mut tok = loop {
                if let Some(t) = sampled.prefill_step_sampled(&spec, None).unwrap() {
                    break t;
                }
            };
            let oracle_out = oracle.prefill(&prompt).unwrap();
            let first_ref = reference_sample(
                &oracle_out.logits,
                &SampleParams::new(&spec, prompt.len() as u64),
                None,
                None,
            ).unwrap();
            assert_eq!(tok, first_ref);

            let mut seen = vec![0u32; words];
            for _step in 0..4 {
                seen[(tok as usize) >> 5] |= 1u32 << (tok & 31);
                let abs_pos = oracle.consumed() as u64 + 1;
                let mut raw_out = oracle.output();
                oracle.decode_with_readout(tok, Readout::Logits(&mut raw_out), None, false).unwrap();
                let mut params = SampleParams::new(&spec, abs_pos);
                params.flags |= FLAG_SEEN;
                let want = reference_sample(&raw_out.logits, &params, None, Some(&seen)).unwrap();
                let got = sampled.decode_sampled(tok, &spec, None, None).unwrap();
                assert_eq!(got, want, "temp={temp} penalty={penalty} abs_pos={abs_pos}");
                tok = got;
            }
        }

        // 3. Multi-lane decode_sampled_batch matches single-stream decode_sampled bit-for-bit.
        let spec_a = SamplingSpec { temperature: 0.0, presence_penalty: 1.75, ..SamplingSpec::default() };
        let spec_b = SamplingSpec { temperature: 0.8, seed: 19, presence_penalty: -1.25, ..SamplingSpec::default() };
        let mut batch_a = model.session(64).unwrap();
        let mut batch_b = model.session(64).unwrap();
        let mut single_a = model.session(64).unwrap();
        let mut single_b = model.session(64).unwrap();
        let mut tok_a = batch_a.prefill(&[1, 3, 7]).unwrap().token_id;
        assert_eq!(single_a.prefill(&[1, 3, 7]).unwrap().token_id, tok_a);
        let mut tok_b = batch_b.prefill(&[2, 5, 4, 6]).unwrap().token_id;
        assert_eq!(single_b.prefill(&[2, 5, 4, 6]).unwrap().token_id, tok_b);
        for _step in 0..4 {
            let want_a = single_a.decode_sampled(tok_a, &spec_a, None, None).unwrap();
            let want_b = single_b.decode_sampled(tok_b, &spec_b, None, None).unwrap();
            let got = model.decode_sampled_batch(
                &mut [(&mut batch_a, tok_a), (&mut batch_b, tok_b)],
                &[(&spec_a, None), (&spec_b, None)],
            ).unwrap().into_iter().collect::<Result<Vec<_>, _>>().unwrap();
            assert_eq!(got, vec![want_a, want_b]);
            tok_a = got[0];
            tok_b = got[1];
        }

        // 4. Failed calls (bad mask length) must not pollute seen_output_words before retry.
        let bad_mask = vec![u32::MAX; words + 1];
        let spec_retry = SamplingSpec { temperature: 0.0, presence_penalty: 1.5, ..SamplingSpec::default() };
        let mut single_retry = model.session(64).unwrap();
        let mut single_clean = model.session(64).unwrap();
        let seed_r = single_retry.prefill(&[1, 3, 7]).unwrap().token_id;
        assert_eq!(single_clean.prefill(&[1, 3, 7]).unwrap().token_id, seed_r);
        let bogus_tok = (seed_r + 1) % model.vocab_size() as u32;
        assert!(single_retry.decode_sampled(bogus_tok, &spec_retry, Some(&bad_mask), None).is_err());
        assert!(single_retry.seen_output_words.is_empty(), "failed single decode must not mutate seen_output_words");
        let got_retry = single_retry.decode_sampled(seed_r, &spec_retry, None, None).unwrap();
        let got_clean = single_clean.decode_sampled(seed_r, &spec_retry, None, None).unwrap();
        assert_eq!(got_retry, got_clean);

        let mut ba = model.session(64).unwrap();
        let mut bb = model.session(64).unwrap();
        let mut ca = model.session(64).unwrap();
        let mut cb = model.session(64).unwrap();
        let sa = ba.prefill(&[1, 3, 7]).unwrap().token_id;
        let sb = bb.prefill(&[2, 5, 4]).unwrap().token_id;
        assert_eq!(ca.prefill(&[1, 3, 7]).unwrap().token_id, sa);
        assert_eq!(cb.prefill(&[2, 5, 4]).unwrap().token_id, sb);
        assert!(model.decode_sampled_batch(
            &mut [(&mut ba, bogus_tok), (&mut bb, bogus_tok)],
            &[(&spec_retry, None), (&spec_retry, Some(&bad_mask))],
        ).is_err());
        assert!(ba.seen_output_words.is_empty() && bb.seen_output_words.is_empty(),
            "failed batch decode must not mutate any lane's seen_output_words");
        let got_batch = model.decode_sampled_batch(
            &mut [(&mut ba, sa), (&mut bb, sb)],
            &[(&spec_retry, None), (&spec_retry, None)],
        ).unwrap().into_iter().collect::<Result<Vec<_>, _>>().unwrap();
        let got_clean_batch = model.decode_sampled_batch(
            &mut [(&mut ca, sa), (&mut cb, sb)],
            &[(&spec_retry, None), (&spec_retry, None)],
        ).unwrap().into_iter().collect::<Result<Vec<_>, _>>().unwrap();
        assert_eq!(got_batch, got_clean_batch);
    }

    #[test]
    fn seen_bit_undo_restores_empty_new_and_existing_bits() {
        let mut words: Vec<u32> = Vec::new();
        let undo_empty = record_seen_bit_undo(&mut words, 200, 130).unwrap();
        assert_eq!(words.len(), 7);
        assert_eq!(words[4], 1u32 << 2);
        undo_seen_bit(&mut words, undo_empty);
        assert!(words.is_empty());

        let _ = record_seen_bit_undo(&mut words, 200, 5).unwrap();
        let baseline = words.clone();
        let undo_new = record_seen_bit_undo(&mut words, 200, 130).unwrap();
        assert_eq!(words[0], 1u32 << 5);
        assert_eq!(words[4], 1u32 << 2);
        undo_seen_bit(&mut words, undo_new);
        assert_eq!(words, baseline);

        let undo_existing = record_seen_bit_undo(&mut words, 200, 5).unwrap();
        assert_eq!(words, baseline);
        undo_seen_bit(&mut words, undo_existing);
        assert_eq!(words, baseline);

        let undo_oob = record_seen_bit_undo(&mut words, 200, 200);
        assert!(undo_oob.is_none());
        assert_eq!(words, baseline);
    }

    #[test]
    fn deepseek_copy_batch_ffi_layout() {
        use std::mem::{align_of, offset_of, size_of};

        assert_eq!(size_of::<NativeDeepSeekCopyBatchLane>(), 16);
        assert_eq!(align_of::<NativeDeepSeekCopyBatchLane>(), 8);
        assert_eq!(offset_of!(NativeDeepSeekCopyBatchLane, session), 0);
        assert_eq!(offset_of!(NativeDeepSeekCopyBatchLane, token), 8);
        assert_eq!(offset_of!(NativeDeepSeekCopyBatchLane, max_emit), 12);

        assert_eq!(size_of::<DeepSeekCopyBatchStep>(), 80);
        assert_eq!(align_of::<DeepSeekCopyBatchStep>(), 4);
        assert_eq!(offset_of!(DeepSeekCopyBatchStep, emitted), 0);
        assert_eq!(offset_of!(DeepSeekCopyBatchStep, count), 64);
        assert_eq!(offset_of!(DeepSeekCopyBatchStep, drafted), 68);
        assert_eq!(offset_of!(DeepSeekCopyBatchStep, accepted), 72);
        assert_eq!(offset_of!(DeepSeekCopyBatchStep, nonfinite), 76);
    }

    #[test]
    fn deepseek_affine_engram_matches_fp8_prefill_and_decode() {
        let tokens: Vec<u32> = (0..257).map(|i| 9 + i % 101).collect();
        let trace = |fixture: &deepseek41_fixture::Fixture| {
            let model = TextModel::load_deepseek41_for_test(&fixture.0, 1, None, Some(false)).unwrap();
            let mut session = model.session(512).unwrap();
            session.set_plan(Plan::EXACT).unwrap();
            let prefill = session.prefill(&tokens).unwrap();
            let decode = session.decode(prefill.token_id).unwrap();
            [prefill, decode].map(|output| {
                assert!(output.logits.iter().all(|value| value.is_finite()));
                (output.token_id, output.logits.into_iter().map(f32::to_bits).collect::<Vec<_>>())
            })
        };

        let (fp8, _) = deepseek41_fixture::Fixture::new();
        let stock = trace(&fp8);
        fp8.write_equivalent_engram(None);
        let reference = trace(&fp8);
        for (stage, (patterned, stock)) in ["prefill", "decode"].into_iter().zip(reference.iter().zip(&stock)) {
            assert_ne!(patterned.1, stock.1, "{stage} logits must depend on the Engram data");
        }
        for bits in [4, 8] {
            let (affine, _) = deepseek41_fixture::Fixture::new();
            affine.write_equivalent_engram(Some(bits));
            let output = trace(&affine);
            for (stage, (actual, expected)) in ["prefill", "decode"].into_iter().zip(output.iter().zip(&reference)) {
                assert_eq!(actual, expected, "{bits}-bit affine Engram {stage} must match FP8 at 0 ULP");
            }
        }
    }

    #[test]
    fn deepseek_engram_prefill_lookahead_and_resident_scales_match_synchronous_logits() {
        unsafe extern "C" fn sync_engram(
            reader: *const c_void, table: u32, lanes: *const DeepSeekEngramLane, count: usize,
            _: bool, weights: *mut u8, scales: *mut u8, biases: *mut u8, mask: *mut u8,
            error: *mut c_char, capacity: usize,
        ) -> bool {
            let mut lanes = unsafe { std::slice::from_raw_parts(lanes, count) }.to_vec();
            for lane in &mut lanes {
                lane.next_rows = 0;
            }
            unsafe {
                deepseek_engram_read(
                    reader, table, lanes.as_ptr(), count, false, weights, scales, biases,
                    mask, error, capacity,
                )
            }
        }

        let (fixture, _) = deepseek41_fixture::Fixture::new();
        fixture.write_equivalent_engram(None);
        let mut model = TextModel::load_deepseek41_for_test(&fixture.0, 1, None, Some(false)).unwrap();
        model.ignore_live_host_pressure = true;
        let engram = model.deepseek_engram.as_deref().unwrap();
        let rows = &engram.rows;
        rows.evict_to(0);
        let digest = |hash: &[u8; 32]| u64::from_le_bytes(hash[..8].try_into().unwrap());
        let bind = |read, prefetch| unsafe {
            vf_dsv41_finish(
                model.native.as_ptr(), (engram as *const DeepSeekEngram).cast(), read, prefetch,
                digest(&model.source_weight_fingerprint.unwrap()),
                digest(&model.effective_weight_fingerprint), 0, 0,
            );
        };
        let tokens: Vec<_> = (0..(engram.prefill_rows * 2 + 7) as u32).map(|i| 9 + i % 101).collect();
        let trace = || {
            let mut session = model.session(tokens.len() + 32).unwrap();
            session.set_plan(Plan::EXACT).unwrap();
            let prefill = session.prefill(&tokens).unwrap();
            let decode = session.decode(prefill.token_id).unwrap();
            [prefill, decode].map(|output| {
                assert!(output.logits.iter().all(|value| value.is_finite()));
                (output.token_id, output.logits.into_iter().map(f32::to_bits).collect::<Vec<_>>())
            })
        };
        bind(sync_engram, None);
        let expected = trace();
        let cancelled = AtomicBool::new(true);
        assert_eq!(rows.load_fp8_scales(Some(&cancelled)).unwrap_err().kind(), std::io::ErrorKind::Interrupted);
        assert_eq!(rows.cache_memory(), (0, 0));
        rows.load_fp8_scales(None).unwrap();
        let scale_bytes = engram.row_counts.into_iter().sum::<u64>() * 8;
        assert_eq!(rows.cache_memory(), (scale_bytes, scale_bytes));
        bind(deepseek_engram_read, Some(deepseek_engram_prefetch));
        let before = rows.stats();
        assert_eq!(trace(), expected);
        assert_eq!(rows.cache_memory(), (scale_bytes, scale_bytes));
        assert!(rows.stats().prefetches_hit >= before.prefetches_hit + 6);
        assert_eq!(rows.evict_to(0), scale_bytes);
        assert_eq!(trace(), expected);
    }

    #[test]
    fn deepseek_engram_margin_prefill_holds_the_snapshot_point_after_restore() {
        let (fixture, _) = deepseek41_fixture::Fixture::new();
        fixture.write_equivalent_engram(None);
        let model = TextModel::load_deepseek41_for_test(&fixture.0, 1, None, Some(false)).unwrap();
        let rows = &model.deepseek_engram.as_ref().unwrap().rows;
        let tokens: Vec<u32> = (0..519).map(|i| 9 + i % 101).collect();
        let open = || {
            let mut session = model.session(1024).unwrap();
            session.set_plan(Plan::EXACT).unwrap();
            session
        };
        let snapshot = |session: &mut TextSession<'_>, end| {
            let ends: Vec<_> = (256..=end as u64).step_by(256).collect();
            let mut blocks = Vec::new();
            let mut anchor = Vec::new();
            session.export_snapshot(end, &ends, true, |record| {
                match record {
                    SnapshotRecord::Block { bytes, .. } => blocks.push(bytes.to_vec()),
                    SnapshotRecord::Anchor { bytes, .. } => anchor.extend_from_slice(bytes),
                }
                true
            }).unwrap();
            (blocks, anchor)
        };

        let mut prefix = open();
        prefix.start_text_prefill(tokens.clone()).unwrap();
        assert_eq!(prefix.prefill_step_greedy().unwrap(), None);
        let (blocks, anchor) = snapshot(&mut prefix, 256);
        drop(prefix);

        let mut resumed = open();
        let block_refs: Vec<_> = blocks.iter().map(Vec::as_slice).collect();
        resumed.start_text_prefill_restored(tokens.clone(), 256, &block_refs, &anchor).unwrap();
        // A short cohort dispatch leaves this lane off its canonical chunk grid.
        resumed.pending_prefill.as_mut().unwrap().stop = Some(504);
        assert_eq!(resumed.prefill_step_greedy().unwrap(), None);
        resumed.hold_snapshot_point();
        let pending = resumed.pending_prefill.as_ref().unwrap();
        assert_eq!((pending.cursor, pending.stop), (504, Some(512)));
        assert_eq!(pending.schedule.end(pending.cursor, tokens.len()), tokens.len());

        assert_eq!(resumed.prefill_step_greedy_with_margin().unwrap(), None);
        assert_eq!(resumed.snapshot_point(), Some(512));
        let (blocks, anchor) = snapshot(&mut resumed, 512);
        let before = rows.stats().prefetches_hit;
        let (seed, margin) = resumed.prefill_step_greedy_with_margin().unwrap().unwrap();
        assert_eq!(rows.stats().prefetches_hit, before + 2);

        let mut reference = open();
        let block_refs: Vec<_> = blocks.iter().map(Vec::as_slice).collect();
        reference.start_text_prefill_restored(tokens, 512, &block_refs, &anchor).unwrap();
        let pending = reference.pending_prefill.take().unwrap();
        let mut expected = reference.output();
        reference.forward(
            &pending.tokens[512..], &pending.positions[512..], &[], ForwardMode::Prefill,
            Readout::Logits(&mut expected),
        ).unwrap();
        assert_eq!(seed, expected.token_id);
        assert_eq!(margin.to_bits(), top_two_margin(&expected.logits).to_bits());
    }

    #[test]
    fn deepseek_affine8_dense_prefills_and_decodes() {
        let fixture = deepseek41_fixture::Fixture::with_affine_dense(64);
        let model = TextModel::load_deepseek41_for_test(&fixture.0, 1, None, Some(false)).unwrap();
        let mut session = model.session(128).unwrap();
        session.set_plan(Plan::EXACT).unwrap();
        let prefill = session.prefill(&[9, 13, 27, 41]).unwrap();
        let decode = session.decode(prefill.token_id).unwrap();
        for output in [prefill, decode] {
            assert_eq!(output.logits.len(), 256);
            assert!(output.logits.iter().all(|value| value.is_finite()));
            assert!(output.logits.iter().any(|&value| value != output.logits[0]));
            assert!(output.token_id < 256);
        }
    }

    #[test]
    fn deepseek_affine8_dense_rejects_a_one_row_shared_expert_gate() {
        for (want_dspark, base) in [(false, "layers.0"), (true, "mtp.0")] {
            let fixture = deepseek41_fixture::Fixture::with_affine_dense(if want_dspark { 64 } else { 1 });
            if want_dspark {
                fixture.add_dspark_with_shared_w1_rows(false, 1);
            }
            let err = TextModel::load_deepseek41_for_test(&fixture.0, 1, None, Some(want_dspark))
                .err()
                .expect("a one-row shared expert gate must fail at load");
            let message = err.to_string();
            assert!(message.contains("shape") && message.ends_with(&format!("{base}.ffn.shared_experts.w1")), "{message}");
        }
    }

    #[test]
    fn deepseek_wide_sampled_decode_matches_independent_sessions() {
        let (fixture, _) = deepseek41_fixture::Fixture::new();
        let model = TextModel::load_deepseek41_for_test(&fixture.0, 32, None, None).unwrap();
        let sampling = SamplingSpec { temperature: 0.9, top_k: Some(12), seed: 31, ..SamplingSpec::default() };
        for width in [8, 16, 32] {
            let mut sessions = Vec::with_capacity(width);
            let mut expected = Vec::with_capacity(width);
            for lane in 0..width {
                let prompt: Vec<_> = (10 + lane as u32..35 + lane as u32).collect();
                let mut batched = model.session(128).unwrap();
                let mut reference = model.session(128).unwrap();
                let token = batched.prefill(&prompt).unwrap().token_id;
                assert_eq!(reference.prefill(&prompt).unwrap().token_id, token);
                expected.push(reference.decode_sampled(token, &sampling, None, None).unwrap());
                sessions.push((batched, token));
            }
            let mut lanes: Vec<_> = sessions.iter_mut().map(|(session, token)| (session, *token)).collect();
            let readouts = vec![(&sampling, None); width];
            let actual = model.decode_sampled_batch(&mut lanes, &readouts).unwrap()
                .into_iter().collect::<Result<Vec<_>, _>>().unwrap();
            assert_eq!(actual, expected);
            assert!(sessions.iter().all(|(session, _)| session.consumed() == 26));
        }
    }

    #[test]
    fn deepseek_engram_prefetch_tracks_both_tables_across_decode_and_ragged_prefill() {
        for affine_bits in [None, Some(4)] {
            let (fixture, _) = deepseek41_fixture::Fixture::new();
            fixture.write_equivalent_engram(affine_bits);
            let pinned = DeepSeek41Manifest::inspect_pinned(&fixture.0, false).unwrap();
            let config = &pinned.manifest.config;
            let image = config.image_token_id();
            let hasher = DeepSeek41EngramHasher::from_tokenizer(
                &fixture.0.join("tokenizer.json"), config.vocab_size, config.engram_compressed_vocab_size,
            ).unwrap().with_image_token_id(image);
            let mut engram = DeepSeekEngram::open_pinned_with_hasher(
                &fixture.0, &pinned.manifest, &pinned.files, hasher, 2,
            ).unwrap();
            engram.rows.evict_to(0);

            let history = [3i32, 4, 5];
            let history_image = [0u8, 1, 0];
            let single = [7u32];
            let draft = [8u32, 11, 12, image, 13, 8];
            let lanes = [&single[..], &draft[..]].map(|tokens| DeepSeekEngramLane {
                tokens: tokens.as_ptr().cast(),
                rows: tokens.len(),
                history: history.as_ptr(),
                history_image: history_image.as_ptr(),
                next_tokens: std::ptr::null(),
                next_rows: 0,
            });
            let read = |engram: &DeepSeekEngram, table, lanes: &[DeepSeekEngramLane], prefill| {
                let tokens: usize = lanes.iter().map(|lane| lane.rows).sum();
                let (weight, scale, bias) = match engram.format {
                    EngramFormat::Fp8 => (256, 8, 0),
                    EngramFormat::Affine { bits, group_size } => {
                        let params = 512 / group_size as usize;
                        (32 * bits as usize, params, params)
                    }
                };
                let mut weights = vec![0; 24 * tokens * weight];
                let mut scales = vec![0; 24 * tokens * scale];
                let mut biases = vec![0; 24 * tokens * bias];
                let mut mask = vec![0; tokens];
                let mut error = [0; 512];
                assert!(unsafe {
                    deepseek_engram_read(
                        (engram as *const DeepSeekEngram).cast(), table, lanes.as_ptr(), lanes.len(), prefill,
                        weights.as_mut_ptr(), scales.as_mut_ptr(), biases.as_mut_ptr(), mask.as_mut_ptr(),
                        error.as_mut_ptr(), error.len(),
                    )
                }, "{}", unsafe { std::ffi::CStr::from_ptr(error.as_ptr()) }.to_string_lossy());
                (weights, scales, biases, mask)
            };
            let prefetch = |engram: &DeepSeekEngram, lanes: &[DeepSeekEngramLane]| unsafe {
                deepseek_engram_prefetch(
                    (engram as *const DeepSeekEngram).cast(), 0, lanes.as_ptr(), lanes.len(), false,
                );
            };

            prefetch(&engram, &lanes);
            assert_eq!(engram.rows.stats().prefetches_launched, 0);
            let mut prefill_lanes = lanes;
            prefill_lanes[1].next_tokens = single.as_ptr();
            prefill_lanes[1].next_rows = single.len();
            let tick = engram.begin_decode();
            prefetch(&engram, &prefill_lanes);
            let reader = (&engram as *const DeepSeekEngram).cast();
            unsafe {
                deepseek_engram_prefetch(std::ptr::null(), 0, lanes.as_ptr(), lanes.len(), false);
                deepseek_engram_prefetch(reader, 0, std::ptr::null(), lanes.len(), false);
                deepseek_engram_prefetch(reader, 0, lanes.as_ptr(), 0, false);
                deepseek_engram_prefetch(
                    reader, 0, lanes.as_ptr(),
                    isize::MAX as usize / std::mem::size_of::<DeepSeekEngramLane>() + 1, false,
                );
            }
            let lane = lanes[0];
            for invalid in [
                DeepSeekEngramLane { rows: 0, ..lane },
                DeepSeekEngramLane { tokens: std::ptr::null(), ..lane },
                DeepSeekEngramLane { history: std::ptr::null(), ..lane },
                DeepSeekEngramLane { history_image: std::ptr::null(), ..lane },
                DeepSeekEngramLane { rows: i32::MAX as usize, ..lane },
            ] {
                prefetch(&engram, &[lanes[1], invalid]);
            }
            assert_eq!(engram.rows.stats().prefetches_launched, 0);
            drop(tick);

            for count in [1, 2] {
                let lanes = &lanes[..count];
                let [first_key, key] = [0, 1].map(|table| {
                    [&single[..], &draft[..]][..count].iter()
                        .flat_map(|tokens| engram.hash(table, tokens, [Some(3), None, Some(5)]))
                        .collect::<Vec<_>>()
                });
                let sync_first = read(&engram, 0, lanes, false);
                let sync_second = read(&engram, 1, lanes, false);
                let next_generation = engram.generation.load(Ordering::Relaxed) + 1;

                // An aborted decode must preserve lookahead owned by prefill.
                engram.rows.prefetch(0, next_generation, &first_key).unwrap();
                drop(engram.begin_decode());
                let aborted = engram.begin_decode();
                let before = engram.rows.stats();
                prefetch(&engram, lanes);
                assert_eq!(engram.rows.stats().prefetches_launched, before.prefetches_launched);
                drop(aborted);
                assert_eq!(read(&engram, 0, lanes, false), sync_first);
                assert_eq!(engram.rows.stats().prefetches_hit, before.prefetches_hit + 1);
                let next_generation = next_generation + 1;

                // An early exit leaves the generation unchanged. The next read must miss.
                let aborted = engram.begin_decode();
                prefetch(&engram, lanes);
                assert!(engram.rows.wait_for_row_prefetch(0, next_generation, &first_key));
                drop(aborted);
                assert_eq!(engram.generation.load(Ordering::Relaxed) + 1, next_generation);
                assert!(!engram.rows.wait_for_row_prefetch(0, next_generation, &first_key));
                let before = engram.rows.stats();
                assert_eq!(read(&engram, 0, lanes, false), sync_first);
                assert_eq!(engram.rows.stats().prefetches_hit, before.prefetches_hit);

                let tick = engram.begin_decode();
                let before = engram.rows.stats();
                prefetch(&engram, lanes);
                let generation = next_generation + 1;
                assert!(engram.rows.wait_for_row_prefetch(0, generation, &first_key));
                assert_eq!(engram.rows.stats().prefetches_launched, before.prefetches_launched + 1);
                assert_eq!(read(&engram, 0, lanes, false), sync_first);
                assert_eq!(engram.generation.load(Ordering::Relaxed), generation);
                assert_eq!(engram.rows.stats().prefetches_hit, before.prefetches_hit + 1);
                // The worker must complete while the graph is still between table callbacks.
                assert!(engram.rows.wait_for_row_prefetch(1, generation, &key));
                let preads = engram.rows.pread_calls();
                assert_eq!(read(&engram, 1, lanes, false), sync_second);
                assert_eq!(engram.rows.pread_calls(), preads);
                assert_eq!(engram.rows.stats().prefetches_hit, before.prefetches_hit + 2);
                drop(tick);

                // A decode can exit after the first callback. Its second-table slot is discarded.
                let aborted = engram.begin_decode();
                read(&engram, 0, lanes, false);
                let generation = engram.generation.load(Ordering::Relaxed);
                assert!(engram.rows.wait_for_row_prefetch(1, generation, &key));
                drop(aborted);
                assert!(!engram.rows.wait_for_row_prefetch(1, generation, &key));

                // Preserve a prefill lookahead already queued for this generation.
                let lookahead = generation + 1;
                let other_key = [key[0]];
                engram.rows.prefetch(1, lookahead, &other_key).unwrap();
                let tick = engram.begin_decode();
                read(&engram, 0, lanes, false);
                assert!(engram.rows.wait_for_row_prefetch(1, lookahead, &other_key));
                assert_eq!(read(&engram, 1, lanes, false), sync_second);
                drop(tick);
            }

            // The second lane continues across a chunk boundary, including image history.
            // The first lane drops out, then rejoins in a different position.
            let next = [17u32, image, 18];
            let next_history = [image as i32, 13, 8];
            let next_images = [1, 0, 0];
            let next_lane = DeepSeekEngramLane {
                tokens: next.as_ptr().cast(),
                rows: next.len(),
                history: next_history.as_ptr(),
                history_image: next_images.as_ptr(),
                ..lanes[1]
            };
            let sync = [0, 1].map(|table| read(&engram, table, &[next_lane], false));
            let next_keys = [0, 1].map(|table| {
                engram.hash(table, &next, [None, Some(13), Some(8)]).collect::<Vec<_>>()
            });
            let [key0, key1] = [0, 1].map(|table| {
                [&single[..], &draft[..]].iter()
                    .flat_map(|tokens| engram.hash(table, tokens, [Some(3), None, Some(5)]))
                    .collect::<Vec<_>>()
            });

            let mut chunk = lanes;
            chunk[1].next_tokens = next.as_ptr();
            chunk[1].next_rows = next.len();
            let g = engram.generation.load(Ordering::Relaxed) + 1;
            unsafe { deepseek_engram_prefetch(reader, 0, chunk.as_ptr(), chunk.len(), true) };
            assert!(engram.rows.wait_for_row_prefetch(0, g, &key0));
            read(&engram, 0, &chunk, true);
            assert!(engram.rows.wait_for_row_prefetch(1, g, &key1));
            assert!(engram.rows.wait_for_row_prefetch(0, g + 1, &next_keys[0]));
            read(&engram, 1, &chunk, true);
            assert!(engram.rows.wait_for_row_prefetch(1, g + 1, &next_keys[1]));

            let before = engram.rows.stats();
            assert_eq!(read(&engram, 0, &[next_lane], true), sync[0]);
            assert_eq!(engram.rows.stats().prefetches_launched, before.prefetches_launched);
            assert_eq!(read(&engram, 1, &[next_lane], true), sync[1]);
            assert_eq!(engram.rows.stats().prefetches_hit, before.prefetches_hit + 2);

            let changed = [lanes[1], lanes[0]];
            let reference = [0, 1].map(|table| read(&engram, table, &changed, false));
            read(&engram, 0, &chunk, true);
            read(&engram, 1, &chunk, true);
            let mismatched = engram.rows.stats();
            assert_eq!(read(&engram, 0, &changed, true), reference[0]);
            assert_eq!(read(&engram, 1, &changed, true), reference[1]);
            assert_eq!(engram.rows.stats().prefetches_hit, mismatched.prefetches_hit);

            read(&engram, 0, &chunk, true);
            read(&engram, 1, &chunk, true);
            let abandoned = engram.generation.load(Ordering::Relaxed) + 1;
            engram.cancel();
            for (table, key) in next_keys.iter().enumerate() {
                assert!(!engram.rows.wait_for_row_prefetch(table as u32, abandoned, key));
                assert!(engram.rows.fetch_rows_ordered(table as u32, abandoned, key).is_err());
            }
            assert_eq!(read(&engram, 0, &[next_lane], true), sync[0]);
            assert_eq!(read(&engram, 1, &[next_lane], true), sync[1]);

            let specs = pinned.manifest.engram_table_specs();
            engram.rows = RowTableReader::with_cache_budget(&specs[..1], 0).unwrap();
            let sync_first = read(&engram, 0, &lanes, false);
            engram.row_counts[1] = 0;
            let _tick = engram.begin_decode();
            assert_eq!(read(&engram, 0, &lanes, false), sync_first);
        }
    }

    #[test]
    fn deepseek_zero_draft_error_keeps_wide_sessions_ready_for_retry() {
        unsafe extern "C" fn fail_engram(
            _: *const c_void, _: u32, _: *const DeepSeekEngramLane, _: usize, _: bool, _: *mut u8,
            _: *mut u8, _: *mut u8, _: *mut u8, error: *mut c_char, capacity: usize,
        ) -> bool {
            let message = b"test Engram read failure\0";
            if capacity >= message.len() {
                unsafe { std::ptr::copy_nonoverlapping(message.as_ptr(), error.cast(), message.len()) };
            }
            false
        }

        let (fixture, _) = deepseek41_fixture::Fixture::new();
        fixture.add_dspark(false);
        let model = TextModel::load_deepseek41_for_test(&fixture.0, 32, None, Some(true)).unwrap();
        let mut batch = Vec::new();
        let mut reference = Vec::new();
        let mut seeds = Vec::new();
        for slot in 0..32 {
            let prompt: Vec<u32> = (10 + slot..30 + slot).collect();
            let mut session = model.session(64).unwrap();
            let mut serial = model.session(64).unwrap();
            let seed = session.prefill(&prompt).unwrap().token_id;
            assert_eq!(serial.prefill(&prompt).unwrap().token_id, seed);
            assert!(session.deepseek_dspark_stats().dspark_loaded);
            batch.push(session);
            reference.push(serial);
            seeds.push(seed);
        }

        let digest = |hash: &[u8; 32]| u64::from_le_bytes(hash[..8].try_into().unwrap());
        let engram = model.deepseek_engram.as_deref().unwrap();
        let (bits, group_size) = engram.affine_params();
        let bind_reader = |read| unsafe {
            vf_dsv41_finish(
                model.native.as_ptr(), (engram as *const DeepSeekEngram).cast(), read,
                Some(deepseek_engram_prefetch),
                digest(&model.source_weight_fingerprint.unwrap()),
                digest(&model.effective_weight_fingerprint), bits, group_size,
            );
        };
        let mut lanes: Vec<_> = batch.iter_mut().zip(&seeds).map(|(lane, &seed)| (lane, seed, 1)).collect();
        bind_reader(fail_engram);
        let failure = model.decode_copy_batch(&mut lanes);
        bind_reader(deepseek_engram_read);
        assert_eq!(failure.err().unwrap().to_string(), "test Engram read failure");
        assert!(lanes.iter().all(|(lane, _, _)| lane.is_decode_ready() && lane.consumed() == 20));

        let steps = model.decode_copy_batch(&mut lanes).unwrap();
        assert_eq!(steps.len(), 32);
        for (((session, seed, _), serial), step) in lanes.into_iter().zip(reference.iter_mut()).zip(steps) {
            let expected = serial.decode(seed).unwrap().token_id;
            assert_eq!(step.committed(), &[expected]);
            let expected = serial.decode(expected).unwrap().logits;
            let actual = session.decode(step.committed()[0]).unwrap().logits;
            assert!(actual.iter().map(|v| v.to_bits()).eq(expected.iter().map(|v| v.to_bits())));
        }
    }

    #[test]
    fn deepseek_copy_batch_shares_rows_and_matches_serial_decode() {
        let (fixture, _) = super::deepseek41_fixture::Fixture::new();
        let model = TextModel::load_deepseek41_for_test(&fixture.0, 4, None, None).unwrap();
        let prompt: Vec<u32> = (32..=47).chain([64, 65, 66, 67]).chain(32..47).collect();
        let make_lane = || {
            let mut lane = model.session(128).unwrap();
            lane.set_precision_mode(PrecisionMode::Exact);
            lane.prefill(&prompt).unwrap();
            lane
        };
        let mut actual: Vec<_> = (0..4).map(|_| make_lane()).collect();
        let mut serial: Vec<_> = (0..4).map(|_| make_lane()).collect();

        for (anchor, expected_drafts) in [(47, 3), (99, 0)] {
            let mut lanes: Vec<_> = actual
                .iter_mut()
                .enumerate()
                .map(|(i, session)| (session, anchor, if i == 3 { 1 } else { 3 }))
                .collect();
            let steps = model.decode_copy_batch(&mut lanes).unwrap();
            assert_eq!(
                steps.iter().map(|step| step.drafted).sum::<u32>(),
                expected_drafts
            );
            assert!(steps.iter().all(|step| step.drafted <= 1));
            assert_eq!(steps[3].drafted, 0);
            assert_eq!(steps[3].count, 1);

            for ((session, step), reference) in actual.iter_mut().zip(steps).zip(&mut serial) {
                let mut token = anchor;
                for &expected in step.committed() {
                    token = reference.decode(token).unwrap().token_id;
                    assert_eq!(token, expected);
                }
                assert_eq!(session.consumed, reference.consumed);
                assert_eq!(session.next_position, reference.next_position);
            }
        }
        for (session, reference) in actual.iter_mut().zip(&mut serial) {
            let actual = session.decode(111).unwrap();
            let serial = reference.decode(111).unwrap();
            assert_eq!(actual.token_id, serial.token_id);
            assert!(
                actual
                    .logits
                    .iter()
                    .zip(&serial.logits)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
    }

    #[test]
    fn deepseek_copy_batch_borrows_rows_for_spliced_dspark_drafts() {
        const CHILD: &str = "VESPERFORGE_TEST_DSV41_EXPANDED_BATCH";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "text::tests::deepseek_copy_batch_borrows_rows_for_spliced_dspark_drafts", "--nocapture"])
                .env(CHILD, "1")
                .env("VESPERFORGE_DSV41_DSPARK_BATCH_K", "3")
                .env("VESPERFORGE_DSV41_DSPARK_CONF", "0")
                .env("VESPERFORGE_DSV41_DSPARK", "1")
                .env("VESPERFORGE_DSV41_COPY_BATCH", "1")
                .env("VESPERFORGE_DSV41_COPY_BATCH_NGRAM", "6")
                .env("VESPERFORGE_DSV41_COPY_NGRAM", "3")
                .env("VESPERFORGE_DSV41_COPY_EXT_MAX", "15")
                .env_remove("VESPERFORGE_DSV41_COPY_DRAFT_K")
                .env_remove("VESPERFORGE_MTP")
                .output()
                .unwrap();
            assert_child_passed(
                &output,
                "text::tests::deepseek_copy_batch_borrows_rows_for_spliced_dspark_drafts",
            );
            return;
        }

        let (fixture, _) = deepseek41_fixture::Fixture::new();
        fixture.add_dspark_with_constant_draft(70);
        let anchor = 24;
        // The four-token match misses the unanchored six-token lookup. Three
        // neural drafts confirm the splice and leave eleven later history rows.
        let splice_prompt: Vec<u32> = [20, 21, 22, 23, anchor, 70, 70, 70, 70]
            .into_iter().chain(80..91).chain(100..117).chain([21, 22, 23]).collect();
        let copy_prompt: Vec<u32> = (13..=anchor).chain(80..94).chain(100..103).chain(13..anchor).collect();
        let model = TextModel::load_deepseek41_for_test(&fixture.0, 4, None, Some(true)).unwrap();
        for (prompt, active, pure_copy) in [(&splice_prompt, 2, false), (&splice_prompt, 1, false), (&copy_prompt, 1, true)] {
            let make_lane = || {
                let mut lane = model.session(128).unwrap();
                lane.set_precision_mode(PrecisionMode::Exact);
                lane.prefill(prompt).unwrap();
                lane
            };
            for width in 2..=4 {
                let mut actual: Vec<_> = (0..width).map(|_| make_lane()).collect();
                let mut reference: Vec<_> = (0..width).map(|_| make_lane()).collect();
                let mut lanes: Vec<_> = actual.iter_mut().enumerate()
                    .map(|(i, session)| (session, anchor, if i < active { 16 } else { 1 }))
                    .collect();
                let steps = model.decode_copy_batch(&mut lanes).unwrap();
                let rows = if pure_copy { width + 8 } else { 16 };
                assert_eq!(steps.iter().map(DeepSeekCopyBatchStep::verify_rows).sum::<usize>(), rows);
                assert!(steps[..active].iter().all(|step| step.drafted >= 6));
                assert!(steps[active..].iter().all(|step| step.drafted == 0));
                for ((session, step), serial) in actual.iter_mut().zip(&steps).zip(&mut reference) {
                    let mut token = anchor;
                    for &emitted in step.committed() {
                        token = serial.decode(token).unwrap().token_id;
                        assert_eq!(token, emitted);
                    }
                    assert_eq!(session.consumed(), serial.consumed());
                    let got = session.decode(token).unwrap();
                    let expected = serial.decode(token).unwrap();
                    assert_eq!(got.token_id, expected.token_id);
                    assert!(got.logits.iter().map(|v| v.to_bits()).eq(expected.logits.iter().map(|v| v.to_bits())));
                }
            }
        }
    }

    #[test]
    fn dflash2_batch_plan_protects_exact_sessions() {
        let exact = Plan::EXACT;
        let qmm = Plan::C_QWEN_DFLASH_QMM;
        let sdpa = Plan::C_VERIFY_NAX_SDPA;
        let stacked = Plan::DFLASH2_NAX_VERIFY;
        for (plans, expected) in [
            (&[exact][..], exact),
            (&[exact, exact][..], exact),
            (&[exact, qmm][..], exact),
            (&[qmm, exact, qmm][..], exact),
            (&[qmm][..], qmm),
            (&[qmm, qmm][..], qmm),
            (&[sdpa, sdpa][..], sdpa),
            (&[sdpa, qmm][..], exact),
            (&[sdpa, exact][..], exact),
            (&[stacked][..], stacked),
            (&[stacked, sdpa][..], exact),
        ] {
            assert_eq!(dflash2_batch_plan(plans.iter().copied()), expected);
        }
    }

    // Geometry and representative affine overrides from mlx-community's oQ4e-mtp
    // config at 1818a053e7a73515b84be7661dd628c4db7e375f.
    const QWEN4_CONFIG: &str = r#"{
            "model_type":"qwen4_moe",
            "eos_token_id":[248046,248044],
            "vision_config":{"spatial_merge_size":2,"out_hidden_size":2048},
            "text_config":{
                "eos_token_id":248044,
                "hc_count":4,
                "hc_lowrank":256,
                "head_dim":256,
                "heads_per_ngram":8,
                "hidden_size":2048,
                "indexer_budget":2048,
                "indexer_compress_ratio":4,
                "indexer_head_dim":128,
                "indexer_kv_heads":1,
                "indexer_n_heads":4,
                "linear_conv_kernel_dim":4,
                "linear_key_head_dim":128,
                "linear_num_key_heads":16,
                "linear_num_value_heads":32,
                "linear_value_head_dim":128,
                "make_ngram_vocab_size_divisible_by":512,
                "max_position_embeddings":1048576,
                "model_type":"qwen4_moe_text",
                "moe_intermediate_size":512,
                "ngram_size":3,
                "ngram_vocab_size_base":10000000,
                "num_attention_heads":16,
                "num_experts":256,
                "num_experts_per_tok":8,
                "num_hidden_layers":40,
                "num_key_value_heads":2,
                "ple_conv_kernel_size":4,
                "ple_embed_dim":2048,
                "ple_layer_ids":[2],
                "rms_norm_eps":1e-06,
                "rope_parameters":{"mrope_interleaved":true,"mrope_section":[11,11,10],"partial_rotary_factor":0.25,"rope_theta":10000000,"type":"default"},
                "shared_expert_intermediate_size":512,
                "split_ngram_parts":128,
                "tie_word_embeddings":false,
                "vocab_size":248320,
                "layer_types":[
                    "linear_attention","linear_attention","linear_attention","full_attention",
                    "linear_attention","linear_attention","linear_attention","full_attention",
                    "linear_attention","linear_attention","linear_attention","full_attention",
                    "linear_attention","linear_attention","linear_attention","full_attention",
                    "linear_attention","linear_attention","linear_attention","full_attention",
                    "linear_attention","linear_attention","linear_attention","full_attention",
                    "linear_attention","linear_attention","linear_attention","full_attention",
                    "linear_attention","linear_attention","linear_attention","full_attention",
                    "linear_attention","linear_attention","linear_attention","full_attention",
                    "linear_attention","linear_attention","linear_attention","full_attention"
                ]
            },
            "quantization":{
                "group_size":64,
                "bits":4,
                "mode":"affine",
                "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0":{"bits":4,"group_size":32,"mode":"affine"},
                "language_model.lm_head":{"bits":6,"group_size":64,"mode":"affine"},
                "mtp.layers.0.mlp.shared_expert.up_proj":{"bits":8,"group_size":128,"mode":"affine"},
                "mtp.layers.0.self_attn.o_proj":{"bits":8,"group_size":64,"mode":"affine"}
            }
        }"#;

    fn check_qwen4_config(cfg: &Config) {
        let family = cfg.family().unwrap();
        assert_eq!(family.kind(), ModelKind::Qwen4Moe35B);
        let plan = cfg.layer_plan(family).unwrap();
        assert_eq!(plan.len(), 40);
        assert_eq!(&plan[..4], [1, 3, 1, 0]);
        assert_eq!(plan.iter().filter(|&&flags| flags & 2 != 0).count(), 1);
        assert_eq!(plan.iter().filter(|&&flags| flags & 1 == 0).count(), 10);
        assert_eq!(cfg.primary_eos().unwrap(), 248044);
        let text = &cfg.text_config;
        assert_eq!(text.max_position_embeddings, 1_048_576);
        assert!(text.norm_topk_prob);
        assert!(!text.rope_parameters.yarn_4x(text.max_position_embeddings));
        assert_eq!(text.flash.ple_head_width(), 128);
    }

    #[test]
    fn deepseek41_rejects_weight_bytes_changed_after_admission() {
        let (fixture, _) = super::deepseek41_fixture::Fixture::new();
        fixture.add_dspark(false);
        let manifest = DeepSeek41Manifest::inspect(&fixture.0, true).unwrap();
        let result = TextModel::load_deepseek41_admitted(
            &fixture.0, 1, true, manifest.trunk_bytes(), false,
        );
        assert!(result.err().unwrap().to_string().contains("changed after memory planning"));
    }

    #[test]
    fn dense_mtp_auto_detects_and_filters_hf_and_mlx_head_names() {
        use crate::load_policy::ModelLoad;
        let path = std::env::temp_dir().join(format!("vf-dense-mtp-names-{}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        let raw = serde_json::json!({"model_type": "qwen3_5"});
        let auto = ModelLoad::AutoMtp { dense: true, flash: true };
        let index = path.join("model.safetensors.index.json");
        for root in ["mtp.", "language_model.mtp.", "model.mtp.", "model.language_model.mtp."] {
            let fc = format!("{root}fc.weight");
            let head = format!("{root}layers.0.self_attn.q_proj.weight");
            let write = |name: &str| {
                let value = serde_json::json!({"weight_map": { (name): "model.safetensors" }});
                fs::write(&index, value.to_string()).unwrap();
            };
            write(&fc);
            assert!(resolves_mtp(&path, &raw, auto, None));
            assert!(!resolves_mtp(&path, &raw, ModelLoad::Plain, None));
            assert!(checkpoint_accepts(&raw, true)(&fc));
            assert!(checkpoint_accepts(&raw, true)(&head));
            assert!(!checkpoint_accepts(&raw, false)(&fc));
            assert!(!checkpoint_accepts(&raw, false)(&head));
            write(&format!("other.{fc}"));
            assert!(!resolves_mtp(&path, &raw, auto, None));
            assert!(!checkpoint_accepts(&raw, true)(&format!("other.{fc}")));
        }
        fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn single_safetensors_detects_dense_and_flash_mtp_from_header() {
        use crate::load_policy::ModelLoad;
        let path = std::env::temp_dir().join(format!("vf-single-mtp-{}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        let single = path.join("model.safetensors");
        let auto = ModelLoad::AutoMtp { dense: true, flash: true };
        for (family, projection) in [("qwen3_5", "fc.weight"), ("qwen4_moe", "fc_embedding.weight")] {
            let raw = serde_json::json!({"model_type": family});
            let name = format!("model.language_model.mtp.{projection}");
            let write = |name: &str| {
                let header = serde_json::json!({
                    (name): {"dtype": "BF16", "shape": [1, 1], "data_offsets": [0, 2]}
                }).to_string();
                let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
                bytes.extend(header.as_bytes());
                bytes.extend([0, 0]);
                fs::write(&single, bytes).unwrap();
            };
            write(&format!("other.{name}"));
            assert!(!resolves_mtp(&path, &raw, auto, None));
            write(&name);
            assert!(resolves_mtp(&path, &raw, auto, None));
            assert!(!resolves_mtp(&path, &raw, ModelLoad::Plain, None));
        }
        let index = path.join("model.safetensors.index.json");
        fs::write(index, "{}").unwrap();
        assert!(!resolves_mtp(&path, &serde_json::json!({"model_type": "qwen4_moe"}), auto, None));
        fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn qwen4_checkpoint_geometry_and_mixed_quantization() {
        let fixture = env::var_os("VESPERFORGE_TEST_QWEN4_CONFIG");
        let raw = fixture.as_ref().map_or_else(
            || QWEN4_CONFIG.to_owned(),
            |path| fs::read_to_string(path).unwrap(),
        );
        let cfg: Config = serde_json::from_str(&raw).unwrap();
        check_qwen4_config(&cfg);
        assert_eq!(cfg.eos_token_id.as_ref().unwrap().as_slice(), [248046, 248044]);

        let quant = Quantization::from_config(&serde_json::from_str(&raw).unwrap()).unwrap();
        assert_eq!(quant.defaults, Some(QuantSpec::affine(64, 4)));
        if fixture.is_some() {
            assert_eq!(quant.overrides.len(), 753);
        }
        for spec in quant.overrides.values() {
            spec.unwrap().validate().unwrap();
        }
        let ple = format!("{}0", ple::prefix(1));
        for (name, group_size, bits) in [
            (ple.as_str(), 32, 4),
            ("language_model.lm_head", 64, 6),
            ("mtp.layers.0.self_attn.o_proj", 64, 8),
            ("mtp.layers.0.mlp.shared_expert.up_proj", 128, 8),
        ] {
            assert_eq!(quant.resolve(name), Some(QuantSpec::affine(group_size, bits)));
        }
    }

    #[test]
    fn qwen4_bf16_without_quantization_and_rope_type_alias() {
        let mut raw: serde_json::Value = serde_json::from_str(QWEN4_CONFIG).unwrap();
        raw.as_object_mut().unwrap().remove("quantization");
        raw["eos_token_id"] = 248046.into();
        raw["text_config"]["eos_token_id"] = serde_json::json!([248044, 248046]);
        let rope = raw["text_config"]["rope_parameters"].as_object_mut().unwrap();
        let kind = rope.remove("type").unwrap();
        rope.insert("rope_type".into(), kind);
        let cfg: Config = serde_json::from_value(raw.clone()).unwrap();
        check_qwen4_config(&cfg);
        let quant = Quantization::from_config(&raw).unwrap();
        assert_eq!(quant, Quantization::default());

        raw["text_config"]["max_position_embeddings"] = 1_000_000.into();
        let cfg: Config = serde_json::from_value(raw).unwrap();
        assert!(cfg.layer_plan(cfg.family().unwrap()).is_ok());
        assert!(cfg.text_config.rope_parameters.yarn_4x(1_000_000));
    }

    fn dense27_config(context: usize, rope: serde_json::Value) -> Config {
        let mut raw: serde_json::Value = serde_json::from_str(QWEN4_CONFIG).unwrap();
        raw["model_type"] = "qwen3_5".into();
        let text = &mut raw["text_config"];
        text["model_type"] = "qwen3_5_text".into();
        text["hidden_size"] = 5120.into();
        text["num_hidden_layers"] = 64.into();
        text["num_attention_heads"] = 24.into();
        text["num_key_value_heads"] = 4.into();
        text["linear_num_value_heads"] = 48.into();
        text["intermediate_size"] = 17408.into();
        text["full_attention_interval"] = 4.into();
        text["attn_output_gate"] = true.into();
        text["output_gate_type"] = "swish".into();
        text["max_position_embeddings"] = context.into();
        text["rope_parameters"] = rope;
        text["layer_types"] = (0..64)
            .map(|i| if (i + 1) % 4 == 0 { "full_attention" } else { "linear_attention" })
            .collect::<Vec<_>>()
            .into();
        serde_json::from_value(raw).unwrap()
    }

    #[test]
    fn dense27_accepts_default_262k_and_yarn_4x_1m() {
        let base = serde_json::json!({"mrope_interleaved":true,"mrope_section":[11,11,10],
            "partial_rotary_factor":0.25,"rope_theta":10000000,"rope_type":"default"});
        let cfg = dense27_config(262_144, base.clone());
        let family = cfg.family().unwrap();
        assert_eq!(family.kind(), ModelKind::Qwen27);
        assert_eq!(cfg.layer_plan(family).unwrap().len(), 64);
        assert!(!cfg.text_config.rope_parameters.yarn_4x(262_144));

        // million-models/qwen27-mlx: 1,000,000 positions with YaRN x4 over the 262,144 base.
        let mut yarn = base.clone();
        yarn["rope_type"] = "yarn".into();
        yarn["factor"] = 4.0.into();
        yarn["original_max_position_embeddings"] = 262_144.into();
        let cfg = dense27_config(1_000_000, yarn.clone());
        assert_eq!(cfg.layer_plan(cfg.family().unwrap()).unwrap().len(), 64);
        // The native model receives `yarn_4x` exactly as Flash-Next 1M does.
        assert!(cfg.text_config.rope_parameters.yarn_4x(1_000_000));

        // Mismatched YaRN parameters stay rejected with field name and values.
        let mut wrong = yarn;
        wrong["factor"] = 2.0.into();
        let cfg = dense27_config(1_000_000, wrong);
        let err = cfg.layer_plan(cfg.family().unwrap()).unwrap_err().to_string();
        assert!(err.contains("rope_parameters.factor"), "{err}");
        assert!(err.contains("2.0"), "{err}");
        assert!(err.contains("4.0"), "{err}");
    }

    #[test]
    fn checked_layer_plan_reports_exact_mismatched_field_and_values() {
        let mut raw: serde_json::Value = serde_json::from_str(QWEN4_CONFIG).unwrap();
        raw["text_config"]["hidden_size"] = 1024.into();
        let cfg: Config = serde_json::from_value(raw).unwrap();
        let err = cfg.layer_plan(cfg.family().unwrap()).unwrap_err().to_string();
        assert!(err.contains("hidden_size"), "{err}");
        assert!(err.contains("1024"), "{err}");
        assert!(err.contains("2048"), "{err}");
    }


    #[test]
    fn live_memory_headroom_governs_engram_stream_load_and_eviction() {
        let gib = |n: u64| Some([196 << 30, n << 30, 1, 0]);
        assert!(!engram_stream::should_stream_at_load(
            StreamMode::Auto,
            18 << 30,
            12 << 30,
            1,
            gib(200),
        ));
        assert!(engram_stream::should_stream_at_load(
            StreamMode::Auto,
            18 << 30,
            12 << 30,
            1,
            gib(48),
        ));
        assert!(engram_stream::should_stream_at_load(
            StreamMode::Auto,
            42 << 30,
            29 << 30,
            4,
            gib(120),
        ));
        assert!(!engram_stream::should_stream_at_load(
            StreamMode::Never,
            42 << 30,
            29 << 30,
            4,
            gib(10),
        ));
        assert!(engram_stream::should_stream_at_load(
            StreamMode::Always,
            1 << 30,
            1 << 30,
            1,
            gib(500),
        ));
    }

    #[test]
    fn device_argmax_defaults_on_and_only_zero_disables_it() {
        assert!(device_argmax(None));
        assert!(device_argmax(Some(OsStr::new("1"))));
        assert!(device_argmax(Some(OsStr::new(""))));
        assert!(!device_argmax(Some(OsStr::new("0"))));
    }

    #[test]
    fn dual_stats_layout_matches_native() {
        assert_eq!(std::mem::size_of::<DualStats>(), 36);
        let json = serde_json::to_value(DualStats { nll_exact: f32::NAN, ..DualStats::default() }).unwrap();
        assert!(json["nll_exact"].is_null());
        assert!(json.get("reserved").is_none());
    }

    #[test]
    fn cohort_layout_preserves_tile_alignment_and_schedule_boundaries() {
        let prompt = |len, cursor, width| TextPrefill {
            schedule: PrefillChunks::Full(width),
            tokens: vec![0; len],
            positions: vec![[0; 3]; len],
            cursor,
            next_position: len as i32,
            stop: None, vision_spans: Vec::new(), multimodal: false };
        let long = prompt(6_000, 1024, 4096);
        let unaligned_tail = prompt(1200, 1024, 1024);
        let aligned_tail = prompt(1216, 1024, 1024);
        // Unaligned final tails run alone at the head of rotation instead of breaking 64-row tiles.
        assert_eq!(rotation_layout(&[&long, &unaligned_tail], 1, 4096, 1024, true), [(0, 1024..2048)]);
        assert_eq!(rotation_layout(&[&unaligned_tail, &long], 2, 2048, 1024, true), [(0, 1024..1200)]);
        // 64-row-aligned tails join the cohort without splitting `long` off its 1024 boundary.
        assert_eq!(rotation_layout(&[&long, &aligned_tail], 2, 2048, 1024, true),
                   [(0, 1024..2048), (1, 1024..1216)]);
        assert_eq!(cohort_layout(&[&long], 4, 4096),
                   [(0, 1024..2048), (0, 2048..3072), (0, 3072..4096), (0, 4096..5120)]);
        // Longest-remaining-first keeps the tail rules but serves the longest prompt first.
        assert_eq!(cohort_layout(&[&long, &unaligned_tail], 1, 4096), [(0, 1024..2048)]);
        assert_eq!(cohort_layout(&[&unaligned_tail, &long], 2, 2048), [(1, 1024..2048), (1, 2048..3072)]);
        assert_eq!(cohort_layout(&[&long, &aligned_tail], 2, 2048), [(0, 1024..2048), (0, 2048..3072)]);
        let short_tail = prompt(1100, 1024, 1024);
        assert_eq!(cohort_layout(&[&short_tail, &unaligned_tail], 1, 4096), [(1, 1024..1200)]);
        // Segments of one session stay adjacent in cursor order.
        let other = prompt(5_000, 0, 4096);
        assert_eq!(cohort_layout(&[&other, &long], 4, 4096),
                   [(0, 0..1024), (0, 1024..2048), (1, 1024..2048), (1, 2048..3072)]);

        // Terminal Flash/Qwen4 multi-lane tails converge into a single cohort step.
        let q4_a = prompt(1_040_000, 1_036_288, 4096);
        let q4_b = prompt(1_040_000, 1_036_288, 4096);
        assert_eq!(
            flash_cohort_tail_layout(&[&q4_a, &q4_b], 4096),
            Some(vec![(0, 1_036_288..1_039_488)]),
        );
        let tail_a = prompt(998_000, 997_376, 1024);
        let tail_b = prompt(998_000, 997_376, 1024);
        assert_eq!(
            flash_cohort_tail_layout(&[&tail_a, &tail_b], 1024),
            Some(vec![(0, 997_376..998_000), (1, 997_376..998_000)]),
        );
    }

    #[test]
    fn flash_cohort_tail_layout_trims_longest_lane_under_cursor_rotation() {
        let prompt = |len, cursor| TextPrefill {
            schedule: PrefillChunks::Full(4096),
            tokens: vec![0; len],
            positions: Vec::new(),
            cursor,
            next_position: len as i32,
            stop: None, vision_spans: Vec::new(), multimodal: false };
        let rotated = [
            prompt(1_040_000, 1_040_000 - 582),
            prompt(1_040_000, 1_040_000 - 3338),
            prompt(1_040_000, 1_040_000 - 544),
            prompt(1_040_000, 1_040_000 - 521),
        ];
        assert_eq!(
            flash_cohort_tail_layout(&rotated.each_ref(), 4096),
            Some(vec![(1, (1_040_000 - 3338)..(1_040_000 - 522))]),
        );

        let converged = [
            prompt(1_040_000, 1_040_000 - 582),
            prompt(1_040_000, 1_040_000 - 522),
            prompt(1_040_000, 1_040_000 - 544),
            prompt(1_040_000, 1_040_000 - 521),
        ];
        assert_eq!(
            flash_cohort_tail_layout(&converged.each_ref(), 4096),
            Some(vec![
                (0, (1_040_000 - 582)..1_040_000),
                (1, (1_040_000 - 522)..1_040_000),
                (2, (1_040_000 - 544)..1_040_000),
                (3, (1_040_000 - 521)..1_040_000),
            ]),
        );

        let cross_segment = [
            prompt(10_000, 10_000 - 3430),
            prompt(10_000, 10_000 - 5000),
            prompt(10_000, 10_000 - 3360),
            prompt(10_000, 10_000 - 3401),
        ];
        assert_eq!(flash_cohort_tail_layout(&cross_segment.each_ref(), 4096), None);
    }

    #[test]
    fn flash_cohort_tail_layout_converges_rotated_wide_cohorts_without_early_finish() {
        let cases: [&[usize]; 4] = [
            &[131_064, 131_055, 131_048, 131_067],
            &[4088, 4079, 4072, 4091],
            &[3430, 3338, 3360, 3401],
            &[3430, 5000, 3360, 3401],
        ];
        for lengths in cases {
            for start_cursor in 0..lengths.len() {
                let mut prompts: Vec<_> = lengths
                    .iter()
                    .map(|&len| TextPrefill {
                        schedule: PrefillChunks::Full(4096),
                        tokens: vec![0; len],
                        positions: Vec::new(),
                        cursor: 0,
                        next_position: len as i32,
                        stop: None, vision_spans: Vec::new(), multimodal: false })
                    .collect();
                let mut cursor = start_cursor;
                let mut steps = Vec::new();
                loop {
                    let width = prompts.len();
                    let selected: Vec<usize> = (0..width)
                        .map(|offset| (cursor + offset) % width)
                        .filter(|&slot| prompts[slot].cursor < prompts[slot].tokens.len())
                        .collect();
                    if selected.is_empty() {
                        break;
                    }
                    let pending: Vec<_> = selected.iter().map(|&slot| &prompts[slot]).collect();
                    let layout = if pending.len() >= 2 {
                        flash_cohort_tail_layout(&pending, 4096).unwrap_or_else(|| {
                            cohort_layout_with_max(&pending, 1, 4096, 4096, true)
                        })
                    } else {
                        cohort_layout_with_max(&pending, 1, 4096, 4096, true)
                    };
                    assert!(!layout.is_empty());
                    cursor = (selected[0] + 1) % width;
                    let step: Vec<_> = layout
                        .into_iter()
                        .map(|(lane, range)| (selected[lane], range))
                        .collect();
                    for (slot, range) in &step {
                        assert_eq!(prompts[*slot].cursor, range.start);
                        prompts[*slot].cursor = range.end;
                    }
                    steps.push(step);
                    assert!(steps.len() < 10_000);
                }
                assert!(steps.len() >= 2);
                for step in &steps[..steps.len() - 1] {
                    assert!(step.iter().all(|(slot, range)| range.end < prompts[*slot].tokens.len()));
                }
                let mut finished_lanes: Vec<usize> = steps
                    .last()
                    .unwrap()
                    .iter()
                    .map(|(slot, range)| {
                        assert_eq!(range.end, prompts[*slot].tokens.len());
                        assert!(range.len() <= 1024);
                        *slot
                    })
                    .collect();
                finished_lanes.sort_unstable();
                assert_eq!(finished_lanes, [0, 1, 2, 3]);
            }
        }
    }

    fn pending_prompt(len: usize, chunk: usize) -> TextPrefill {
        TextPrefill {
            tokens: vec![0; len],
            positions: Vec::new(),
            next_position: len as i32,
            schedule: PrefillChunks::Full(chunk),
            cursor: 0,
            stop: None,
            vision_spans: Vec::new(),
            multimodal: false,
        }
    }

    #[test]
    fn fair_cohort_layout_does_not_starve_bimodal_or_unaligned_short_tail() {
        let long = 64 * 1024;
        for (kind, rounds, rows, segment, full_segments) in [
            (ModelKind::Qwen4Moe35B, 1, 4096, 4096, true),
            (ModelKind::FlashNext, 2, 2048, 1024, true),
            (ModelKind::Qwen27, 1, 1024, 1024, false),
            (ModelKind::Ernie55, 1, 4096, 1024, false),
            (ModelKind::Ernie55, 1, 2048, 1024, false),
            (ModelKind::Glm53, 4, 4096, 1024, false),
            (ModelKind::Bailing, 1, 4096, 2048, false),
            (ModelKind::Inkling2, 1, 4096, 2048, false),
            (ModelKind::DeepSeek41, 1, 4096, 1024, false),
        ] {
            for (lengths, short_count) in [
                ([1000, long, long, long], 1),
                ([1024, long, long, long], 1),
                ([300, 512, long, long], 2),
            ] {
                let prompts = lengths.map(|len| pending_prompt(len, segment));
                let pending = prompts.each_ref();
                let fair = fair_cohort_layout(kind, &pending, rounds, rows, segment, full_segments);
                for (lane, &len) in lengths.iter().take(short_count).enumerate() {
                    assert!(fair.contains(&(lane, 0..len)), "{kind:?}: {fair:?}");
                }
                if short_count == 2 && kind != ModelKind::DeepSeek41 {
                    assert_eq!(fair, [(0, 0..300), (1, 0..512)], "{kind:?}");
                }

                let offline = if kind == ModelKind::DeepSeek41 {
                    deepseek_cohort_layout(&pending, segment)
                } else {
                    assert!(flash_cohort_tail_layout(&pending, segment).is_none());
                    longest_remaining_layout(&pending, rounds, rows, segment, full_segments)
                };
                if kind == ModelKind::DeepSeek41 {
                    assert_eq!(offline, lengths.into_iter().enumerate()
                        .map(|(lane, len)| (lane, 0..len.min(segment))).collect::<Vec<_>>());
                } else if rounds == 1 && rows > (4 - short_count) * segment && short_count == 1 && lengths[0] == segment {
                    assert_eq!(
                        offline,
                        [(0, 0..segment), (1, 0..segment), (2, 0..segment), (3, 0..segment)],
                        "{kind:?}",
                    );
                } else {
                    assert!(offline.iter().all(|(lane, _)| *lane >= short_count), "{kind:?}: {offline:?}");
                }
            }
        }

        // A long lead must still advance when enough short tails are present to pack.
        let prompts = [long, long, 300, 512].map(|len| pending_prompt(len, 1024));
        assert_eq!(
            fair_cohort_layout(ModelKind::Qwen27, &prompts.each_ref(), 1, 1024, 1024, false),
            [(0, 0..1024)],
        );

        // Nearby unequal DeepSeek prompts can align offline but all advance in serving.
        let prompts = [16 * 1024, 17 * 1024].map(|len| pending_prompt(len, 1024));
        let pending = prompts.each_ref();
        assert_eq!(deepseek_cohort_layout(&pending, 1024), [(1, 0..1024)]);
        assert_eq!(
            fair_cohort_layout(ModelKind::DeepSeek41, &pending, 1, 4096, 1024, false),
            [(0, 0..1024), (1, 0..1024)],
        );
    }

    #[test]
    fn fair_cohort_layout_respects_row_budget_and_chunk_schedule() {
        let prompts = [1024, 1024].map(|len| pending_prompt(len, 1024));
        for kind in [ModelKind::Qwen27, ModelKind::Ernie55] {
            assert_eq!(
                fair_cohort_layout(kind, &prompts.each_ref(), 1, 1024, 1024, false),
                [(0, 0..1024)],
            );
        }
        let prompts = [600, 200, 200].map(|len| pending_prompt(len, 1024));
        assert_eq!(
            fair_cohort_layout(ModelKind::Qwen27, &prompts.each_ref(), 1, 512, 1024, false),
            [(0, 0..512)],
        );

        let prompts = [300, 512].map(|len| pending_prompt(len, 1024));
        assert_eq!(
            fair_cohort_layout(ModelKind::FlashNext, &prompts.each_ref(), 1, 2048, 512, true),
            [(0, 0..300)],
        );

        for (schedule, step) in [(PrefillChunks::Full(256), 256), (PrefillChunks::Bounded(512), 512)] {
            let prompts = [800, 832].map(|len| TextPrefill { schedule, ..pending_prompt(len, 1024) });
            assert_eq!(
                fair_cohort_layout(ModelKind::FlashNext, &prompts.each_ref(), 1, 2048, 1024, true),
                [(0, 0..step), (1, 0..step)],
            );
        }
    }

    #[test]
    fn fair_cohort_layout_equal_16k_keeps_full_row_utilization() {
        let mut prompts = [16 * 1024; 4].map(|len| pending_prompt(len, 1024));
        for step in 0..16 {
            let layout = fair_cohort_layout(ModelKind::Glm53, &prompts.each_ref(), 4, 4096, 1024, false);
            assert_eq!(layout, std::array::from_fn::<_, 4, _>(|lane| (lane, step * 1024..(step + 1) * 1024)));
            for (lane, range) in layout {
                prompts[lane].cursor = range.end;
            }
        }
        assert!(prompts.iter().all(|prompt| prompt.remaining() == 0));
    }

    #[test]
    fn bailing_longest_remaining_4096_cohorts_finish_within_budget() {
        // Mirror the offline batch: rotate the lead lane, tail packing first, then longest-remaining.
        // A 1024-token schedule (hosts below 128 GiB) must cap every segment at 1024 even when
        // a caller passes a wider segment limit.
        let cases: [&[usize]; 5] = [
            &[16_384; 4],
            &[20_000, 13_000, 9_100, 4_500],
            &[4_088, 4_079, 4_072, 4_091],
            &[131_064, 131_055, 131_048, 131_067],
            &[3_430, 9_000, 3_360, 3_401],
        ];
        for (schedule, segment) in [(4096, 4096), (1024, 1024), (1024, 4096)] {
            let limit = schedule.min(segment);
            for lengths in cases {
                let mut prompts: Vec<_> = lengths.iter().map(|&len| pending_prompt(len, schedule)).collect();
                let mut lead = 0;
                let mut steps = 0;
                loop {
                    let width = prompts.len();
                    let selected: Vec<usize> = (0..width)
                        .map(|offset| (lead + offset) % width)
                        .filter(|&slot| prompts[slot].remaining() > 0)
                        .collect();
                    if selected.is_empty() {
                        break;
                    }
                    let pending: Vec<_> = selected.iter().map(|&slot| &prompts[slot]).collect();
                    let layout = if pending.len() >= 2 {
                        flash_cohort_tail_layout(&pending, segment)
                            .unwrap_or_else(|| cohort_layout_with_max(&pending, 1, 4096, segment, false))
                    } else {
                        cohort_layout_with_max(&pending, 1, 4096, segment, false)
                    };
                    assert!(!layout.is_empty());
                    assert!(layout.iter().map(|(_, r)| r.len()).sum::<usize>() <= 4096, "{layout:?}");
                    lead = (selected[0] + 1) % width;
                    for (lane, range) in layout {
                        let prompt = &mut prompts[selected[lane]];
                        assert_eq!(prompt.cursor, range.start);
                        assert!(range.len() <= limit, "{schedule} {segment} {lengths:?} {range:?}");
                        assert!(range.end == prompt.tokens.len() || range.len() % 64 == 0, "{range:?}");
                        prompt.cursor = range.end;
                    }
                    steps += 1;
                    assert!(steps < 10_000);
                }
                let rows: usize = lengths.iter().sum();
                assert!(steps <= rows.div_ceil(1024) + 2 * lengths.len(), "{schedule} {lengths:?}: {steps}");
            }
        }

        // An equal cohort hands one whole segment to the longest lane per step.
        let equal = [16_384; 4].map(|len| pending_prompt(len, 4096));
        assert_eq!(cohort_layout_with_max(&equal.each_ref(), 1, 4096, 4096, false), [(0, 0..4096)]);
        assert_eq!(flash_cohort_tail_layout(&equal.each_ref(), 4096), None);
        // A 1024-token schedule (hosts below 128 GiB) caps every segment at 1024.
        let small = [16_384; 4].map(|len| pending_prompt(len, 1024));
        assert_eq!(
            cohort_layout_with_max(&small.each_ref(), 1, 4096, 4096, false),
            [(0, 0..1024), (1, 0..1024), (2, 0..1024), (3, 0..1024)],
        );
    }

    #[test]
    fn concurrent_prefill_caps_non_exact_chunk_and_cohort_without_affecting_exact_or_solo() {
        for (kind, natural_chunk) in [
            (ModelKind::FlashNext, 8192usize),
            (ModelKind::Qwen4Moe35B, 4096),
            (ModelKind::Bailing, 4096),
            (ModelKind::Inkling2, 2048),
            (ModelKind::NemoChonk, 2048),
        ] {
            let prompt = pending_prompt(16 * 1024, natural_chunk);
            let natural_end = prompt.schedule.end(0, prompt.tokens.len());
            assert_eq!(natural_end, natural_chunk);

            // Solo prefill (both == false, cap == None) keeps full schedule width.
            let (solo_end, solo_capped) = concurrent_lone_chunk_end(
                kind,
                PrecisionMode::Auto,
                false,
                0,
                natural_end,
                None,
            );
            assert_eq!((solo_end, solo_capped), (natural_chunk, false), "{kind:?}");

            // Concurrent Auto caps single-lane chunk to CONCURRENT_PREFILL_CHUNK_CAP (1024).
            let (auto_end, auto_capped) = concurrent_lone_chunk_end(
                kind,
                PrecisionMode::Auto,
                false,
                0,
                natural_end,
                Some(CONCURRENT_PREFILL_CHUNK_CAP),
            );
            assert_eq!(auto_end, CONCURRENT_PREFILL_CHUNK_CAP, "{kind:?}");
            assert_eq!(auto_end % SNAPSHOT_BLOCK, 0, "{kind:?}");
            assert!(auto_capped, "{kind:?}");

            // Concurrent Exact never caps and stays on canonical schedule.
            let (exact_end, exact_capped) = concurrent_lone_chunk_end(
                kind,
                PrecisionMode::Exact,
                false,
                0,
                natural_end,
                Some(CONCURRENT_PREFILL_CHUNK_CAP),
            );
            assert_eq!((exact_end, exact_capped), (natural_chunk, false), "{kind:?}");

            // Multimodal lanes keep their original schedule even under concurrency.
            let (media_end, media_capped) = concurrent_lone_chunk_end(
                kind,
                PrecisionMode::Auto,
                true,
                0,
                natural_end,
                Some(CONCURRENT_PREFILL_CHUNK_CAP),
            );
            assert_eq!((media_end, media_capped), (natural_chunk, false), "{kind:?}");
        }

        // DeepSeek41 already yields mid-layer and is never capped.
        let (ds_end, ds_capped) = concurrent_lone_chunk_end(
            ModelKind::DeepSeek41,
            PrecisionMode::Auto,
            false,
            0,
            4096,
            Some(CONCURRENT_PREFILL_CHUNK_CAP),
        );
        assert_eq!((ds_end, ds_capped), (4096, false));

        // Cohort limits tighten to max_segment <= 1024 and total rows <= 2048 for non-DS41 Auto.
        for (kind, rounds, rows, max_segment) in [
            (ModelKind::FlashNext, 1, 8192, 4096),
            (ModelKind::Bailing, 1, 4096, 2048),
            (ModelKind::Inkling2, 1, 4096, 2048),
            (ModelKind::Glm53, 2, 4096, 2048),
        ] {
            let (c_rounds, c_rows, c_seg) = concurrent_cohort_limits(
                kind,
                2,
                rounds,
                rows,
                max_segment,
                true,
                Some(CONCURRENT_PREFILL_CHUNK_CAP),
            );
            assert_eq!(c_seg, CONCURRENT_PREFILL_CHUNK_CAP, "{kind:?}");
            assert_eq!(c_rows, 2 * CONCURRENT_PREFILL_CHUNK_CAP, "{kind:?}");
            assert_eq!(c_seg % SNAPSHOT_BLOCK, 0, "{kind:?}");
            assert_eq!(c_rows % SNAPSHOT_BLOCK, 0, "{kind:?}");
            let prompts = [pending_prompt(8192, max_segment), pending_prompt(8192, max_segment)];
            let pending = prompts.each_ref();
            let layout = fair_cohort_layout(kind, &pending, c_rounds, c_rows, c_seg, kind == ModelKind::FlashNext);
            let total_rows: usize = layout.iter().map(|(_, r)| r.len()).sum();
            assert!(total_rows <= 2 * CONCURRENT_PREFILL_CHUNK_CAP, "{kind:?}: {layout:?}");
            assert!(layout.iter().all(|(_, r)| r.len() <= CONCURRENT_PREFILL_CHUNK_CAP), "{kind:?}: {layout:?}");

            // Exact or solo (cap == None) leaves cohort limits unchanged.
            assert_eq!(
                concurrent_cohort_limits(kind, 2, rounds, rows, max_segment, false, Some(CONCURRENT_PREFILL_CHUNK_CAP)),
                (rounds, rows, max_segment),
                "{kind:?}"
            );
            assert_eq!(
                concurrent_cohort_limits(kind, 2, rounds, rows, max_segment, true, None),
                (rounds, rows, max_segment),
                "{kind:?}"
            );
        }
        assert_eq!(
            concurrent_cohort_limits(ModelKind::DeepSeek41, 2, 1, 4096, 2048, true, Some(CONCURRENT_PREFILL_CHUNK_CAP)),
            (1, 4096, 2048)
        );
    }

    #[test]
    fn lone_chunk_realigns_to_canonical_grid_and_hits_stop_after_concurrent_cap() {
        let mut prompt = pending_prompt(16 * 1024, 4096);
        prompt.stop = Some(2048);

        // Step 1 (both == true): capped at 1024, off canonical 4096 grid.
        let natural_1 = lone_natural_chunk_end(&prompt, prompt.cursor, PrecisionMode::Auto, None);
        assert_eq!(natural_1, 2048);
        let (end_1, cap_1) = concurrent_lone_chunk_end(
            ModelKind::Bailing,
            PrecisionMode::Auto,
            false,
            prompt.cursor,
            natural_1,
            Some(CONCURRENT_PREFILL_CHUNK_CAP),
        );
        assert_eq!((end_1, cap_1), (1024, true));
        prompt.cursor = end_1;

        // Step 2 (both == false): clamps at p.stop (2048) instead of jumping to 5120.
        let natural_2 = lone_natural_chunk_end(&prompt, prompt.cursor, PrecisionMode::Auto, None);
        assert_eq!(natural_2, 2048);
        assert!(natural_2 < prompt.schedule.end(prompt.cursor, prompt.tokens.len()));
        prompt.cursor = natural_2;
        prompt.stop = Some(4096);

        // Step 3 (both == false): realigns to canonical 4096 boundary.
        let natural_3 = lone_natural_chunk_end(&prompt, prompt.cursor, PrecisionMode::Auto, None);
        assert_eq!(natural_3, 4096);
        assert!(natural_3 < prompt.schedule.end(prompt.cursor, prompt.tokens.len()));
        prompt.cursor = natural_3;
        prompt.stop = None;

        // Subsequent solo steps match canonical 4096 boundaries through end of prompt.
        let mut boundaries = Vec::new();
        while prompt.cursor < prompt.tokens.len() {
            let next = lone_natural_chunk_end(&prompt, prompt.cursor, PrecisionMode::Auto, None);
            assert_eq!(next, prompt.schedule.end(prompt.cursor, prompt.tokens.len()));
            boundaries.push(next);
            prompt.cursor = next;
        }
        assert_eq!(boundaries, vec![8192, 12288, 16384]);

        // Exact and multimodal keep raw schedule.end without stop or grid realignment.
        let mut exact_prompt = pending_prompt(16 * 1024, 4096);
        exact_prompt.cursor = 1024;
        exact_prompt.stop = Some(2048);
        assert_eq!(
            lone_natural_chunk_end(&exact_prompt, 1024, PrecisionMode::Exact, None),
            5120
        );
        exact_prompt.multimodal = true;
        assert_eq!(
            lone_natural_chunk_end(&exact_prompt, 1024, PrecisionMode::Auto, None),
            5120
        );
    }

    #[test]
    fn fair_cohort_layout_bailing_2048_four_lane_rotation_bounds_wait() {
        let mut prompts = [16 * 1024; 4].map(|len| pending_prompt(len, 4096));
        let mut queue = [0usize, 1, 2, 3];
        let mut waited = [0usize; 4];
        let mut max_waited = [0usize; 4];
        let mut last_cursors = [0usize; 4];

        for beat in 0..16 {
            let pending: Vec<&TextPrefill> = queue.iter().map(|&lane| &prompts[lane]).collect();
            let layout = fair_cohort_layout(ModelKind::Bailing, &pending, 1, 4096, 2048, false);
            assert_eq!(layout.len(), 2, "beat {beat}: {layout:?}");
            assert_eq!(layout.iter().map(|(_, r)| r.len()).sum::<usize>(), 4096);
            let mut ran = [false; 4];
            for (pos, range) in layout {
                assert_eq!(range.len(), 2048);
                let lane = queue[pos];
                assert_eq!(prompts[lane].cursor, range.start);
                prompts[lane].cursor = range.end;
                ran[lane] = true;
            }
            for lane in 0..4 {
                if ran[lane] {
                    waited[lane] = 0;
                } else {
                    waited[lane] += 1;
                    max_waited[lane] = max_waited[lane].max(waited[lane]);
                    assert!(waited[lane] <= 2, "lane {lane} waited {} beats", waited[lane]);
                }
            }
            queue.rotate_left(1);
            if (beat + 1) % 4 == 0 {
                for lane in 0..4 {
                    assert_eq!(prompts[lane].cursor - last_cursors[lane], 4096);
                    last_cursors[lane] = prompts[lane].cursor;
                }
            }
        }
        assert!(prompts.iter().all(|prompt| prompt.remaining() == 0));
        assert!(max_waited.iter().all(|&w| w <= 2));

        // On smaller hosts with a 1024-token grid, cohort_step_rows clamps each lane back to 1024.
        let small = [16 * 1024; 4].map(|len| pending_prompt(len, 1024));
        assert_eq!(
            fair_cohort_layout(ModelKind::Bailing, &small.each_ref(), 1, 4096, 2048, false),
            [(0, 0..1024), (1, 0..1024), (2, 0..1024), (3, 0..1024)],
        );
    }

    #[test]
    fn prefill_remaining_ignores_snapshot_stop() {
        let mut long = pending_prompt(64 * 1024, 2048);
        long.stop = Some(1024);
        let short = pending_prompt(300, 1024);
        let mut stopped_short = pending_prompt(512, 1024);
        stopped_short.stop = Some(256);
        assert_eq!(long.remaining(), 65_536);
        assert_eq!(stopped_short.remaining(), 512);

        assert_eq!(
            fair_cohort_layout(ModelKind::Qwen4Moe35B, &[&short, &long], 2, 4096, 2048, true),
            [(0, 0..300)],
        );

        assert_eq!(
            fair_cohort_layout(ModelKind::Qwen4Moe35B, &[&long, &short], 2, 4096, 2048, true),
            [(0, 0..1024)],
        );
        assert_eq!(
            fair_cohort_layout(ModelKind::Qwen4Moe35B, &[&short, &stopped_short, &long], 2, 4096, 2048, true),
            [(0, 0..300), (1, 0..256)],
        );
        assert_eq!(
            fair_cohort_layout(ModelKind::DeepSeek41, &[&long], 1, 4096, 1024, false),
            [(0, 0..1024)],
        );
    }

    /// Drive one model's multi-session prefill schedule to completion the way
    /// `TextModel::prefill_cohort` picks each step, and report each step's sessions.
    fn simulate_cohort_prefill(
        lengths: &[usize], width: usize, rounds: usize, rows: usize, segment: usize,
        tail_converge: bool,
    ) -> Vec<Vec<(usize, std::ops::Range<usize>)>> {
        let mut prompts: Vec<_> = lengths.iter().map(|&len| TextPrefill {
            schedule: PrefillChunks::Full(width),
            tokens: vec![0; len],
            positions: Vec::new(),
            cursor: 0,
            next_position: len as i32,
            stop: None, vision_spans: Vec::new(), multimodal: false }).collect();
        let mut steps = Vec::new();
        loop {
            let live: Vec<usize> = (0..prompts.len()).filter(|&i| prompts[i].cursor < prompts[i].tokens.len()).collect();
            if live.is_empty() {
                return steps;
            }
            let pending: Vec<_> = live.iter().map(|&i| &prompts[i]).collect();
            let layout = if tail_converge && pending.len() >= 2 {
                flash_cohort_tail_layout(&pending, segment)
                    .unwrap_or_else(|| cohort_layout_with_max(&pending, rounds, rows, segment, false))
            } else {
                cohort_layout_with_max(&pending, rounds, rows, segment, false)
            };
            assert!(!layout.is_empty());
            let layout: Vec<_> = layout.into_iter().map(|(lane, range)| (live[lane], range)).collect();
            for (session, range) in &layout {
                assert_eq!(prompts[*session].cursor, range.start, "segments must be contiguous");
                prompts[*session].cursor = range.end;
            }
            steps.push(layout);
            assert!(steps.len() < 10_000);
        }
    }

    #[test]
    fn longest_remaining_prefill_finishes_unequal_prompts_together() {
        // Dense Qwen: one 1024-row segment per step, converging tails in one cohort.
        let qwen27 = [200_391, 202_584, 221_849, 221_073];
        let steps = simulate_cohort_prefill(&qwen27, 1024, 1, 1024, 1024, true);
        let last = steps.last().unwrap();
        assert_eq!(last.iter().map(|(lane, _)| *lane).collect::<Vec<_>>(), [0, 1, 2, 3]);
        assert!(last.iter().all(|(_, range)| range.len() <= 1024));
        assert!(steps[..steps.len() - 1].iter().all(|step| step.len() == 1 && step[0].1.len() == 1024));
        let total: usize = qwen27.iter().sum();
        assert_eq!(steps.len() - 1, (total - last.iter().map(|(_, r)| r.len()).sum::<usize>()) / 1024);

        // GLM: four 1024-row segments per step; sub-1024 tails converge on the final step.
        let glm = [197_774, 180_672, 194_868, 187_052];
        let steps = simulate_cohort_prefill(&glm, 1024, 4, 4096, 1024, true);
        let last = steps.last().unwrap();
        assert_eq!(last.iter().map(|(lane, _)| *lane).collect::<Vec<_>>(), [0, 1, 2, 3]);
        assert!(last.iter().all(|(_, range)| range.len() <= 1024));
        assert!(steps[..steps.len() - 1]
            .iter()
            .all(|step| step.iter().all(|(_, r)| r.len() == 1024)));

        // The fixed rotation drains the shortest GLM prompt long before the others.
        let mut prompts: Vec<_> = glm.iter().map(|&len| TextPrefill {
            schedule: PrefillChunks::Full(1024), tokens: vec![0; len], positions: Vec::new(),
            cursor: 0, next_position: len as i32, stop: None, vision_spans: Vec::new(), multimodal: false }).collect();
        let mut rotation_steps = 0;
        while prompts.iter().all(|p| p.cursor < p.tokens.len()) {
            let pending: Vec<_> = prompts.iter().collect();
            let layout = rotation_layout(&pending, 4, 4096, 1024, false);
            for (lane, range) in layout {
                prompts[lane].cursor = range.end;
            }
            rotation_steps += 1;
        }
        assert!(rotation_steps + 8 <= steps.len());
    }

    #[test]
    fn deepseek_steps_size_chunks_by_the_lanes_they_run() {
        let production = |lanes: usize| match lanes { 1 => 4096, 2 => 2048, _ => 1024 };
        for (streams, expected) in [
            (1, [4096; 4]),
            (2, [4096, 2048, 2048, 2048]),
            (3, [4096, 2048, 1024, 1024]),
            (4, [4096, 2048, 1024, 1024]),
            (32, [4096, 2048, 1024, 1024]),
        ] {
            let widths = deepseek_step_rows(production, streams);
            assert_eq!(widths, expected, "streams {streams}");
            for lanes in 1..=streams.min(MAX_PREFILL_LANES) {
                let rows = widths[lanes - 1];
                let prompts: Vec<_> = (0..lanes).map(|_| pending_prompt(200_000, production(streams))).collect();
                let pending: Vec<_> = prompts.iter().collect();
                let expected: Vec<_> = (0..lanes).map(|lane| (lane, 0..rows)).collect();
                assert_eq!(fair_cohort_layout(ModelKind::DeepSeek41, &pending, 1, 4096, rows, false), expected);
                assert_eq!(deepseek_cohort_layout(&pending, rows), expected);
                assert!(rows * lanes <= 4096, "streams {streams} lanes {lanes}");
            }
        }
        // A fixed chunk override applies to every step.
        assert_eq!(deepseek_step_rows(|_| 2048, 4), [2048; 4]);
    }

    #[test]
    fn deepseek_wide_chunks_keep_the_snapshot_grid_and_early_anchors() {
        let ends = |mut prompt: TextPrefill, rows| {
            let mut ends = Vec::new();
            while prompt.cursor < prompt.tokens.len() {
                prompt.cursor = prompt.deepseek_chunk(prompt.cursor, rows).end;
                ends.push(prompt.cursor);
            }
            ends
        };
        for (len, cursor, grid, held, rows, expected) in [
            // Without snapshots a lone lane takes the chunks of a one-stream load.
            (10_000, 0, 1024, false, 4096, vec![4096, 8192, 10_000]),
            (10_000, 0, 4096, true, 4096, vec![4096, 8192, 10_000]),
            // Snapshots add the early anchors and the snapshot point of the narrow grid.
            (10_000, 0, 1024, true, 4096, vec![2048, 4096, 8192, 9216, 10_000]),
            (10_000, 1024, 1024, true, 4096, vec![2048, 4096, 8192, 9216, 10_000]),
            (6000, 0, 1024, true, 1024, vec![1024, 2048, 3072, 4096, 5120, 6000]),
            // A lane that ran narrow chunks widens from where it stands.
            (20_000, 5120, 1024, true, 4096, vec![9216, 13_312, 17_408, 19_456, 20_000]),
        ] {
            let stop = held.then(|| (len - 1) / grid * grid);
            let prompt = TextPrefill { cursor, stop, ..pending_prompt(len, grid) };
            assert_eq!(prompt.deepseek_chunks_left(rows), expected.len());
            assert_eq!(ends(prompt, rows), expected, "{len} from {cursor} on {grid}");
        }
    }

    #[test]
    fn deepseek_chunk_width_changes_keep_every_token_and_logit() {
        let (fixture, _) = deepseek41_fixture::Fixture::new();
        let mut model = TextModel::load_deepseek41_for_test(&fixture.0, 4, None, Some(false)).unwrap();
        let narrow = model.deepseek_engram.as_ref().unwrap().step_rows;
        assert_eq!(narrow, [256; 4]);
        let prompts: Vec<Vec<u32>> = [1900, 700, 900, 600].into_iter().enumerate()
            .map(|(lane, len)| (0..len).map(|i| 9 + (i * 7 + lane as u32 * 13) % 101).collect())
            .collect();
        fn open(model: &TextModel, plan: Plan) -> TextSession<'_> {
            let mut session = model.session(2048).unwrap();
            session.set_plan(plan).unwrap();
            session
        }
        let finish = |session: &mut TextSession<'_>, seed| {
            let mut trace = Vec::new();
            let mut token = seed;
            for _ in 0..4 {
                let output = session.decode(token).unwrap();
                trace.push((token, output.logits.iter().map(|value| value.to_bits()).collect::<Vec<_>>()));
                token = output.token_id;
            }
            trace
        };
        let lone = |model: &TextModel, plan, prompt: &[u32]| {
            let mut session = open(model, plan);
            session.start_text_prefill(prompt.to_vec()).unwrap();
            let mut chunks = Vec::new();
            let seed = loop {
                let before = session.prefill_remaining();
                let seed = session.prefill_step_greedy().unwrap();
                chunks.push(before - session.prefill_remaining());
                if let Some(seed) = seed {
                    break seed;
                }
            };
            (chunks, finish(&mut session, seed))
        };
        for plan in [Plan::EXACT, Plan::C_DS41_PREFILL] {
            model.deepseek_engram.as_mut().unwrap().step_rows = narrow;
            let expected: Vec<_> = prompts.iter().map(|prompt| lone(&model, plan, prompt)).collect();
            assert_eq!(expected[0].0, [256, 256, 256, 256, 256, 256, 256, 108]);

            model.deepseek_engram.as_mut().unwrap().step_rows = [1024, 512, 256, 256];
            for (prompt, (_, trace)) in prompts.iter().zip(&expected) {
                let (chunks, wide) = lone(&model, plan, prompt);
                assert_eq!(chunks[0], prompt.len().min(1024));
                assert!(wide == *trace, "{plan:?}: a lone lane of {} tokens", prompt.len());
            }

            // The first lane starts alone, the others join it, and each leaves when it finishes.
            let mut sessions: Vec<_> = prompts.iter().map(|_| open(&model, plan)).collect();
            for (session, prompt) in sessions.iter_mut().zip(&prompts) {
                session.start_text_prefill(prompt.clone()).unwrap();
            }
            let mut seeds = [None; 4];
            let mut widths = Vec::new();
            assert_eq!(sessions[0].prefill_step_greedy().unwrap(), None);
            assert_eq!(sessions[0].prefill_remaining(), 1900 - 1024);
            while seeds.iter().any(Option::is_none) {
                let live: Vec<usize> = (0..4).filter(|&lane| seeds[lane].is_none()).collect();
                let mut group: Vec<_> = sessions.iter_mut().enumerate()
                    .filter(|(lane, _)| live.contains(lane)).map(|(_, session)| session).collect();
                let outcomes = model.prefill_cohort_with_order(&mut group, CohortOrder::Fair).unwrap();
                widths.push((live.len(), outcomes.iter().flat_map(|lane| lane.chunks.clone()).max().unwrap()));
                for (lane, outcome) in live.into_iter().zip(outcomes) {
                    seeds[lane] = outcome.seed;
                }
            }
            assert_eq!(widths, [(4, 256), (4, 256), (4, 256), (2, 132)]);
            for (lane, session) in sessions.iter_mut().enumerate() {
                let trace = finish(session, seeds[lane].unwrap());
                assert!(trace == expected[lane].1, "{plan:?}: lane {lane} after width changes");
            }
        }
    }

    #[test]
    fn deepseek_cohort_right_aligns_nearby_prompts_and_protects_bimodal_and_snapshot_stops() {
        // Real 200K natural prompt lengths: 196, 197, 195, 195 canonical 1024-token chunks.
        let lens = [199_752usize, 200_879, 198_822, 199_484];
        let mut prompts: Vec<_> = lens.iter().map(|&len| TextPrefill {
            schedule: PrefillChunks::Full(1024),
            tokens: vec![0; len],
            positions: Vec::new(),
            cursor: 0,
            next_position: len as i32,
            stop: Some((len / 1024) * 1024), vision_spans: Vec::new(), multimodal: false }).collect();
        let mut steps = Vec::new();
        while prompts.iter().any(|p| p.cursor < p.tokens.len()) {
            let pending: Vec<_> = prompts.iter().collect();
            let layout = deepseek_cohort_layout(&pending, 1024);
            for &(lane, ref range) in &layout {
                // Every chunk starts on the canonical 1024-token (and SNAPSHOT_BLOCK) grid.
                assert_eq!(range.start % 1024, 0);
                prompts[lane].cursor = range.end;
                if prompts[lane].stop == Some(range.end) {
                    prompts[lane].stop = None;
                }
            }
            steps.push(layout);
        }
        assert_eq!(steps.len(), 197);
        assert_eq!(steps[0].iter().map(|(l, _)| *l).collect::<Vec<_>>(), [1]);
        assert_eq!(steps[1].iter().map(|(l, _)| *l).collect::<Vec<_>>(), [0, 1]);
        assert!(steps[2..196].iter().all(|s| s.len() == 4 && s.iter().all(|(_, r)| r.len() == 1024)));
        // All four unequal lanes emit their final tail in the exact same step.
        let last = steps.last().unwrap();
        assert_eq!(last.iter().map(|(l, _)| *l).collect::<Vec<_>>(), [0, 1, 2, 3]);
        assert_eq!(last.iter().map(|(_, r)| r.len()).collect::<Vec<_>>(), [72, 175, 166, 828]);

        // A 2048-token chunk grid aligns the same 200K prompts in half the steps.
        let chunk = 2048;
        let mut wide: Vec<_> = lens.iter().map(|&len| TextPrefill {
            schedule: PrefillChunks::Full(chunk),
            tokens: vec![0; len],
            positions: Vec::new(),
            cursor: 0,
            next_position: len as i32,
            stop: Some((len / chunk) * chunk),
            vision_spans: Vec::new(),
            multimodal: false,
        }).collect();
        let mut wide_steps = Vec::new();
        while wide.iter().any(|p| p.cursor < p.tokens.len()) {
            let pending: Vec<_> = wide.iter().collect();
            let layout = deepseek_cohort_layout(&pending, chunk);
            for &(lane, ref range) in &layout {
                assert_eq!(range.start % chunk, 0);
                wide[lane].cursor = range.end;
                if wide[lane].stop == Some(range.end) {
                    wide[lane].stop = None;
                }
            }
            wide_steps.push(layout);
        }
        assert_eq!(wide_steps.len(), 99);
        assert_eq!(wide_steps[0].iter().map(|(l, _)| *l).collect::<Vec<_>>(), [1]);
        assert!(wide_steps[1..98].iter().all(|s| s.len() == 4 && s.iter().all(|(_, r)| r.len() == chunk)));
        assert_eq!(wide_steps.last().unwrap().iter().map(|(l, _)| *l).collect::<Vec<_>>(), [0, 1, 2, 3]);

        // Bimodal mix (512 vs 200K): spread exceeds max(4096, min_rem/2), so the short
        // request advances immediately instead of starving behind the 200K prompt.
        let bimodal = [
            TextPrefill {
                schedule: PrefillChunks::Full(chunk),
                tokens: vec![0; 512],
                positions: Vec::new(),
                cursor: 0,
                next_position: 512,
                stop: None, vision_spans: Vec::new(), multimodal: false },
            TextPrefill {
                schedule: PrefillChunks::Full(chunk),
                tokens: vec![0; 200_000],
                positions: Vec::new(),
                cursor: 0,
                next_position: 200_000,
                stop: None, vision_spans: Vec::new(), multimodal: false },
        ];
        let pending: Vec<_> = bimodal.iter().collect();
        let first = deepseek_cohort_layout(&pending, chunk);
        assert_eq!(first, vec![(0, 0..512), (1, 0..chunk)]);

        // Small synthetic fixtures (`width < DEEPSEEK_PREFILL_CHUNK_MIN`) keep advancing every lane
        // on the first cohort call, matching `flash_cohort_tail_layout`'s `>= 1024` gate.
        let synthetic: Vec<_> = [257usize, 256, 255, 254]
            .iter()
            .map(|&len| TextPrefill {
                schedule: PrefillChunks::Full(SNAPSHOT_BLOCK),
                tokens: vec![0; len],
                positions: Vec::new(),
                cursor: 0,
                next_position: len as i32,
                stop: None, vision_spans: Vec::new(), multimodal: false })
            .collect();
        let pending_syn: Vec<_> = synthetic.iter().collect();
        assert_eq!(
            deepseek_cohort_layout(&pending_syn, SNAPSHOT_BLOCK),
            vec![(0, 0..256), (1, 0..256), (2, 0..255), (3, 0..254)]
        );
    }

    #[test]
    fn decode_only_plans_share_the_exact_mtp_cache_domain() {
        let layout = TextLayout {
            kind: ModelKind::Qwen27,
            mtp: true,
            schedule: PrefillChunks::Full(1024),
            source_weights: None,
            effective_weights: [0xAB; 32],
            bos_sink_guard: false,
        };
        let weights = [7; 32];
        for ragged in [false, true] {
            for plan in [Plan::C_QWEN_DFLASH_QMM, Plan::C_VERIFY_NAX_QMV, Plan::C_VERIFY_NAX_SDPA] {
                assert_eq!(
                    layout.session_cache_domain(weights, plan, true, ragged),
                    layout.session_cache_domain(weights, Plan::EXACT, true, ragged),
                );
            }
        }
    }

    #[test]
    fn layout_identity_marks_ragged_state_and_keeps_canonical_bytes() {
        let layout = TextLayout {
            kind: ModelKind::Qwen4Moe35B,
            mtp: true,
            schedule: PrefillChunks::Full(4096),
            source_weights: None,
            effective_weights: [0xAB; 32],
            bos_sink_guard: false,
        };
        let mut canonical = Plan::EXACT.bits().to_le_bytes().to_vec();
        canonical.push(1);
        canonical.extend_from_slice(&4096_u64.to_le_bytes());
        canonical.push(1);
        canonical.extend_from_slice(&[0xAB; 32]);
        assert_eq!(layout.snapshot_identity(Plan::EXACT, true, false), canonical);
        assert_ne!(layout.snapshot_identity(Plan::EXACT, true, true), canonical);
        assert_ne!(layout.snapshot_identity(Plan::EXACT, false, false), canonical);
        let other = TextLayout { effective_weights: [0xCD; 32], ..layout };
        assert_ne!(
            layout.snapshot_identity(Plan::EXACT, true, false),
            other.snapshot_identity(Plan::EXACT, true, false),
        );
        assert_ne!(
            layout.session_cache_domain([7; 32], Plan::EXACT, true, false),
            other.session_cache_domain([7; 32], Plan::EXACT, true, false),
        );
        assert_ne!(
            layout.session_cache_domain([7; 32], Plan::EXACT, true, false),
            layout.session_cache_domain([7; 32], Plan::EXACT, true, true),
        );
        assert_eq!(layout.prefill_boundaries(10_000), [4096, 8192]);
        assert_eq!(layout.snapshot_point(10_000), Some(8192));
        // Only DeepSeek identities carry a prefill version. State that an earlier version stored
        // without the version byte or under v1..=v4 never matches a v5 canonical or ragged key.
        let deepseek = TextLayout { kind: ModelKind::DeepSeek41, ..layout };
        let mut legacy = vec![canonical.clone()];
        for old_v in 1u8..DEEPSEEK_PREFILL_VERSION {
            legacy.push([&canonical[..], &[old_v]].concat());
            legacy.push([&canonical[..], &[old_v, 1]].concat());
        }
        let weights = [7; 32];
        let block_tokens = [42u32; SNAPSHOT_BLOCK];
        let block_key = |plan: &[u8]| {
            crate::context_store::KeyDomain {
                weights,
                precision_plan: plan,
                dialect: b"default",
            }
            .attention(None, SNAPSHOT_BLOCK as u64, &block_tokens, &[])
            .unwrap()
            .key
        };
        assert_eq!(
            block_key(&layout.snapshot_identity(Plan::EXACT, true, false)),
            block_key(&canonical),
        );
        for ragged in [false, true] {
            let identity = deepseek.snapshot_identity(Plan::EXACT, true, ragged);
            assert_eq!(identity[..canonical.len()], canonical);
            assert_eq!(identity[canonical.len()], DEEPSEEK_PREFILL_VERSION);
            let domain = deepseek.session_cache_domain(weights, Plan::EXACT, true, ragged);
            let key = block_key(&identity);
            for old in &legacy {
                assert_ne!(domain, crate::session_cache::Domain::with_effective_weights(
                    weights, layout.effective_weights, old.clone(),
                ));
                assert_ne!(key, block_key(old));
            }
        }
        // Explicit VESPERFORGE_QSA_NATIVE overrides isolate diagnostic A/B snapshots without
        // altering default snapshot keys when the variable is unset.
        let unset = layout.snapshot_identity_with_qsa_override(Plan::EXACT, true, false, None);
        let forced_empty = layout.snapshot_identity_with_qsa_override(
            Plan::EXACT,
            true,
            false,
            Some(std::ffi::OsStr::new("")),
        );
        let forced_off = layout.snapshot_identity_with_qsa_override(
            Plan::EXACT,
            true,
            false,
            Some(std::ffi::OsStr::new("0")),
        );
        let forced_metal = layout.snapshot_identity_with_qsa_override(
            Plan::EXACT,
            true,
            false,
            Some(std::ffi::OsStr::new("metal")),
        );
        assert_eq!(unset, canonical);
        assert_ne!(forced_empty, unset);
        assert_ne!(forced_off, unset);
        assert_ne!(forced_empty, forced_off);
        assert_ne!(forced_metal, unset);
        assert_ne!(forced_off, forced_metal);
        // A last chunk that starts off the 256-token grid has no snapshot point.
        let bounded = TextLayout { schedule: PrefillChunks::Bounded(1000), ..layout };
        assert_eq!(bounded.snapshot_point(1500), None);
    }

    #[test]
    fn cohort_segments_stop_at_the_snapshot_point() {
        let prompt = |len, cursor, stop| TextPrefill {
            schedule: PrefillChunks::Full(4096),
            tokens: vec![0; len],
            positions: Vec::new(),
            next_position: len as i32,
            cursor,
            stop, vision_spans: Vec::new(), multimodal: false };
        let held = prompt(10_000, 4096, Some(8192));
        let free = prompt(10_000, 4096, None);
        assert_eq!(cohort_step_rows(&held, 4096, 8192, true), 4096);
        assert_eq!(cohort_step_rows(&free, 4096, 8192, true), 5904);
        // Past the stop the segment runs to the end of the prompt.
        assert_eq!(cohort_step_rows(&held, 8192, 8192, true), 1808);
        // A short tail cohort ends each held lane at its stop.
        let a = prompt(1300, 768, Some(1024));
        let b = prompt(900, 512, None);
        assert_eq!(flash_cohort_tail_layout(&[&a, &b], 4096), Some(vec![(0, 768..1024), (1, 512..900)]));
    }

    #[test]
    fn flash_cohort_uses_full_segments_at_million_token_contexts() {
        for (kind, len, width, expected, override_segment) in [
            (ModelKind::Qwen4Moe35B, 1_040_000, 1, 4096, None),
            (ModelKind::Qwen4Moe35B, 1_040_000, 4, 4096, None),
            (ModelKind::FlashNext, 998_000, 1, 8192, None),
            (ModelKind::FlashNext, 998_000, 2, 4096, None),
            (ModelKind::FlashNext, 998_000, 4, 4096, None),
            (ModelKind::FlashNext, 998_000, 4, 8192, Some("8192")),
        ] {
            let schedule = flash_prefill_chunk(kind, None, Some(256 << 30), width);
            let (rounds, rows, segment) = flash_cohort_limits(
                schedule, None, override_segment.map(OsStr::new),
            );
            let prompt = TextPrefill {
                tokens: vec![0; len],
                positions: Vec::new(),
                next_position: len as i32,
                schedule,
                cursor: 0,
                stop: None, vision_spans: Vec::new(), multimodal: false };
            let pending = vec![&prompt; width];
            assert_eq!(
                cohort_layout_with_max(&pending, rounds, rows, segment, true),
                [(0, 0..expected)],
            );
        }

        let bounded = TextPrefill {
            tokens: vec![0; 9000],
            positions: Vec::new(),
            next_position: 9000,
            schedule: PrefillChunks::Bounded(1024),
            cursor: 8192,
            stop: None, vision_spans: Vec::new(), multimodal: false };
        assert_eq!(cohort_layout_with_max(&[&bounded], 1, 8192, 8192, true), [(0, 8192..8448)]);
    }

    #[test]
    fn dense_qwen_prefill_defaults_to_1024_and_can_narrow() {
        assert_eq!(qwen27_prefill_chunk(None).end(0, 4096), 1024);
        assert_eq!(qwen27_prefill_chunk(Some(OsStr::new("256"))).end(0, 4096), 256);
        let wide = qwen27_prefill_chunk(Some(OsStr::new("1024")));
        assert_eq!(wide.end(1024, 4096), 2048);
        assert_eq!(wide.end(1024, 1200), 1200);
    }

    #[test]
    fn dense_qwen_cohort_rows_default_to_1024_with_env_override() {
        assert_eq!(qwen_cohort_rows(None), 1024);

        // Explicit VESPERFORGE_QWEN_COHORT_ROWS overrides the 1024 default.
        assert_eq!(qwen_cohort_rows(Some(OsStr::new("1024"))), 1024);
        assert_eq!(qwen_cohort_rows(Some(OsStr::new("2048"))), 2048);
        assert_eq!(qwen_cohort_rows(Some(OsStr::new("4096"))), 4096);
        // Invalid values fall back to 1024.
        assert_eq!(qwen_cohort_rows(Some(OsStr::new("1000"))), 1024);
        assert_eq!(qwen_cohort_rows(Some(OsStr::new("8192"))), 1024);
    }

    #[test]
    fn flash_next_prefill_grid_at_the_large_host_threshold() {
        for (memory, lanes, width) in [
            ((192 << 30) - 1, 1, 2048),
            (192 << 30, 1, 8192),
            (192 << 30, 4, 4096),
        ] {
            let chunks = flash_prefill_chunk(ModelKind::FlashNext, None, Some(memory), lanes);
            assert_eq!(chunks.end(0, 998_000), width);
            assert_eq!(chunks.end(width, 998_000), 2 * width);
        }
    }

    #[test]
    fn flash_prefill_limits() {
        use PrefillChunks::{Bounded, Full};

        for (setting, expected) in [
            (None, Full(1024)),
            (Some("0"), Full(256)),
            (Some("256"), Full(256)),
            (Some("512"), Bounded(512)),
            (Some("1024"), Bounded(1024)),
            (Some("512-full"), Full(512)),
            (Some("1024-full"), Full(1024)),
            (Some("2048"), Full(2048)),
            (Some("4096"), Full(4096)),
            (Some("8192"), Full(8192)),
            (Some("8192-wide"), Full(8192)),
        ] {
            assert_eq!(flash_prefill_chunk(ModelKind::FlashNext, setting.map(OsStr::new), None, 1), expected);
        }
        // No length cliff: the default stays on full chunks through 1M-token contexts.
        assert_eq!(flash_prefill_chunk(ModelKind::FlashNext, None, Some(191 << 30), 1), Full(2048));
        assert_eq!(flash_prefill_chunk(ModelKind::FlashNext, None, Some(192 << 30), 1), Full(8192));
        assert_eq!(
            flash_prefill_chunk(ModelKind::FlashNext, Some(OsStr::new("8192")), Some(192 << 30), 4),
            Full(8192)
        );
        assert_eq!(flash_prefill_chunk(ModelKind::Qwen4Moe35B, None, Some(256 << 30), 1), Full(4096));
        assert!(Full(4096).qwen4_grouped() && Full(2048).qwen4_grouped() && !Full(1024).qwen4_grouped());
        assert_eq!(flash_prefill_chunk(ModelKind::Qwen4Moe35B, Some(OsStr::new("4096")), Some(256 << 30), 1), Full(4096));
        assert_eq!(flash_prefill_chunk(ModelKind::Qwen4Moe35B, Some(OsStr::new("1024")), Some(256 << 30), 1), Bounded(1024));
        for (cores, expected) in [
            (0, Full(4096)),
            (10, Full(1024)),
            (16, Full(1024)),
            (40, Full(1024)),
            (59, Full(1024)),
            (60, Full(4096)),
            (64, Full(4096)),
            (80, Full(4096)),
        ] {
            assert_eq!(
                prefill_schedule_for_cores(ModelKind::Qwen4Moe35B, cores),
                expected,
                "cores={cores}"
            );
        }
        assert_eq!(
            flash_prefill_chunk_for_cores(
                ModelKind::Qwen4Moe35B,
                Some(OsStr::new("2048")),
                Some(256 << 30),
                1,
                10,
            ),
            Full(2048)
        );
        // Exercise the native GPU core-count probe FFI on this host.
        assert!(device_gpu_cores() < 1024);
        assert_eq!(bailing_prefill_chunk(None), 1024);
        assert_eq!(bailing_prefill_chunk(Some(64 << 30)), 1024);
        assert_eq!(bailing_prefill_chunk(Some(128 << 30)), 4096);
        assert_eq!(bailing_prefill_chunk(Some(256 << 30)), 4096);
        assert_eq!(Full(2048).end(1_046_528, 1_048_576), 1_048_576);
        assert_eq!(Full(1024).end(262_144, 1_000_000), 263_168);

        assert_eq!(Bounded(1024).end(7168, 9000), 8192);
        assert_eq!(Bounded(1024).end(8192, 9000), 8448);
        assert_eq!(Bounded(1024).end(8448, 8449), 8449);
        assert_eq!(Full(512).end(8192, 31886), 8704);
        assert_eq!(Full(1024).end(8192, 31886), 9216);
        assert_eq!(Full(2048).end(8192, 31886), 10240);
        assert_eq!(Full(4096).end(8192, 31886), 12288);
        assert_eq!(Full(4096).end(28672, 31886), 31886);
        assert_eq!(Full(4096).end(61440, 65536), 65536);
    }

    #[test]
    fn grouped_prefill_keeps_the_qualified_short_schedule_with_long_group8_disabled() {
        use ForwardMode::{GroupedPrefill, Prefill};
        use PrefillChunks::{Bounded, Full};

        let off = Some(OsStr::new("0"));
        for len in [1024, 1025, 7544, 15_968, 16_384] {
            assert_eq!(Full(1024).forward_mode_with_long_group8(len, true, off), GroupedPrefill);
            assert_eq!(Full(1024).forward_mode_with_long_group8(len, false, off), Prefill);
        }
        for len in [1023, 16_385, 32_768, 65_536] {
            assert_eq!(Full(1024).forward_mode_with_long_group8(len, true, off), Prefill);
        }
        for schedule in [Bounded(1024), Full(256), Full(512), Full(2048), Full(4096)] {
            assert_eq!(schedule.forward_mode_with_long_group8(7544, true, off), Prefill);
        }
    }

    #[test]
    fn extended_group8_defaults_on_and_keeps_its_schedule_guards() {
        use ForwardMode::{GroupedPrefill, Prefill};
        use PrefillChunks::{Bounded, Full};

        for setting in [None, Some(OsStr::new("1")), Some(OsStr::new("enabled"))] {
            for len in [16_385, 32_768, 65_536, 200_000, 262_144, 262_145, 1_000_000, 1_048_576] {
                assert_eq!(Full(1024).forward_mode_with_long_group8(len, true, setting), GroupedPrefill);
                assert_eq!(Full(1024).forward_mode_with_long_group8(len, false, setting), Prefill);
                assert_eq!(Bounded(1024).forward_mode_with_long_group8(len, true, setting), Prefill);
                assert_eq!(Full(2048).forward_mode_with_long_group8(len, true, setting), Prefill);
                assert_eq!(Full(4096).forward_mode_with_long_group8(len, true, setting), Prefill);
            }
        }
    }

    #[test]
    fn retired_sessions_wait_only_with_known_normal_memory_above_the_watermark() {
        let watermark = 20 << 30;
        for (memory, due) in [
            (Some((watermark, 1)), false),
            (Some((watermark - 1, 1)), true),
            (Some((u64::MAX, 2)), true),
            (Some((u64::MAX, 4)), true),
            (None, true),
        ] {
            assert_eq!(retired_memory_due(memory, watermark), due.then_some("memory"), "{memory:?}");
        }
    }

    #[test]
    fn vision_rows_are_partitioned_at_wide_chunk_seams() {
        let span = NativeSpan {
            embedding: std::ptr::null(),
            offset: 1900,
            first_row: 0,
            rows: 2700,
        };
        for width in [256, 512, 1024, 2048, 4096] {
            let mut start = 0;
            let mut next_row = 0;
            while start < 5000 {
                let end = PrefillChunks::Full(width).end(start, 5000);
                if let Some(part) = span.intersect(start, end) {
                    assert_eq!(part.first_row, next_row);
                    assert_eq!(start + part.offset, span.offset + next_row);
                    assert!(part.offset + part.rows <= end - start);
                    next_row += part.rows;
                }
                start = end;
            }
            assert_eq!(next_row, span.rows);
        }
    }

    #[test]
    fn batched_mtp_routes_every_text_family_and_validates_lanes() {
        let lane = |consumed: usize, next_position: i32, glm_schedule| MtpLaneFacts {
            ready: true,
            plan: Plan::EXACT,
            consumed,
            context_len: 64,
            next_position,
            glm_schedule,
        };
        // Qwen families verify at the next rotary position.
        for (kind, route) in [
            (ModelKind::FlashNext, MtpBatchRoute::Flash),
            (ModelKind::Qwen4Moe35B, MtpBatchRoute::Flash),
            (ModelKind::Qwen27, MtpBatchRoute::Qwen27),
        ] {
            let (got, plan, positions) = mtp_batch_route(kind, &[lane(10, 12, None), lane(20, 21, None)]).unwrap();
            assert_eq!((got, plan), (route, Plan::EXACT));
            let candidate = Plan::C_VERIFY_NAX_QMV;
            let lanes = [MtpLaneFacts { plan: candidate, ..lane(10, 12, None) }; 4];
            assert_eq!(mtp_batch_route(kind, &lanes).unwrap(), (route, candidate, vec![12; 4]));
            assert!(mtp_batch_route(kind, &[lanes[0], lane(20, 21, None)]).is_err());
            assert_eq!(positions, [12, 21]);
        }
        // GLM verifies at the consumed count and needs one shared schedule.
        let (route, plan, positions) =
            mtp_batch_route(ModelKind::Glm53, &[lane(10, 99, Some(7)), lane(62, 99, Some(7))]).unwrap();
        assert_eq!((route, plan), (MtpBatchRoute::Glm { flags: 7 }, Plan::EXACT));
        assert_eq!(positions, [10, 62]);
        assert_eq!(
            mtp_batch_route(ModelKind::Glm53, &[lane(63, 0, Some(7))]).unwrap_err().kind(),
            TextErrorKind::ContextLimit,
        );
        assert_eq!(TextError::from("failed to restore context").kind(), TextErrorKind::Other);
        assert!(mtp_batch_route(ModelKind::Glm53, &[lane(1, 0, Some(7)), lane(1, 0, Some(5))]).is_err());
        assert!(mtp_batch_route(ModelKind::Glm53, &[lane(1, 0, None)]).is_err());
        // Bailing verifies at the consumed count across 1..4 exact lanes.
        let (route, plan, positions) =
            mtp_batch_route(ModelKind::Bailing, &[lane(10, 99, None), lane(62, 99, None)]).unwrap();
        assert_eq!((route, plan), (MtpBatchRoute::Bailing, Plan::EXACT));
        assert_eq!(positions, [10, 62]);
        assert_eq!(
            mtp_batch_route(ModelKind::Bailing, &[lane(63, 0, None)]).unwrap_err().kind(),
            TextErrorKind::ContextLimit,
        );
        // Width, readiness, exactness and position overflow.
        assert!(mtp_batch_route(ModelKind::Qwen27, &[]).is_err());
        assert!(mtp_batch_route(ModelKind::Qwen27, &[lane(0, 0, None); 5]).is_err());
        assert!(mtp_batch_route(ModelKind::Qwen27, &[MtpLaneFacts { ready: false, ..lane(0, 0, None) }]).is_err());
        assert!(mtp_batch_route(ModelKind::FlashNext, &[MtpLaneFacts { plan: Plan::C_QWEN_DFLASH_QMM, ..lane(0, 0, None) }]).is_err());
        assert!(mtp_batch_route(ModelKind::FlashNext, &[lane(0, i32::MAX - 1, None)]).is_err());
        assert!(mtp_batch_route(ModelKind::Moss, &[lane(0, 0, None)]).is_err());
    }

    #[test]
    fn batch_guard_matches_the_actual_dispatch_width() {
        let candidate = Plan::C_VERIFY_NAX_QMV;
        assert_eq!(resolve_decode_batch_plan(&[candidate], |_| true).unwrap(), Plan::EXACT);
        assert_eq!(resolve_decode_batch_plan(&[candidate], |_| false).unwrap(), candidate);
        assert_eq!(resolve_decode_batch_plan(&[candidate, Plan::EXACT], |_| true).unwrap(), Plan::EXACT);
        for width in 2..=4 {
            assert_eq!(resolve_decode_batch_plan(&vec![candidate; width], |_| true).unwrap(), candidate);
        }
        let greedy = SamplingSpec::default();
        let sampled = SamplingSpec { temperature: 1.0, ..greedy.clone() };
        let sampling = [(&greedy, None), (&sampled, None)];
        assert_eq!(resolve_sampled_decode_batch_plan(&mut [candidate; 2], &sampling, |_| true).unwrap(),
                   Plan::EXACT);
        assert!(resolve_sampled_decode_batch_plan(&mut [candidate; 2], &sampling, |_| false).is_err());
        assert_eq!(resolve_sampled_decode_batch_plan(&mut [candidate; 2], &[(&sampled, None); 2], |_| false).unwrap(),
                   Plan::EXACT);

        let sdpa = Plan::C_VERIFY_NAX_SDPA;
        let combined = candidate | sdpa;
        let mask_words = [1u32];
        assert_eq!(resolve_decode_batch_plan(&[sdpa], |_| true).unwrap(), sdpa);
        assert_eq!(single_decode_plan(sdpa, false, true), Plan::EXACT);
        assert_eq!(single_decode_plan(sdpa, true, true), Plan::EXACT);
        assert_eq!(single_decode_plan(sdpa, false, false), sdpa);
        assert_eq!(single_decode_plan(combined, false, true), Plan::EXACT);
        assert_eq!(single_decode_plan(combined, false, false), combined);
        assert_eq!(
            resolve_sampled_decode_batch_plan(&mut [sdpa], &[(&greedy, Some(&mask_words[..]))], |_| false).unwrap(),
            Plan::EXACT
        );
        assert_eq!(
            resolve_sampled_decode_batch_plan(&mut [sdpa; 2], &[(&greedy, Some(&mask_words[..])); 2], |_| false).unwrap(),
            Plan::EXACT
        );
        assert_eq!(resolve_sampled_decode_batch_plan(&mut [sdpa; 2], &[(&sampled, None); 2], |_| false).unwrap(),
                   Plan::EXACT);
        assert!(resolve_sampled_decode_batch_plan(&mut [sdpa; 2], &sampling, |_| true).is_err());
    }

    #[test]
    fn qwen27_mtp_route_uses_effective_decode_plans() {
        let qmv = Plan::C_VERIFY_NAX_QMV;
        let qmm = Plan::C_QWEN_DFLASH_QMM;
        for (plans, allowed) in [
            (vec![qmv], true),
            (vec![qmv; 2], true),
            (vec![qmv; 4], true),
            (vec![qmm], false),
            (vec![qmv | qmm], false),
        ] {
            let effective = crate::precision::effective_decode_plans(&plans);
            let lanes: Vec<_> = effective
                .iter()
                .enumerate()
                .map(|(i, plan)| MtpLaneFacts {
                    ready: true,
                    plan: *plan,
                    consumed: i,
                    context_len: 64,
                    next_position: i as i32,
                    glm_schedule: None,
                })
                .collect();
            let route = mtp_batch_route(ModelKind::Qwen27, &lanes);
            if allowed {
                assert_eq!(
                    route.unwrap(),
                    (MtpBatchRoute::Qwen27, effective[0], (0..plans.len() as i32).collect::<Vec<_>>()),
                );
            } else {
                assert_eq!(
                    route.unwrap_err().to_string(),
                    "MTP lanes must be ready and share a supported decode plan",
                );
            }
        }
    }

    /// Write one synthetic PLE table and return its tensor names and payload bytes.
    fn write_ple_table(path: &Path) -> (Vec<String>, u64) {
        use std::io::Write;
        let rows = 11usize;
        let prefix = ple::prefix(1);
        let comps = [("weight", "U32", 16usize, 4usize), ("scales", "BF16", 4, 2), ("biases", "BF16", 4, 2)];
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        let mut names = Vec::new();
        for shard in 0..ple::SHARDS {
            for (suffix, dtype, cols, item_size) in comps {
                let bytes = rows * cols * item_size;
                let start = data.len();
                data.extend((0..bytes).map(|i| (shard + i) as u8));
                let name = format!("{prefix}{shard}.{suffix}");
                header.insert(
                    name.clone(),
                    serde_json::json!({
                        "dtype": dtype,
                        "shape": [rows, cols],
                        "data_offsets": [start, data.len()],
                    }),
                );
                names.push(name);
            }
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut f = fs::File::create(path).unwrap();
        f.write_all(&(header_bytes.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&header_bytes).unwrap();
        f.write_all(&data).unwrap();
        (names, data.len() as u64)
    }

    #[test]
    fn deepseek_digest_worker_yields_and_observes_drop() {
        use std::sync::mpsc::sync_channel;

        let (release_tx, release_rx) = sync_channel(0);
        let (result_tx, result_rx) = sync_channel(0);
        let mut loader = TextModelLoader::new(async move {
            load_io(cooperative_load(), move |cancel| {
                release_rx.recv().unwrap();
                let result = crate::weight_digest::check_cancelled(cancel);
                result_tx.send(result.unwrap_err().kind()).unwrap();
                Ok(())
            })
            .await
            .unwrap();
            unreachable!("dropped load cannot complete")
        });
        let (step, waiting_io) = poll_load_io(|| loader.step());
        assert!(step.is_pending() && waiting_io);
        let (step, waiting_io) = poll_load_io(|| loader.step());
        assert!(step.is_pending() && waiting_io);
        assert!(!poll_load_io(|| std::task::Poll::Pending::<()>).1);
        drop(loader);
        release_tx.send(()).unwrap();
        assert_eq!(result_rx.recv().unwrap(), std::io::ErrorKind::Interrupted);
    }

    #[test]
    fn deepseek41_cooperative_load_runs_tokenizer_and_digest_in_background() {
        let (fixture, _) = super::deepseek41_fixture::Fixture::new();
        let root = &fixture.0;
        let mut loader = TextModelLoader::new(TextModel::deepseek41_steps_with_hooks(
            root, 1, None, Some(false), None, TextModel::TEST_DEEPSEEK41_WIRED_LIMITS, false, || Ok(()), || Ok(()),
        ));
        let mut saw_waiting_io = false;
        let loaded = loop {
            let (poll, waiting_io) = poll_load_io(|| loader.step());
            saw_waiting_io |= waiting_io;
            if let std::task::Poll::Ready(result) = poll {
                break result.unwrap();
            }
        };
        assert!(saw_waiting_io, "cooperative DeepSeek load must yield while building Engram tokenizer map and digest");
        assert!(loaded.deepseek_engram.is_some());
    }

    #[test]
    fn safetensors_cursor_reuses_its_header_and_drops_between_batches() {
        use std::os::unix::fs::FileExt;

        let checkpoint = TableCheckpoint::new("stepped");
        let source = checkpoint.pin();
        let model = ple_stream_model(&checkpoint, checkpoint.pin(), true);
        let file = source.shard(&checkpoint.table).unwrap();
        let mut reader = TextShardLoad::open(file, &checkpoint.table).unwrap();
        let names = &checkpoint.names;
        let mut loading = TextModelLoader::new(async {
            reader.step(&model, &names[..1])?;
            yield_load_step().await;
            reader.step(&model, &names[1..2])?;
            yield_load_step().await;
            unreachable!("only two batches should be loaded")
        });
        let (step, bytes) = loading.step_with_progress();
        assert!(step.is_pending());
        assert!(bytes > 0);
        // A fresh parse now fails, but the open cursor still knows the payload offsets.
        fs::OpenOptions::new().write(true).open(&checkpoint.table).unwrap()
            .write_all_at(&0u64.to_le_bytes(), 0).unwrap();
        assert!(TextShardLoad::open(file, &checkpoint.table).is_err());
        let (step, bytes) = loading.step_with_progress();
        assert!(step.is_pending());
        assert!(bytes > 0);
        drop(loading);
        drop(reader);
    }

    /// A checkpoint directory with a config, one PLE table shard and one backbone shard.
    struct TableCheckpoint {
        root: PathBuf,
        table: PathBuf,
        backbone: PathBuf,
        names: Vec<String>,
        bytes: u64,
    }

    const BACKBONE_TENSOR: &str = "language_model.model.norm.weight";

    impl TableCheckpoint {
        fn new(tag: &str) -> Self {
            let root = std::env::temp_dir().join(format!("vf-table-{tag}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&root);
            fs::create_dir_all(&root).unwrap();
            fs::write(root.join("config.json"), "{}").unwrap();
            let table = root.join("model-00002-of-00002.safetensors");
            let (names, bytes) = write_ple_table(&table);
            let backbone = root.join("model-00001-of-00002.safetensors");
            write_backbone(&backbone, 0x3f);
            let mut weight_map: BTreeMap<&str, &str> =
                names.iter().map(|name| (name.as_str(), "model-00002-of-00002.safetensors")).collect();
            weight_map.insert(BACKBONE_TENSOR, "model-00001-of-00002.safetensors");
            fs::write(
                root.join("model.safetensors.index.json"),
                serde_json::json!({ "weight_map": weight_map }).to_string(),
            )
            .unwrap();
            Self { root, table, backbone, names, bytes }
        }

        fn pin(&self) -> PinnedSource {
            PinnedSource::open(&self.root).unwrap()
        }

        fn digests(&self) -> PathBuf {
            self.root.join("digests")
        }

        fn fingerprint(&self) -> [u8; 32] {
            crate::session_cache::weights_fingerprint_in_cache(&self.root, Some(&self.digests())).unwrap()
        }

        /// Replace `path` by an atomic rename of a copy whose last byte differs or not.
        fn replace(&self, path: &Path, edit: bool) {
            let staged = self.root.join("staged");
            fs::copy(path, &staged).unwrap();
            if edit {
                overwrite_last_byte(&staged);
            }
            fs::rename(&staged, path).unwrap();
        }
    }

    impl Drop for TableCheckpoint {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    /// Write one BF16 vector shard whose bytes all equal `fill`.
    fn write_backbone(path: &Path, fill: u8) {
        use std::io::Write;
        let header = serde_json::to_vec(&serde_json::json!({
            BACKBONE_TENSOR: { "dtype": "BF16", "shape": [8], "data_offsets": [0, 16] },
        }))
        .unwrap();
        let mut f = fs::File::create(path).unwrap();
        f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&header).unwrap();
        f.write_all(&[fill; 16]).unwrap();
    }

    /// A model whose PLE table streams from load or starts resident with a standby stream.
    /// It loads its backbone shard and table through the pinned files of `checkpoint`.
    fn ple_stream_model(checkpoint: &TableCheckpoint, source: PinnedSource, at_load: bool) -> TextModel {
        use crate::engram_stream::EngramStreamBuilder;
        let (path, names, expected_bytes) = (&checkpoint.table, &checkpoint.names, checkpoint.bytes);
        let mut builder = EngramStreamBuilder::new(1 << 20);
        let mut loader = ple::Loader::new(ple::Layout::for_geometry(128, 32, 4).unwrap());
        let prefix = ple::prefix(1);
        let pinned = || source.shard(path).cloned();
        assert!(loader.indexed(ple::indexed_names(&prefix, names), pinned, builder.files_mut()).unwrap());
        assert_eq!(loader.finish_into(1, &mut builder), Some(expected_bytes));
        let engine = builder.finish().unwrap();
        let plan = [1u8, 3u8];
        let mut native = std::ptr::null_mut();
        native_call(|err, cap| unsafe {
            vf_text_model_new(
                plan.as_ptr(),
                plan.len(),
                248_044,
                8,
                true,
                64,
                4,
                0,
                false,
                false,
                &mut native,
                err,
                cap,
            )
        })
        .unwrap();
        let mut model = TextModel {
            native: NonNull::new(native).unwrap(),
            routing: KernelRouting::from_env(),
            vocab_size: 248_320,
            max_context: 4096,
            spatial_merge_size: 2,
            kind: ModelKind::Qwen4Moe35B,
            ple_tables: None,
            ple_table_meta: None,
            glm_embedding: None,
            text_embedding: None,
            deepseek_engram: None,
            stream_mode: StreamMode::Auto,
            low_watermark_bytes: engram_stream::DEFAULT_LOW_WATERMARK_MIB << 20,
            ignore_live_host_pressure: false,
            has_standby_tables: !at_load,
            resident_tables_evicted: Arc::new(AtomicBool::new(at_load)),
            loaded_weight_bytes: expected_bytes,
            streamed_table_bytes: if at_load { expected_bytes } else { 0 },
            evicted_table_bytes: AtomicU64::new(0),
            last_memory_probe_ns: AtomicU64::new(0),
            last_kv_probe_bucket: AtomicU64::new(0),
            glm_prefill_width: None,
            streams: 1,
            mtp: false,
            policy_cap_bytes: None,
            source_weight_fingerprint: None,
            _allocator_lease: None,
            source: None,
            effective_weight_fingerprint: [0; 32],
            has_bos_sink_guard: false,
            defers_prefill: false,
        };

        if at_load {
            engine.activate();
        } else {
            model.load_shard(&pinned().unwrap(), path, names).unwrap();
        }
        let backbone = &checkpoint.backbone;
        model
            .load_shard(source.shard(backbone).unwrap(), backbone, &[BACKBONE_TENSOR.into()])
            .unwrap();
        model.set_engram_stream(engine, at_load);
        model.source = Some(Arc::new(source));
        model
    }

    #[test]
    fn probe_resident_projects_kv_growth_before_either_limit_is_crossed() {
        let gib = 1_u64 << 30;
        let checkpoint = TableCheckpoint::new("projected-eviction");
        for (tokens, width, evict) in [(8192, 1, false), (8192, 4, false),
                                       (32768, 1, false), (32768, 4, false),
                                       (131072, 1, false), (131072, 4, true)] {
            let growth = projected_kv_growth(ModelKind::Qwen4Moe35B, 0, tokens, Some((tokens, tokens)), false) * width;
            for (host, metal) in [(Some((18 * gib, 1)), None), (None, Some((33 * gib, 48 * gib)))] {
                let mut model = ple_stream_model(&checkpoint, checkpoint.pin(), false);
                model.low_watermark_bytes = 48 * gib / 5;
                // Throttling may skip a normal poll, but must inspect a pending allocation.
                model.last_memory_probe_ns.store(u64::MAX, Ordering::Relaxed);
                model.last_kv_probe_bucket.store(u64::MAX, Ordering::Relaxed);
                model.probe_resident_tables(false, tokens, growth, || host, || metal).unwrap();
                assert_eq!(model.resident_tables_evicted.load(Ordering::Acquire), evict,
                           "tokens={tokens} width={width} host={host:?} metal={metal:?}");
            }
        }
    }

    #[test]
    fn probe_resident_charges_only_new_slabs_with_family_geometry() {
        for (kind, bytes, index_bytes) in [
            (ModelKind::Qwen4Moe35B, 10 * 2048, 10 * 64),
            (ModelKind::FlashNext, 12 * 2048, 12 * 64),
            (ModelKind::Qwen27, 16 * 4096, 0),
            (ModelKind::Glm53, 11 * 1024, 11 * 64),
        ] {
            assert_eq!(projected_kv_growth(kind, 100, 256, None, false), 0);
            assert_eq!(projected_kv_growth(kind, 256, 257, None, false), 256 * bytes);
            assert_eq!(projected_kv_growth(kind, 0, 131072, Some((131072, 131072)), false),
                       131072 * (bytes + index_bytes));
            assert_eq!(projected_kv_growth(kind, 32767, 32768, Some((65536, 65536)), false), 0);
            let pool_growth = if kind == ModelKind::Glm53 { (30_000 - 16_384) * 128 * 2 * 11 } else { 0 };
            assert_eq!(
                projected_kv_growth(kind, 60_000, 68_192, Some((120_000, 120_000)), false),
                (120_000 - 65_536) * bytes + pool_growth,
            );
            for (current, projected, limits) in [
                (32_769, 32_770, (32_896, 32_896)),
                (65_537, 65_538, (120_000, 120_000)),
                (80, 81, (100, 300)),
            ] {
                assert_eq!(projected_kv_growth(kind, current, projected, Some(limits), false), 0);
            }
            assert_eq!(projected_kv_growth(kind, 100, 101, Some((100, 300)), false),
                       match kind {
                           ModelKind::Glm53 | ModelKind::Qwen27 => 156 * bytes,
                           _ => 156 * bytes + 200 * index_bytes,
                       });
        }
    }

    #[test]
    fn qsa_snapshot_slots_covers_restored_and_append_pages_without_overflow() {
        let gib = 1_u64 << 30;
        let layers = 10_u64;
        let per_page = layers * CELL_BYTES as u64;
        let max_pages = (i32::MAX as usize / QSA_PAGE_ROWS) as i32;
        for (available, default_budget) in [
            (None, 2048_usize),
            (Some(64 * gib), ((64 * gib) / 16 / per_page).clamp(1, 8192) as usize),
            (Some(16 * gib), ((16 * gib) / 16 / per_page).clamp(1, 8192) as usize),
        ] {
            for restored in [256_usize, 4352, 16640, 65792] {
                let base_budget = default_budget.min(restored / QSA_PAGE_ROWS + QSA_SNAPSHOT_RESERVE_PAGES);
                assert_eq!(
                    qsa_snapshot_slots_demand(restored, restored, layers, None, available, false, 4096),
                    base_budget as i32,
                    "zero append must preserve the existing budget for restored={restored}",
                );
                for delta in [0_usize, 8192, 32767, 32768, 32769, 65536] {
                    let total = restored + delta;
                    let dirty_pages = delta.div_ceil(QSA_PAGE_ROWS);
                    let expected = (base_budget + dirty_pages) as i32;
                    let got = qsa_snapshot_slots_demand(restored, total, layers, None, available, false, 4096);
                    assert_eq!(
                        got, expected,
                        "available={available:?} restored={restored} delta={delta}",
                    );
                    assert!(
                        got as usize >= dirty_pages + base_budget,
                        "slot budget must keep cold headroom above dirty pages",
                    );
                }
            }
        }
        assert_eq!(qsa_snapshot_slots_demand(4352, 4352 + 32768, layers, Some(96), None, false, 4096), 96);
        assert_eq!(qsa_snapshot_slots_demand(4352, 4352 + 32768, layers, Some(usize::MAX), None, false, 4096), max_pages);
        assert_eq!(qsa_snapshot_slots_demand(usize::MAX, usize::MAX, layers, None, None, false, 4096), 2048);
        assert_eq!(qsa_snapshot_slots_demand(0, usize::MAX, layers, None, None, false, 4096), max_pages);
        assert_eq!(qsa_snapshot_slots_demand(256, 256 + 32768, 0, None, Some(64 * gib), false, 4096), 256 / 32 + 256 + 1024);

        // Memory capping lives solely in finalize_pages under None, 2 GiB, 0, and 16 GiB -> 1 GiB / 0.
        let fallback_cap = (QSA_SNAPSHOT_FALLBACK_MAX_BYTES / per_page) as i32;
        let tokens_512k = vec![0_u32; 524_288];
        let plan_fallback = plan_snapshot_prefill_growth(
            ModelKind::Qwen4Moe35B, None, false, 0, &tokens_512k, Some(layers), None, None,
        );
        assert!(plan_fallback.demand_pages > fallback_cap);
        assert_eq!(
            plan_fallback.finalize_pages(layers, None, None),
            fallback_cap,
            "fallback max_bytes cap must bound huge append allocation",
        );

        let tokens_64k_append = vec![0_u32; 4352 + 65536];
        let plan_2gib = plan_snapshot_prefill_growth(
            ModelKind::Qwen4Moe35B, None, false, 4352, &tokens_64k_append, Some(layers), None, Some(2 * gib),
        );
        assert_eq!(
            plan_2gib.demand_pages,
            ((2 * gib / 16 / per_page) as usize + 65536 / QSA_PAGE_ROWS) as i32,
            "uncapped demand must expose full growth for eviction probing",
        );
        assert_eq!(
            plan_2gib.finalize_pages(layers, None, Some(2 * gib)),
            ((2 * gib / 2) / per_page) as i32,
            "2 GiB available memory must cap initial slots to 1 GiB",
        );

        let plan_zero = plan_snapshot_prefill_growth(
            ModelKind::Qwen4Moe35B, None, false, 4352, &tokens_64k_append, Some(layers), None, Some(0),
        );
        assert_eq!(
            plan_zero.finalize_pages(layers, None, Some(0)),
            1,
            "zero available memory must clamp safely to one slot",
        );

        let tokens_32k_32k = vec![0_u32; 32768 + 32768];
        let plan_16gib = plan_snapshot_prefill_growth(
            ModelKind::Qwen4Moe35B, None, false, 32768, &tokens_32k_32k, Some(layers), None, Some(16 * gib),
        );
        assert_eq!(
            plan_16gib.finalize_pages(layers, None, Some(gib)),
            ((gib / 2) / per_page) as i32,
            "16 GiB to 1 GiB drop must cap below old cold_slots to 512 MiB",
        );
        assert_eq!(
            plan_16gib.finalize_pages(layers, None, Some(0)),
            1,
            "16 GiB to 0 drop must clamp to one slot",
        );
        assert_eq!(
            plan_16gib.finalize_pages(layers, Some(usize::MAX), Some(0)),
            max_pages,
            "explicit configured override must keep max_pages bound",
        );
    }

    #[test]
    fn snapshot_prefix_append_projects_kv_growth_for_total_tokens() {
        let gib = 1_u64 << 30;
        let checkpoint = TableCheckpoint::new("snapshot-append-eviction");
        let restored = 4352_usize;
        let total_tokens = restored + 32768;
        let restored_tokens = vec![0_u32; restored];
        let append_tokens = vec![0_u32; total_tokens];
        let layers = 10_u64;
        let per_page = layers * CELL_BYTES as u64;

        for kind in [
            ModelKind::Qwen4Moe35B,
            ModelKind::FlashNext,
            ModelKind::Qwen27,
            ModelKind::Glm53,
        ] {
            let plan_restored =
                plan_snapshot_prefill_growth(kind, None, false, restored, &restored_tokens, None, None, None);
            let plan_total =
                plan_snapshot_prefill_growth(kind, None, false, restored, &append_tokens, None, None, None);
            assert_eq!(plan_total.projected_tokens, total_tokens);
            assert_eq!(plan_total.finalize_pages(layers, None, None), 0);
            assert!(
                plan_total.growth > plan_restored.growth,
                "kind={kind:?} total={total_tokens} must exceed restored={restored} growth",
            );
        }

        // Verify the production paged planning helper distinguishes total_tokens from restored.
        let paged_restored = plan_snapshot_prefill_growth(
            ModelKind::Qwen4Moe35B, None, false, restored, &restored_tokens, Some(layers), None, None,
        );
        let paged_total = plan_snapshot_prefill_growth(
            ModelKind::Qwen4Moe35B, None, false, restored, &append_tokens, Some(layers), None, None,
        );
        assert_eq!(paged_total.projected_tokens, total_tokens);
        assert!(paged_total.demand_pages > paged_restored.demand_pages);
        assert!(paged_total.growth > paged_restored.growth);
        assert_eq!(paged_total.finalize_pages(layers, None, None), paged_total.demand_pages);

        // When live cold promotion is enabled, short prefix (4K) + long suffix (262K) bounds
        // slots to the chunk working set instead of holding the entire suffix dirty in RAM.
        let long_tokens = vec![0_u32; 262_144];
        let live_plan = plan_snapshot_prefill_growth_with(
            ModelKind::FlashNext,
            None,
            false,
            4096,
            &long_tokens,
            Some(12),
            None,
            Some(24 * gib),
            true,
            4096,
        );
        let non_live_plan = plan_snapshot_prefill_growth_with(
            ModelKind::FlashNext,
            None,
            false,
            4096,
            &long_tokens,
            Some(12),
            None,
            Some(24 * gib),
            false,
            4096,
        );
        assert!(
            (641..=2048).contains(&live_plan.demand_pages),
            "live-promoting demand_pages={} must stay bounded to chunk working set",
            live_plan.demand_pages
        );
        assert!(live_plan.demand_pages < non_live_plan.demand_pages);
        assert!(live_plan.growth < non_live_plan.growth);

        // Place host headroom strictly between paged_restored and paged_total so only total_tokens evicts.
        let low_watermark = 8 * gib;
        let host_available = low_watermark + paged_restored.growth + (paged_total.growth - paged_restored.growth) / 2;
        for (plan, expect_evict) in [(paged_restored, false), (paged_total, true)] {
            let mut model = ple_stream_model(&checkpoint, checkpoint.pin(), false);
            model.low_watermark_bytes = low_watermark;
            model.last_memory_probe_ns.store(u64::MAX, Ordering::Relaxed);
            model.last_kv_probe_bucket.store(u64::MAX, Ordering::Relaxed);
            model
                .probe_resident_tables(
                    false,
                    plan.projected_tokens,
                    plan.growth,
                    || Some((host_available, 1)),
                    || None,
                )
                .unwrap();
            assert_eq!(
                model.resident_tables_evicted.load(Ordering::Acquire),
                expect_evict,
                "paged snapshot eviction mismatch for tokens={}",
                plan.projected_tokens,
            );
        }

        // Verify the non-paged planning path also distinguishes total_tokens from restored.
        let non_paged_restored = plan_snapshot_prefill_growth(
            ModelKind::Qwen27, None, false, restored, &restored_tokens, None, None, None,
        );
        let non_paged_total = plan_snapshot_prefill_growth(
            ModelKind::Qwen27, None, false, restored, &append_tokens, None, None, None,
        );
        let non_paged_host =
            low_watermark + non_paged_restored.growth + (non_paged_total.growth - non_paged_restored.growth) / 2;
        for (plan, expect_evict) in [(non_paged_restored, false), (non_paged_total, true)] {
            let mut model = ple_stream_model(&checkpoint, checkpoint.pin(), false);
            model.low_watermark_bytes = low_watermark;
            model.last_memory_probe_ns.store(u64::MAX, Ordering::Relaxed);
            model.last_kv_probe_bucket.store(u64::MAX, Ordering::Relaxed);
            model
                .probe_resident_tables(
                    false,
                    plan.projected_tokens,
                    plan.growth,
                    || Some((non_paged_host, 1)),
                    || None,
                )
                .unwrap();
            assert_eq!(
                model.resident_tables_evicted.load(Ordering::Acquire),
                expect_evict,
                "non-paged snapshot eviction mismatch for tokens={}",
                plan.projected_tokens,
            );
        }

        // Post-eviction finalization is monotonic: rising memory never expands above plan.demand_pages,
        // and falling memory caps to half of post-eviction available memory.
        let append_64k = vec![0_u32; restored + 65536];
        let plan_low = plan_snapshot_prefill_growth(
            ModelKind::Qwen4Moe35B, None, false, restored, &append_64k, Some(layers), None, Some(2 * gib),
        );
        let final_after_reclaim = plan_low.finalize_pages(layers, None, Some(16 * gib));
        assert_eq!(
            final_after_reclaim, plan_low.demand_pages,
            "reclaimed memory must not expand final slots above probed demand",
        );

        let plan_high = plan_snapshot_prefill_growth(
            ModelKind::Qwen4Moe35B, None, false, restored, &append_64k, Some(layers), None, Some(16 * gib),
        );
        let one_gib_cap = ((2 * gib / 2) / per_page) as i32;
        let final_after_pressure = plan_high.finalize_pages(layers, None, Some(2 * gib));
        assert_eq!(
            final_after_pressure, one_gib_cap,
            "tight post-eviction memory must cap final slots to half of available memory",
        );
        assert!(final_after_pressure <= plan_high.demand_pages);

        // Explicit small slot override keeps its FFI slot count while projecting full dirty-page bytes.
        let tokens_64k = vec![0_u32; 32768 + 32768];
        let small_pool = plan_snapshot_prefill_growth(
            ModelKind::Qwen4Moe35B,
            None,
            false,
            32768,
            &tokens_64k,
            Some(layers),
            Some(96),
            None,
        );
        assert_eq!(small_pool.demand_pages, 96);
        assert_eq!(small_pool.finalize_pages(layers, Some(96), Some(2 * gib)), 96);
        let expected_small_pool_bytes = layers * 1024 * CELL_BYTES as u64 + layers * 16384 * 256;
        assert_eq!(small_pool.growth, expected_small_pool_bytes);

        // Crossing 65536 -> 65537 must subtract rounded trunk capacity in both unbounded and bounded sessions.
        let tokens_65537 = vec![0_u32; 65537];
        let unbounded_65537 = plan_snapshot_prefill_growth(
            ModelKind::Qwen4Moe35B,
            None,
            false,
            32768,
            &tokens_65537,
            Some(layers),
            None,
            None,
        );
        let expected_unbounded_pages = (32768 / QSA_PAGE_ROWS + QSA_SNAPSHOT_RESERVE_PAGES)
            + (65537 - 32768_usize).div_ceil(QSA_PAGE_ROWS);
        assert_eq!(unbounded_65537.demand_pages, expected_unbounded_pages as i32);
        assert_eq!(
            unbounded_65537.growth,
            layers * expected_unbounded_pages as u64 * CELL_BYTES as u64 + layers * 16384 * 256,
        );

        let bounded_65537 = plan_snapshot_prefill_growth(
            ModelKind::Qwen4Moe35B,
            Some((100_000, 100_000)),
            true,
            32768,
            &tokens_65537,
            Some(layers),
            None,
            None,
        );
        let expected_bounded_index = (layers + 1) * 25_000 * 256;
        let expected_bounded_mtp_kv = 100_000 * (2 * 256 * 2 * 2);
        assert_eq!(
            bounded_65537.growth,
            layers * expected_unbounded_pages as u64 * CELL_BYTES as u64
                + expected_bounded_mtp_kv
                + expected_bounded_index,
        );
    }

    #[test]
    fn probe_resident_session_resets_prior_kv_limit() {
        let checkpoint = TableCheckpoint::new("lease-watermark");
        let model = ple_stream_model(&checkpoint, checkpoint.pin(), true);
        let mut session = model.session(100).unwrap();
        session.set_context_limit(300).unwrap();
        assert_eq!(session.prior_kv_limit, Some(300));

        session.consumed = 80;
        session.set_context_limit(400).unwrap();
        assert_eq!(session.prior_kv_limit, Some(300));
        session.reset_prefill().unwrap();
        assert_eq!(session.consumed, 0);
        assert_eq!(session.prior_kv_limit, Some(400));
    }

    #[test]
    fn table_residency_records_load_and_runtime_streaming_once() {
        use crate::text_engine::{Device, ModelDevice};
        let checkpoint = TableCheckpoint::new("evict");
        let expected_bytes = checkpoint.bytes;

        for (at_load, automatic) in [(true, false), (false, true), (false, false)] {
            let model = ple_stream_model(&checkpoint, checkpoint.pin(), at_load);
            let mut device = ModelDevice::new(&model);
            assert_eq!(device.streamed_table_bytes(), if at_load { expected_bytes } else { 0 });
            assert_eq!(model.resident_table_bytes(), if at_load { 0 } else { expected_bytes });
            assert_eq!(device.take_evicted_table_bytes(), 0);
            if automatic {
                model.probe_resident_tables(true, 1, 0, || Some((1, 2)), || None).unwrap();
                assert_eq!(model.resident_table_bytes(), 0);
            }
            assert_eq!(device.evict(), if at_load { 0 } else { expected_bytes });
            assert_eq!(model.resident_table_bytes(), 0);
            assert!(model.ple_tables.as_ref().unwrap().is_cache_allocated());
            assert_eq!(device.evict(), 0);
        }
    }

    #[test]
    fn table_eviction_ignores_foreign_thread_streams() {
        use std::sync::{Arc, Barrier};
        let checkpoint = TableCheckpoint::new("evict-foreign-stream");
        let model = ple_stream_model(&checkpoint, checkpoint.pin(), false);

        let foreign_ready = Arc::new(Barrier::new(2));
        let release_foreign = Arc::new(Barrier::new(2));
        let ready = Arc::clone(&foreign_ready);
        let release = Arc::clone(&release_foreign);
        let worker = std::thread::spawn(move || {
            let foreign_checkpoint = TableCheckpoint::new("evict-foreign-worker");
            let _foreign_model = ple_stream_model(&foreign_checkpoint, foreign_checkpoint.pin(), false);
            ready.wait();
            release.wait();
        });

        foreign_ready.wait();
        let evicted = model.evict_resident_tables_bytes().unwrap();
        release_foreign.wait();
        worker.join().unwrap();

        assert_eq!(evicted, checkpoint.bytes);
        assert_eq!(model.resident_table_bytes(), 0);

        let after_exit = ple_stream_model(&checkpoint, checkpoint.pin(), false);
        assert_eq!(after_exit.evict_resident_tables_bytes().unwrap(), checkpoint.bytes);
        assert_eq!(after_exit.resident_table_bytes(), 0);
    }

    #[test]
    fn runtime_deepseek_engram_eviction_requires_host_pressure() {
        engram_stream::EMBEDDING_TEST_POLICY.set(Some((StreamMode::Never, 1 << 20)));
        let (fixture, _) = deepseek41_fixture::Fixture::new();
        let gib = 1_u64 << 30;
        for (host, warm, evict) in [
            ((16 * gib, 1), true, false),
            ((16 * gib, 2), true, true),
            ((4 * gib, 1), false, true),
        ] {
            let mut model = TextModel::load_deepseek41_for_test(&fixture.0, 1, None, Some(false)).unwrap();
            model.low_watermark_bytes = 8 * gib;
            let rows = &model.deepseek_engram.as_ref().unwrap().rows;
            if warm {
                rows.fetch_rows_ordered(0, 1, &[0]).unwrap();
            }
            let cache_before = rows.cache_memory();
            assert!(cache_before.0 > 0);
            assert_eq!(cache_before.1 > 0, warm);
            let mut reclaim_calls = 0;
            let mut metal_samples = 0;
            model.probe_resident_tables_with_reclaim(
                true,
                1,
                0,
                || Some(host),
                || {
                    metal_samples += 1;
                    Some((60 * gib, 64 * gib))
                },
                || reclaim_calls += 1,
            ).unwrap();
            assert_eq!(metal_samples, 0);
            assert_eq!(reclaim_calls, usize::from(evict));
            assert_eq!(rows.cache_memory(), if evict { (0, 0) } else { cache_before });
            if evict {
                model.probe_resident_tables_with_reclaim(
                    true,
                    2,
                    gib,
                    || panic!("the empty cache must skip the host sample"),
                    || panic!("the empty cache must skip the Metal sample"),
                    || panic!("the empty cache must skip reclaim"),
                ).unwrap();
            }
        }
        engram_stream::EMBEDDING_TEST_POLICY.set(None);
    }

    #[test]
    fn deepseek41_loader_rejects_elevated_host_pressure_and_loads_normal_pressure() {
        let (fixture, _) = deepseek41_fixture::Fixture::new();
        let gib = 1_u64 << 30;
        let err = TextModel::load_deepseek41_with_limits(
            &fixture.0,
            1,
            None,
            Some(false),
            Some([16 * gib, 16 * gib, 2, 0]),
        )
        .err()
        .expect("elevated host memory pressure must reject DeepSeek load");
        assert_eq!(err.to_string(), "DeepSeek checkpoint exceeds available unified memory");

        let model = TextModel::load_deepseek41_with_limits(
            &fixture.0,
            1,
            None,
            Some(false),
            Some([16 * gib, 16 * gib, 1, 0]),
        )
        .unwrap();
        assert!(model.deepseek_engram.is_some());
    }

    #[test]
    fn runtime_ple_eviction_reclaims_mlx_cache_before_resampling() {
        let checkpoint = TableCheckpoint::new("reclaim-guard");
        let gib = 1_u64 << 30;
        let model_relaxed = ple_stream_model(&checkpoint, checkpoint.pin(), false);
        let mut calls = 0usize;
        model_relaxed
            .probe_resident_tables_with_reclaim(
                true,
                1,
                0,
                || None,
                || Some((10 * gib, 64 * gib)),
                || calls += 1,
            )
            .unwrap();
        assert_eq!(calls, 0);
        assert!(!model_relaxed.resident_tables_evicted.load(Ordering::Acquire));

        let model_recovered = ple_stream_model(&checkpoint, checkpoint.pin(), false);
        let reclaimed = std::cell::Cell::new(false);
        let calls = std::cell::Cell::new(0usize);
        model_recovered
            .probe_resident_tables_with_reclaim(
                true,
                1,
                0,
                || None,
                || {
                    if reclaimed.get() {
                        Some((20 * gib, 64 * gib))
                    } else {
                        Some((60 * gib, 64 * gib))
                    }
                },
                || {
                    calls.set(calls.get() + 1);
                    reclaimed.set(true);
                },
            )
            .unwrap();
        assert_eq!(calls.get(), 1);
        assert!(!model_recovered.resident_tables_evicted.load(Ordering::Acquire));
        assert_eq!(model_recovered.resident_table_bytes(), checkpoint.bytes);

        let model_tight = ple_stream_model(&checkpoint, checkpoint.pin(), false);
        let mut calls = 0usize;
        model_tight
            .probe_resident_tables_with_reclaim(
                true,
                1,
                0,
                || None,
                || Some((60 * gib, 64 * gib)),
                || calls += 1,
            )
            .unwrap();
        assert_eq!(calls, 1);
        assert!(model_tight.resident_tables_evicted.load(Ordering::Acquire));
        assert_eq!(model_tight.resident_table_bytes(), 0);
    }

    #[test]
    fn decode_batch_plan_keeps_uniform_plans_and_rejects_incompatible_bits() {
        assert_eq!(
            resolve_decode_batch_plan(&[Plan::C_VERIFY_NAX_QMV; 4], |_| false).unwrap(),
            Plan::C_VERIFY_NAX_QMV
        );
        assert_eq!(
            resolve_decode_batch_plan(&[Plan::C_VERIFY_NAX_QMV, Plan::EXACT], |_| true).unwrap(),
            Plan::EXACT
        );
        assert!(
            resolve_decode_batch_plan(&[Plan::C_VERIFY_NAX_QMV | Plan::C_QWEN_DFLASH_QMM, Plan::EXACT], |_| false)
                .is_err()
        );
        assert!(resolve_decode_batch_plan(&[Plan::C_QWEN_DFLASH_QMM, Plan::EXACT], |_| false).is_err());
    }

    #[test]
    fn sampled_decode_batch_plan_strips_nax_qmv_for_sampling_and_masks() {
        let nax = Plan::C_VERIFY_NAX_QMV;
        let greedy = SamplingSpec { temperature: 0.0, ..SamplingSpec::default() };
        let sampled = SamplingSpec { temperature: 0.7, ..SamplingSpec::default() };
        let mask = [1];
        for special in [(&sampled, None), (&greedy, Some(mask.as_slice()))] {
            let sampling = [(&greedy, None), (&greedy, None), (&greedy, None), special];
            assert!(
                resolve_sampled_decode_batch_plan(&mut [nax; 4], &sampling, |_| false).is_err()
            );
            assert_eq!(
                resolve_sampled_decode_batch_plan(&mut [nax; 4], &[special; 4], |_| false).unwrap(),
                Plan::EXACT,
            );
        }
        assert_eq!(
            resolve_sampled_decode_batch_plan(&mut [nax; 4], &[(&greedy, None); 4], |_| false).unwrap(),
            nax,
        );
    }

    #[test]
    fn cohort_ple_lookahead_assigns_next_chunk_only_to_last_segment_of_each_lane() {
        let make = |len: usize, base: u32| TextPrefill {
            tokens: (0..len).map(|i| base + i as u32).collect(),
            positions: Vec::new(),
            next_position: len as i32,
            schedule: PrefillChunks::Full(1024),
            cursor: 0,
            stop: None, vision_spans: Vec::new(), multimodal: false };
        let lanes = [make(3000, 10_000), make(2500, 20_000), make(1024, 30_000), make(2048, 40_000)];
        let pending = [&lanes[0], &lanes[1], &lanes[2], &lanes[3]];

        // Single-round W=4: lanes with remaining tokens get their next <= 1024 slice, and finished lane gets None.
        let single_round = vec![(0, 0..1024), (1, 0..1024), (2, 0..1024), (3, 0..1024)];
        let lookahead = cohort_ple_lookahead(&single_round, &pending, 1024);
        assert_eq!(lookahead.len(), 4);
        assert_eq!(lookahead[0], Some(&lanes[0].tokens[1024..2048]));
        assert_eq!(lookahead[1], Some(&lanes[1].tokens[1024..2048]));
        assert_eq!(lookahead[2], None);
        assert_eq!(lookahead[3], Some(&lanes[3].tokens[1024..2048]));

        // Multi-round cohort: earlier segment of lane 0/1 gets None, only final segment gets next chunk.
        let multi_round = vec![
            (0, 0..1024),
            (1, 0..1024),
            (0, 1024..2048),
            (1, 1024..2048),
        ];
        let lookahead = cohort_ple_lookahead(&multi_round, &pending, 1024);
        assert_eq!(lookahead.len(), 4);
        assert_eq!(lookahead[0], None);
        assert_eq!(lookahead[1], None);
        assert_eq!(lookahead[2], Some(&lanes[0].tokens[2048..3000]));
        assert_eq!(lookahead[3], Some(&lanes[1].tokens[2048..2500]));
    }

    fn overwrite_last_byte(path: &Path) {
        use std::os::unix::fs::FileExt;
        let file = fs::File::options().write(true).open(path).unwrap();
        let mut last = [0];
        let at = file.metadata().unwrap().len() - 1;
        fs::File::open(path).unwrap().read_exact_at(&mut last, at).unwrap();
        file.write_all_at(&[last[0] ^ 0x40], at).unwrap();
    }

    #[test]
    fn changed_table_files_stop_streaming_and_keep_resident_tables() {
        let checkpoint = TableCheckpoint::new("change");
        let (path, bytes) = (&checkpoint.table, checkpoint.bytes);
        let hashed = checkpoint.fingerprint();

        let streamed = ple_stream_model(&checkpoint, checkpoint.pin(), true);
        let resident = ple_stream_model(&checkpoint, checkpoint.pin(), false);
        for model in [&streamed, &resident] {
            assert_eq!(model.fingerprint_source_weights(Some(&checkpoint.digests())).unwrap(), hashed);
            assert_eq!(model.layout().source_weight_fingerprint(), Some(hashed));
            model.verify_streaming_weights().unwrap();
        }
        overwrite_last_byte(path);
        assert!(streamed.verify_streaming_weights().is_err());
        assert!(streamed.streaming_weights().verify().is_err());
        // The resident table still holds the loaded weights, so only the switch to the file fails.
        resident.verify_streaming_weights().unwrap();
        assert!(resident.evict_resident_tables().is_err());
        assert!(resident.probe_resident_tables(true, 1, 0, || Some((1, 2)), || None).is_err());
        assert_eq!(resident.resident_table_bytes(), bytes);
        resident.verify_streaming_weights().unwrap();

        // A model loaded after the edit names the edited bytes. A model whose pinned file
        // changes before its first fingerprint gets none.
        let reloaded = ple_stream_model(&checkpoint, checkpoint.pin(), true);
        let edited = reloaded.fingerprint_source_weights(Some(&checkpoint.digests())).unwrap();
        assert_ne!(edited, hashed);
        assert_eq!(edited, checkpoint.fingerprint());
        let unhashed = ple_stream_model(&checkpoint, checkpoint.pin(), true);
        overwrite_last_byte(path);
        assert!(unhashed.fingerprint_source_weights(Some(&checkpoint.digests())).is_err());
        assert_eq!(unhashed.source_weight_fingerprint(), None);
    }

    #[test]
    fn the_fingerprint_names_the_pinned_backbone_when_only_the_backbone_is_replaced() {
        // The table shard stays untouched and only the backbone shard is replaced, either
        // while the model loads or after its fingerprint.
        for (tag, after_fingerprint) in [("backbone-load", false), ("backbone-later", true)] {
            let checkpoint = TableCheckpoint::new(tag);
            let digests = checkpoint.digests();
            let original = checkpoint.fingerprint();
            let replace = || {
                fs::remove_file(&checkpoint.backbone).unwrap();
                write_backbone(&checkpoint.backbone, 0x40);
            };
            let source = checkpoint.pin();
            if !after_fingerprint {
                replace();
            }
            let model = ple_stream_model(&checkpoint, source, true);
            if after_fingerprint {
                model.source.as_ref().unwrap().verify().unwrap();
                assert_eq!(model.fingerprint_source_weights(Some(&digests)).unwrap(), original);
                replace();
                assert_eq!(model.fingerprint_source_weights(Some(&digests)).unwrap(), original);
                assert_eq!(model.layout().source_weight_fingerprint(), Some(original));
                model.verify_streaming_weights().unwrap();
            } else {
                // The load check fails, and the model never names either version.
                assert!(model.source.as_ref().unwrap().verify().is_err());
                assert!(model.fingerprint_source_weights(Some(&digests)).is_err());
                assert_eq!(model.layout().source_weight_fingerprint(), None);
            }
            assert_ne!(checkpoint.fingerprint(), original);
        }

        // An equal-length write to the pinned backbone fails the load check and the
        // fingerprint, whatever mtime it leaves.
        let checkpoint = TableCheckpoint::new("backbone-edit");
        let source = checkpoint.pin();
        let modified = fs::metadata(&checkpoint.backbone).unwrap().modified().unwrap();
        overwrite_last_byte(&checkpoint.backbone);
        fs::File::options()
            .write(true)
            .open(&checkpoint.backbone)
            .unwrap()
            .set_times(fs::FileTimes::new().set_modified(modified))
            .unwrap();
        let model = ple_stream_model(&checkpoint, source, true);
        assert!(model.source.as_ref().unwrap().verify().is_err());
        assert!(model.fingerprint_source_weights(Some(&checkpoint.digests())).is_err());
    }

    #[test]
    fn an_unlinked_table_streams_only_while_its_bytes_match_the_fingerprint() {
        // Between two checks the old table file gets an equal-length write that restores its
        // mtime and is then replaced, so its metadata matches a plain atomic replacement.
        for edit in [false, true] {
            let checkpoint = TableCheckpoint::new(if edit { "unlink-edit" } else { "unlink" });
            let model = ple_stream_model(&checkpoint, checkpoint.pin(), true);
            let hashed = model.fingerprint_source_weights(Some(&checkpoint.digests())).unwrap();
            let streaming = model.streaming_weights();
            streaming.verify().unwrap();
            if edit {
                let old = fs::File::options().write(true).open(&checkpoint.table).unwrap();
                let modified = old.metadata().unwrap().modified().unwrap();
                overwrite_last_byte(&checkpoint.table);
                old.set_times(fs::FileTimes::new().set_modified(modified)).unwrap();
            }
            checkpoint.replace(&checkpoint.table, true);
            if edit {
                // Snapshot probe, read, export and publish all check these first.
                assert!(streaming.verify().is_err());
                assert!(model.verify_streaming_weights().is_err());
                assert!(model.streaming_weights().verify().is_err());
            } else {
                streaming.verify().unwrap();
                model.verify_streaming_weights().unwrap();
                assert_eq!(model.source_weight_fingerprint(), Some(hashed));
            }
        }
    }

    #[test]
    fn text_model_session_cache_domain_distinguishes_effective_weights() {
        use crate::quant_config::{QuantSpec, Source};
        use crate::session_cache::{CacheScope, SessionCache, effective_weights_fingerprint};

        let make_model = |target: &str, layouts: &BTreeMap<String, QuantSpec>| {
            let plan = [1u8, 3u8];
            let mut native = std::ptr::null_mut();
            native_call(|err, cap| unsafe {
                vf_text_model_new(
                    plan.as_ptr(),
                    plan.len(),
                    248_044,
                    8,
                    true,
                    64,
                    4,
                    0,
                    false,
                    false,
                    &mut native,
                    err,
                    cap,
                )
            })
            .unwrap();
            TextModel {
                native: NonNull::new(native).unwrap(),
                routing: KernelRouting::from_env(),
                vocab_size: 248_320,
                max_context: 4096,
                spatial_merge_size: 2,
                kind: ModelKind::Qwen4Moe35B,
                ple_tables: None,
                ple_table_meta: None,
                glm_embedding: None,
            text_embedding: None,
                deepseek_engram: None,
                stream_mode: StreamMode::Auto,
                low_watermark_bytes: engram_stream::DEFAULT_LOW_WATERMARK_MIB << 20,
                ignore_live_host_pressure: false,
                has_standby_tables: false,
                resident_tables_evicted: Arc::new(AtomicBool::new(true)),
                loaded_weight_bytes: 0,
                streamed_table_bytes: 0,
                evicted_table_bytes: AtomicU64::new(0),
                last_memory_probe_ns: AtomicU64::new(0),
                last_kv_probe_bucket: AtomicU64::new(0),
                glm_prefill_width: None,
                streams: 1,
                mtp: false,
                policy_cap_bytes: None,
                source_weight_fingerprint: None,
                _allocator_lease: None,
                source: None,
                effective_weight_fingerprint: effective_weights_fingerprint(
                    Some(target),
                    QuantSpec::affine(64, 4),
                    &Source::Fp8 { block: Some([128, 128]) },
                    layouts,
                ),
                has_bos_sink_guard: false,
                defers_prefill: false,
            }
        };

        let bf16_model = make_model("bf16", &BTreeMap::new());
        let mut q8_layouts = BTreeMap::new();
        q8_layouts.insert("language_model.model.layers.0.self_attn.q_proj".into(), QuantSpec::affine(64, 8));
        let q8_model = make_model("q8", &q8_layouts);
        assert_ne!(bf16_model.effective_weight_fingerprint(), q8_model.effective_weight_fingerprint());

        let dir = std::env::temp_dir().join(format!("vf-text-domain-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let cache = std::sync::Arc::new(SessionCache::open(&dir).unwrap());
        let scope = CacheScope::durable(cache.clone());
        let source_weights = [42u8; 32];
        let prompt: Vec<u32> = (0..512).collect();

        let bf16_session = bf16_model.session(1024).unwrap();
        let q8_session = q8_model.session(1024).unwrap();
        let bf16_domain = bf16_model.session_cache_domain(source_weights, &bf16_session);
        let q8_domain = q8_model.session_cache_domain(source_weights, &q8_session);
        assert_ne!(bf16_session.snapshot_identity(), q8_session.snapshot_identity());
        assert_eq!(bf16_session.snapshot_identity().len(), q8_session.snapshot_identity().len());

        let block = vec![1u8; 4096];
        let anchor = vec![2u8; 4096];
        assert!(scope.store(&bf16_domain, &prompt, 256, |ends, sink| {
            ends.iter().all(|&end| sink(SnapshotRecord::Block { end: end as usize, bytes: &block, cells: 0 }))
                && sink(SnapshotRecord::Anchor { end: 256, bytes: &anchor })
        }).is_some());
        drop(scope);
        std::sync::Arc::into_inner(cache).unwrap().finish().unwrap();

        let reopened = std::sync::Arc::new(SessionCache::open(&dir).unwrap());
        let scope = CacheScope::durable(reopened.clone());
        assert!(scope.find(&bf16_domain, &prompt, &[256]).is_some());
        assert!(scope.find(&q8_domain, &prompt, &[256]).is_none());
        drop(scope);
        std::sync::Arc::into_inner(reopened).unwrap().finish().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn resident_preflight_uses_the_smaller_allocator_cap() {
        let gib = 1u64 << 30;
        let host = 128 * gib;
        let limits = Some([120 * gib, 98 * gib, 1, 120 * gib]);
        assert!(check_resident_fits_host(98 * gib, host, limits).is_ok());
        assert!(check_resident_fits_host(109 * gib, host, limits).is_ok());
        let err = check_resident_fits_host(165 * gib, host, limits).unwrap_err();
        assert!(err.to_string().contains("121.60 GiB allocation limit"));
        let limits = Some([64 * gib, 50 * gib, 1, 0]);
        assert!(check_resident_fits_host(96 * gib, host, limits).is_ok());
        assert!(check_resident_fits_host(96 * gib + 1, host, limits).is_err());
        assert!(check_resident_fits_host(122 * gib, host, None).is_err());
    }

    #[test]
    fn startup_preflight_checks_stream_cache_against_host_memory() {
        let gib = 1u64 << 30;
        let host = 128 * gib;
        let trunk = 82 * gib + 7 * gib / 100;
        let limits = Some([120 * gib, 110 * gib, 1, 0]);
        let err = check_startup_weights(trunk, 48 * gib, host, limits, None).unwrap_err().to_string();
        assert!(err.contains("130.07 GiB host peak"), "{err}");
        assert!(check_startup_weights(trunk, 48 * gib, host, None, None).is_err());
        assert!(check_startup_weights(trunk, 30 * gib, host, limits, None).is_err());
        assert!(check_startup_weights(trunk, gib, host, limits, None).is_ok());
        let wired_err = check_startup_weights(trunk, gib, host, limits, Some(trunk - 1)).unwrap_err();
        assert!(wired_err.is_wired_admission(), "{wired_err}");
        assert!(wired_err.to_string().contains("exceeding the"), "{wired_err}");

        let limits = Some([64 * gib, host, 1, 0]);
        assert!(check_startup_weights(trunk, 30 * gib, host, limits, None).is_ok());
    }

    #[test]
    fn glm_load_enforces_wired_model_limit_option() {
        let dir = std::env::temp_dir().join(format!("vf-glm-wired-limit-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let layer_types: Vec<&str> = (0..45)
            .map(|i| if i % 4 == 3 { "deepseek_sparse_attention" } else { "linear_attention" })
            .collect();
        let mlp_layer_types: Vec<&str> = (0..45)
            .map(|i| if i < 3 { "dense" } else { "sparse" })
            .collect();
        let indexer_types = vec!["full"; 45];
        let mut config: serde_json::Value = serde_json::from_str(r#"{
            "model_type": "glm5_next",
            "text_config": {
                "model_type": "glm5_next_text",
                "vocab_size": 154880,
                "max_position_embeddings": 131072,
                "hidden_size": 4096,
                "num_hidden_layers": 45,
                "num_attention_heads": 64,
                "n_routed_experts": 288,
                "n_shared_experts": 1,
                "num_experts_per_tok": 8,
                "hc_mult": 4,
                "hc_sinkhorn_iters": 20,
                "first_k_dense_replace": 3,
                "q_lora_rank": 1536,
                "kv_lora_rank": 512,
                "qk_nope_head_dim": 256,
                "qk_rope_head_dim": 0,
                "v_head_dim": 256,
                "index_n_heads": 32,
                "index_head_dim": 128,
                "index_topk": 2048,
                "index_kpool": 4,
                "index_kpool_always_select_tail": true,
                "index_kpool_compress": true,
                "n_group": 1,
                "norm_topk_prob": true,
                "mla_use_nope": true,
                "mhc": true,
                "tie_word_embeddings": false,
                "routed_scaling_factor": 2.5,
                "rms_norm_eps": 1e-5,
                "hc_eps": 1e-6,
                "swiglu_limit": 10.0,
                "linear_attn_config": {
                    "num_heads": 64,
                    "head_dim": 128,
                    "short_conv_kernel_size": 4,
                    "gate_lower_bound": -5.0
                }
            }
        }"#).unwrap();
        let text_cfg = config["text_config"].as_object_mut().unwrap();
        text_cfg.insert("layer_types".into(), serde_json::json!(layer_types));
        text_cfg.insert("mlp_layer_types".into(), serde_json::json!(mlp_layer_types));
        text_cfg.insert("indexer_types".into(), serde_json::json!(indexer_types));
        fs::write(dir.join("config.json"), serde_json::to_vec(&config).unwrap()).unwrap();
        let header = serde_json::json!({
            "model.language_model.embed_tokens.weight": {
                "dtype": "BF16",
                "shape": [16, 32],
                "data_offsets": [0, 1024]
            }
        });
        let header_bytes = serde_json::to_vec(&header).unwrap();
        let mut shard = Vec::with_capacity(8 + header_bytes.len() + 1024);
        shard.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        shard.extend_from_slice(&header_bytes);
        shard.resize(8 + header_bytes.len() + 1024, 0);
        fs::write(dir.join("model.safetensors"), shard).unwrap();
        let index = serde_json::json!({
            "weight_map": {
                "model.language_model.embed_tokens.weight": "model.safetensors"
            }
        });
        fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_vec(&index).unwrap(),
        )
        .unwrap();

        let result = TextModel::load_served_steps(
            &dir,
            1,
            crate::load_policy::ModelLoad::Plain,
            &quant_convert::Options::default(),
            TextLoadOptions { policy_cap_bytes: Some(512), wired_model_limit_bytes: Some(512), ..Default::default() },
        )
        .finish();
        let _ = fs::remove_dir_all(&dir);
        let err = result.err().expect("GLM load over wired_model_limit_bytes must reject");
        assert!(err.is_wired_admission(), "{err}");
    }

    #[test]
    fn standby_stream_cache_accounts_for_memory_freed_by_eviction() {
        let gib = 1u64 << 30;
        let resident = 110 * gib;
        let evictable = 28 * gib;
        let host = 128 * gib;
        let available = Some(600 << 20);
        for cache in [gib, 16 * gib] {
            assert!(check_standby_stream_cache_fits_host(resident, evictable, cache, host, available).is_ok());
        }
        let err = check_standby_stream_cache_fits_host(resident, evictable, 48 * gib, host, None)
            .unwrap_err().to_string();
        assert!(err.contains("130.00 GiB host peak"), "{err}");
        assert!(check_standby_stream_cache_fits_host(resident, evictable, 48 * gib, host, available).is_err());
    }

    #[test]
    fn streamable_table_bytes_matches_loaders_across_families_modes_and_failures() {
        use std::io::{Seek, Write};
        use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

        struct TempDir(PathBuf);
        impl TempDir {
            fn new(tag: &str) -> Self {
                static NEXT: AtomicUsize = AtomicUsize::new(0);
                let path = std::env::temp_dir().join(format!(
                    "vf-stream-table-{tag}-{}-{}",
                    std::process::id(),
                    NEXT.fetch_add(1, AtomicOrdering::Relaxed),
                ));
                let _ = fs::remove_dir_all(&path);
                fs::create_dir_all(&path).unwrap();
                Self(path)
            }
        }
        impl Drop for TempDir {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }

        fn write_safetensors_sparse(path: &Path, entries: &[(&str, &str, &[usize], usize)]) -> u64 {
            let mut header = serde_json::Map::new();
            let mut cursor = 0usize;
            for &(name, dtype, shape, row_bytes) in entries {
                let bytes = shape[0] * row_bytes;
                header.insert(
                    name.to_owned(),
                    serde_json::json!({
                        "dtype": dtype,
                        "shape": shape,
                        "data_offsets": [cursor, cursor + bytes],
                    }),
                );
                cursor += bytes;
            }
            let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
            let mut f = fs::File::create(path).unwrap();
            f.write_all(&(header_bytes.len() as u64).to_le_bytes()).unwrap();
            f.write_all(&header_bytes).unwrap();
            let start = f.stream_position().unwrap();
            f.set_len(start + cursor as u64).unwrap();
            cursor as u64
        }

        fn write_gguf_ple(path: &Path, arch: &str, width: u32, embed: u32, encoding: u32, rows: u32) -> u64 {
            let mut body = Vec::new();
            let push_str = |buf: &mut Vec<u8>, s: &str| {
                buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
                buf.extend_from_slice(s.as_bytes());
            };
            body.extend_from_slice(b"GGUF");
            body.extend_from_slice(&3u32.to_le_bytes());
            body.extend_from_slice(&1u64.to_le_bytes()); // tensor_count
            body.extend_from_slice(&4u64.to_le_bytes()); // metadata_kv_count
            // 1. general.architecture
            push_str(&mut body, "general.architecture");
            body.extend_from_slice(&8u32.to_le_bytes());
            push_str(&mut body, arch);
            // 2. <arch>.block_count
            push_str(&mut body, &format!("{arch}.block_count"));
            body.extend_from_slice(&4u32.to_le_bytes());
            body.extend_from_slice(&2u32.to_le_bytes());
            // 3. <arch>.embedding_length
            push_str(&mut body, &format!("{arch}.embedding_length"));
            body.extend_from_slice(&4u32.to_le_bytes());
            body.extend_from_slice(&embed.to_le_bytes());
            // 4. <arch>.ple.layers
            push_str(&mut body, &format!("{arch}.ple.layers"));
            body.extend_from_slice(&9u32.to_le_bytes());
            body.extend_from_slice(&4u32.to_le_bytes());
            body.extend_from_slice(&1u64.to_le_bytes());
            body.extend_from_slice(&1u32.to_le_bytes());
            // tensor info: per_layer_token_embd.weight
            push_str(&mut body, "per_layer_token_embd.weight");
            body.extend_from_slice(&2u32.to_le_bytes());
            body.extend_from_slice(&(width as u64).to_le_bytes());
            body.extend_from_slice(&(rows as u64).to_le_bytes());
            body.extend_from_slice(&encoding.to_le_bytes());
            body.extend_from_slice(&0u64.to_le_bytes());
            let pad = (32 - (body.len() % 32)) % 32;
            body.resize(body.len() + pad, 0);
            let row_bytes = match encoding {
                0 => width as usize * 4,
                1 | 30 => width as usize * 2,
                20 => (width as usize / 32) * 18,  // IQ4_NL
                _ => unreachable!(),
            };
            let tensor_bytes = rows as u64 * row_bytes as u64;
            let mut f = fs::File::create(path).unwrap();
            f.write_all(&body).unwrap();
            f.set_len(body.len() as u64 + tensor_bytes).unwrap();
            tensor_bytes
        }

        let ple_entries = |prefix: &str, layout: ple::Layout, rows: usize| -> Vec<(String, &'static str, Vec<usize>, usize)> {
            let cols = layout.columns();
            let row_b = layout.row_bytes();
            let mut out = Vec::with_capacity(ple::SHARDS * 3);
            for shard in 0..ple::SHARDS {
                for (c, (suffix, dtype)) in [("weight", "U32"), ("scales", "BF16"), ("biases", "BF16")].into_iter().enumerate() {
                    out.push((format!("{prefix}{shard}.{suffix}"), dtype, vec![rows, cols[c]], row_b[c]));
                }
            }
            out
        };

        // 1. Qwen4-35B-A3B indexed + single SafeTensors + conversion source + Dense27B.
        let q4_raw: serde_json::Value = serde_json::from_str(QWEN4_CONFIG).unwrap();
        let mut q4_uniform = q4_raw.clone();
        q4_uniform["quantization"] = serde_json::json!({"group_size": 32, "bits": 4, "mode": "affine"});
        let q4_cfg: Config = serde_json::from_value(q4_uniform.clone()).unwrap();
        let q4_quant = Quantization::from_config(&q4_uniform).unwrap();
        let q4_plan = q4_cfg.layer_plan(q4_cfg.family().unwrap()).unwrap();
        let q4_ple = ple::eligible_layers(&q4_plan, q4_cfg.text_config.flash.ple_head_width(), &q4_quant);
        let q4_entries = ple_entries(&ple::prefix(1), ple::Layout::for_geometry(128, 32, 4).unwrap(), 11);
        let q4_refs: Vec<(&str, &str, &[usize], usize)> = q4_entries
            .iter()
            .map(|(n, d, s, rb)| (n.as_str(), *d, s.as_slice(), *rb))
            .collect();

        // 1a. Indexed Qwen4
        let q4_idx_dir = TempDir::new("q4-idx");
        fs::write(q4_idx_dir.0.join("config.json"), serde_json::to_vec(&q4_uniform).unwrap()).unwrap();
        let q4_data_bytes = write_safetensors_sparse(&q4_idx_dir.0.join("part.safetensors"), &q4_refs);
        let q4_wmap: BTreeMap<String, String> = q4_entries
            .iter()
            .map(|(n, _, _, _)| (n.clone(), "part.safetensors".to_owned()))
            .collect();
        fs::write(
            q4_idx_dir.0.join("model.safetensors.index.json"),
            serde_json::to_vec(&serde_json::json!({"weight_map": q4_wmap})).unwrap(),
        )
        .unwrap();
        let (_, q4_shards) = read_index_file(&q4_idx_dir.0, is_text_tensor).unwrap();
        let (_, _, q4_loader_bytes) = ple::load_indexed(&q4_ple, &q4_shards, 0, PinnedShard::open).unwrap().unwrap();
        assert_eq!(q4_loader_bytes.resident, q4_data_bytes);
        assert_eq!(streamable_table_bytes_with_mode(&q4_idx_dir.0, StreamMode::Auto), q4_data_bytes);
        assert_eq!(streamable_table_bytes_with_mode(&q4_idx_dir.0, StreamMode::Always), q4_data_bytes);
        assert_eq!(streamable_table_bytes_with_mode(&q4_idx_dir.0, StreamMode::Never), 0);
        // vf-serve native.rs:363,399,466 reconciliation
        let q4_file_bytes = fs::metadata(q4_idx_dir.0.join("part.safetensors")).unwrap().len();
        assert_eq!(
            q4_file_bytes.saturating_sub(streamable_table_bytes_with_mode(&q4_idx_dir.0, StreamMode::Always)),
            q4_file_bytes.saturating_sub(q4_loader_bytes.resident),
        );

        // 1b. Single-file Qwen4 + corrupt offset check
        let q4_single_dir = TempDir::new("q4-single");
        fs::write(q4_single_dir.0.join("config.json"), serde_json::to_vec(&q4_uniform).unwrap()).unwrap();
        let single_shard = q4_single_dir.0.join("model.safetensors");
        write_safetensors_sparse(&single_shard, &q4_refs);
        let (_, _, _, single_bytes) = ple::load_single(&q4_ple, &PinnedShard::open(&single_shard).unwrap(), 0).unwrap().unwrap();
        assert_eq!(single_bytes.resident, q4_data_bytes);
        assert_eq!(streamable_table_bytes_with_mode(&q4_single_dir.0, StreamMode::Auto), q4_data_bytes);
        assert_eq!(streamable_table_bytes_with_mode(&q4_single_dir.0, StreamMode::Never), 0);
        // Truncated shard: loader errors while estimator returns 0.
        let shard_len = fs::metadata(&single_shard).unwrap().len();
        fs::OpenOptions::new().write(true).open(&single_shard).unwrap().set_len(shard_len - 1).unwrap();
        assert!(ple::load_single(&q4_ple, &PinnedShard::open(&single_shard).unwrap(), 0).is_err());
        assert_eq!(streamable_table_bytes_with_mode(&q4_single_dir.0, StreamMode::Auto), 0);

        // 1c. Conversion source (fp8) -> 0.
        let fp8_dir = TempDir::new("fp8");
        let mut fp8_raw = q4_uniform.clone();
        fp8_raw["quantization_config"] = serde_json::json!({"quant_method": "fp8"});
        fs::write(fp8_dir.0.join("config.json"), serde_json::to_vec(&fp8_raw).unwrap()).unwrap();
        assert_eq!(streamable_table_bytes_with_mode(&fp8_dir.0, StreamMode::Always), 0);

        // 1d. Dense27B -> 0.
        let dense_dir = TempDir::new("dense27");
        let mut dense_raw = q4_uniform.clone();
        dense_raw["model_type"] = "qwen3_5".into();
        dense_raw["text_config"]["model_type"] = "qwen3_5_text".into();
        dense_raw["text_config"]["hidden_size"] = 5120.into();
        dense_raw["text_config"]["num_hidden_layers"] = 64.into();
        dense_raw["text_config"]["num_attention_heads"] = 24.into();
        dense_raw["text_config"]["num_key_value_heads"] = 4.into();
        dense_raw["text_config"]["linear_num_value_heads"] = 48.into();
        dense_raw["text_config"]["intermediate_size"] = 17408.into();
        dense_raw["text_config"]["full_attention_interval"] = 4.into();
        dense_raw["text_config"]["attn_output_gate"] = true.into();
        dense_raw["text_config"]["output_gate_type"] = "swish".into();
        dense_raw["text_config"]["max_position_embeddings"] = 262144.into();
        dense_raw["text_config"]["layer_types"] = (0..64)
            .map(|i| if (i + 1) % 4 == 0 { "full_attention" } else { "linear_attention" })
            .collect::<Vec<_>>()
            .into();
        fs::write(dense_dir.0.join("config.json"), serde_json::to_vec(&dense_raw).unwrap()).unwrap();
        assert_eq!(streamable_table_bytes_with_mode(&dense_dir.0, StreamMode::Always), 0);

        // 2. Flash-Next indexed SafeTensors (width 160).
        let fn_dir = TempDir::new("flash-next");
        let mut fn_raw = q4_uniform.clone();
        fn_raw["model_type"] = "qwen4_exp".into();
        let ft = fn_raw["text_config"].as_object_mut().unwrap();
        ft.insert("model_type".into(), "qwen4_exp_text".into());
        ft.insert("hidden_size".into(), 2560.into());
        ft.insert("num_hidden_layers".into(), 48.into());
        ft.insert("num_attention_heads".into(), 24.into());
        ft.insert("linear_num_value_heads".into(), 48.into());
        ft.insert("hc_lowrank".into(), 320.into());
        ft.insert("num_experts".into(), 512.into());
        ft.insert("num_experts_per_tok".into(), 10.into());
        ft.insert("moe_intermediate_size".into(), 640.into());
        ft.insert("shared_expert_intermediate_size".into(), 640.into());
        ft.insert("ngram_vocab_size_base".into(), 20_000_000.into());
        ft.insert("ple_embed_dim".into(), 2560.into());
        ft.insert("make_ngram_vocab_size_divisible_by".into(), 128.into());
        ft.insert("max_position_embeddings".into(), 262_144.into());
        ft.insert(
            "layer_types".into(),
            (0..48)
                .map(|i| if (i + 1) % 4 == 0 { "full_attention" } else { "linear_attention" })
                .collect::<Vec<_>>()
                .into(),
        );
        fs::write(fn_dir.0.join("config.json"), serde_json::to_vec(&fn_raw).unwrap()).unwrap();
        let fn_entries = ple_entries(&ple::prefix(1), ple::Layout::for_geometry(160, 32, 4).unwrap(), 7);
        let fn_refs: Vec<(&str, &str, &[usize], usize)> = fn_entries
            .iter()
            .map(|(n, d, s, rb)| (n.as_str(), *d, s.as_slice(), *rb))
            .collect();
        let fn_data_bytes = write_safetensors_sparse(&fn_dir.0.join("fn.safetensors"), &fn_refs);
        let fn_wmap: BTreeMap<String, String> = fn_entries
            .iter()
            .map(|(n, _, _, _)| (n.clone(), "fn.safetensors".to_owned()))
            .collect();
        fs::write(
            fn_dir.0.join("model.safetensors.index.json"),
            serde_json::to_vec(&serde_json::json!({"weight_map": fn_wmap})).unwrap(),
        )
        .unwrap();
        assert_eq!(streamable_table_bytes_with_mode(&fn_dir.0, StreamMode::Auto), fn_data_bytes);

        // 3. GLM-5.3 3-component affine64 Q8 + missing component + wrong quant + bad offset.
        let glm_dir = TempDir::new("glm53");
        let glm_cfg = serde_json::json!({
            "model_type": "glm5_next",
            "quantization": {"group_size": 64, "bits": 8, "mode": "affine"}
        });
        fs::write(glm_dir.0.join("config.json"), serde_json::to_vec(&glm_cfg).unwrap()).unwrap();
        let glm_bytes = write_safetensors_sparse(
            &glm_dir.0.join("glm.safetensors"),
            &[
                (glm_embed::NAMES[0], "U32", &[154_880, 1024], 4096),
                (glm_embed::NAMES[1], "BF16", &[154_880, 64], 128),
                (glm_embed::NAMES[2], "BF16", &[154_880, 64], 128),
            ],
        );
        let glm_wmap = serde_json::json!({
            "weight_map": {
                (glm_embed::NAMES[0]): "glm.safetensors",
                (glm_embed::NAMES[1]): "glm.safetensors",
                (glm_embed::NAMES[2]): "glm.safetensors",
            }
        });
        fs::write(glm_dir.0.join("model.safetensors.index.json"), serde_json::to_vec(&glm_wmap).unwrap()).unwrap();
        let glm_quant = Quantization::from_config(&glm_cfg).unwrap();
        let (_, glm_shards) = read_index_file(&glm_dir.0, glm_embed::is_tensor).unwrap();
        let (glm_table, glm_loader_bytes) = glm_embed::load_indexed(&glm_quant, &glm_shards, PinnedShard::open).unwrap().unwrap();
        assert_eq!(glm_loader_bytes.resident, glm_bytes);
        {
            use std::mem::ManuallyDrop;
            let evicted = Arc::new(AtomicBool::new(false));
            let expected_limit = glm_table.cache_limit() as u64;
            assert_eq!(expected_limit, load_policy::glm_cache_limit_bytes() as u64);
            let glm_model = ManuallyDrop::new(TextModel {
                native: NonNull::dangling(),
                routing: KernelRouting::from_env(),
                vocab_size: 154_880,
                max_context: 1_048_576,
                spatial_merge_size: 2,
                kind: ModelKind::Glm53,
                ple_tables: None,
                ple_table_meta: None,
                glm_embedding: Some(glm_table),
                text_embedding: None,
                deepseek_engram: None,
                stream_mode: StreamMode::Auto,
                low_watermark_bytes: engram_stream::DEFAULT_LOW_WATERMARK_MIB << 20,
                ignore_live_host_pressure: false,
                has_standby_tables: true,
                resident_tables_evicted: Arc::clone(&evicted),
                loaded_weight_bytes: glm_bytes,
                streamed_table_bytes: 0,
                evicted_table_bytes: AtomicU64::new(0),
                last_memory_probe_ns: AtomicU64::new(0),
                last_kv_probe_bucket: AtomicU64::new(0),
                glm_prefill_width: None,
                streams: 1,
                mtp: false,
                policy_cap_bytes: None,
                source_weight_fingerprint: None,
                _allocator_lease: None,
                source: None,
                effective_weight_fingerprint: [0; 32],
                has_bos_sink_guard: false,
                defers_prefill: false,
            });
            assert_eq!(glm_model.host_cache_memory(), Some((0, 0)));
            evicted.store(true, Ordering::Release);
            assert_eq!(glm_model.host_cache_memory(), Some((expected_limit, 0)));
        }
        assert_eq!(streamable_table_bytes_with_mode(&glm_dir.0, StreamMode::Auto), glm_bytes);
        assert_eq!(streamable_table_bytes_with_mode(&glm_dir.0, StreamMode::Never), 0);
        assert_eq!(streamable_table_bytes_with_mode(&glm_dir.0, StreamMode::Always), glm_bytes);
        // Wrong quant (Q4 instead of Q8) -> 0.
        fs::write(
            glm_dir.0.join("config.json"),
            serde_json::to_vec(&serde_json::json!({
                "model_type": "glm5_next",
                "quantization": {"group_size": 64, "bits": 4, "mode": "affine"}
            })).unwrap(),
        ).unwrap();
        assert_eq!(streamable_table_bytes_with_mode(&glm_dir.0, StreamMode::Always), 0);
        // Missing 1 of 3 components -> 0.
        fs::write(glm_dir.0.join("config.json"), serde_json::to_vec(&glm_cfg).unwrap()).unwrap();
        fs::write(
            glm_dir.0.join("model.safetensors.index.json"),
            serde_json::to_vec(&serde_json::json!({
                "weight_map": {
                    (glm_embed::NAMES[0]): "glm.safetensors",
                    (glm_embed::NAMES[1]): "glm.safetensors",
                }
            })).unwrap(),
        ).unwrap();
        assert_eq!(streamable_table_bytes_with_mode(&glm_dir.0, StreamMode::Always), 0);
        // Restored index + truncated shard -> estimator 0, loader Err.
        fs::write(glm_dir.0.join("model.safetensors.index.json"), serde_json::to_vec(&glm_wmap).unwrap()).unwrap();
        let glm_len = fs::metadata(glm_dir.0.join("glm.safetensors")).unwrap().len();
        fs::OpenOptions::new().write(true).open(glm_dir.0.join("glm.safetensors")).unwrap().set_len(glm_len - 1).unwrap();
        assert!(glm_embed::load_indexed(&glm_quant, &glm_shards, PinnedShard::open).is_err());
        assert_eq!(streamable_table_bytes_with_mode(&glm_dir.0, StreamMode::Always), 0);

        // 4. GGUF: supported encodings, unsupported encoding and invalid geometry.
        let gguf_dir = TempDir::new("gguf");
        let iq4_path = gguf_dir.0.join("iq4.gguf");
        let iq4_bytes = write_gguf_ple(&iq4_path, "qwen4exp", 128, 2048, 20, 256);
        let iq4_cp = gguf::Checkpoint::open(&iq4_path).unwrap();
        let (_, iq4_desc) = iq4_cp.prepare_ple_stream().unwrap().unwrap();
        assert_eq!(iq4_desc.resident, iq4_bytes);
        assert_eq!(streamable_table_bytes_with_mode(&iq4_path, StreamMode::Auto), iq4_bytes);
        assert_eq!(streamable_table_bytes_with_mode(&iq4_path, StreamMode::Never), 0);
        assert_eq!(
            iq4_cp.resident_bytes().saturating_sub(streamable_table_bytes_with_mode(&iq4_path, StreamMode::Always)),
            iq4_cp.resident_bytes().saturating_sub(iq4_desc.resident),
        );

        for (name, encoding) in [("f16.gguf", 1), ("bf16.gguf", 30)] {
            let path = gguf_dir.0.join(name);
            let bytes = write_gguf_ple(&path, "qwen4exp", 128, 2048, encoding, 256);
            let cp = gguf::Checkpoint::open(&path).unwrap();
            let (_, desc) = cp.prepare_ple_stream().unwrap().unwrap();
            assert_eq!(desc.disk, 256 * 128 * 2);
            assert_eq!(desc.resident, bytes);
            assert_eq!(streamable_table_bytes_with_mode(&path, StreamMode::Auto), bytes);
            assert_eq!(streamable_table_bytes_with_mode(&path, StreamMode::Never), 0);
        }
        let unsupported = gguf_dir.0.join("f32.gguf");
        write_gguf_ple(&unsupported, "qwen4exp", 128, 2048, 0, 256);
        assert!(gguf::Checkpoint::open(&unsupported).unwrap().prepare_ple_stream().unwrap().is_none());
        assert_eq!(streamable_table_bytes_with_mode(&unsupported, StreamMode::Always), 0);

        let bad_gguf = gguf_dir.0.join("bad.gguf");
        write_gguf_ple(&bad_gguf, "qwen4exp", 128, 2048, 20, 255);
        assert!(gguf::Checkpoint::open(&bad_gguf).unwrap().prepare_ple_stream().is_err());
        assert_eq!(streamable_table_bytes_with_mode(&bad_gguf, StreamMode::Auto), 0);
    }

    #[test]
    fn mtp_verify_rejects_max_rows_below_two_without_mutating_session() {
        use std::mem::ManuallyDrop;
        let model = ManuallyDrop::new(TextModel {
            native: NonNull::dangling(),
            routing: KernelRouting::from_env(),
            vocab_size: 128,
            max_context: 64,
            spatial_merge_size: 2,
            kind: ModelKind::Qwen4Moe35B,
            ple_tables: None,
            ple_table_meta: None,
            glm_embedding: None,
            text_embedding: None,
            deepseek_engram: None,
            stream_mode: StreamMode::Auto,
            low_watermark_bytes: engram_stream::DEFAULT_LOW_WATERMARK_MIB << 20,
            ignore_live_host_pressure: false,
            has_standby_tables: false,
            resident_tables_evicted: Arc::new(AtomicBool::new(true)),
            loaded_weight_bytes: 0,
            streamed_table_bytes: 0,
            evicted_table_bytes: AtomicU64::new(0),
            last_memory_probe_ns: AtomicU64::new(0),
            last_kv_probe_bucket: AtomicU64::new(0),
            glm_prefill_width: None,
            streams: 1,
            mtp: true,
            policy_cap_bytes: None,
            source_weight_fingerprint: None,
            _allocator_lease: None,
            source: None,
            effective_weight_fingerprint: [0; 32],
            has_bos_sink_guard: false,
            defers_prefill: false,
        });
        let make_session = |consumed: usize, next_position: i32| {
            ManuallyDrop::new(TextSession {
                prior_kv_limit: Some(64),
                model: &model,
                native: NonNull::dangling(),
                context_len: 64,
                consumed,
                next_position,
                ready: true,
                pending_prefill: None,
                device_argmax: false,
                glm_decode_schedule: None,
                plan: Plan::EXACT,
                guard_nax_width: false,
                precision_mode: PrecisionMode::Exact,
                savepoints: Vec::new(),
                seen_output_words: Vec::new(),
                mtp: true,
                qsa_paging: None,
            })
        };

        let candidate = Plan::C_VERIFY_NAX_QMV;
        let mut guarded = make_session(10, 10);
        guarded.plan = candidate;
        guarded.guard_nax_width = true;
        assert_eq!(guarded.decode_plan_for_width(1), Plan::EXACT);
        assert_eq!(guarded.decode_plan_for_width(2), candidate);
        guarded.set_plan(candidate).unwrap();
        assert_eq!(guarded.decode_plan_for_width(1), candidate);

        let mut single = make_session(10, 10);
        for cap in [0usize, 1] {
            let err = single.mtp_verify(1, 2, cap).unwrap_err();
            assert!(
                err.to_string().contains("max_rows >= 2"),
                "unexpected error for cap={cap}: {err}"
            );
            assert!(single.ready);
            assert_eq!(single.consumed, 10);
            assert_eq!(single.next_position, 10);
        }

        let mut lane_a = make_session(8, 8);
        let mut lane_b = make_session(12, 12);
        for cap in [0usize, 1] {
            let mut lanes = [(&mut *lane_a, 1, 2, 4), (&mut *lane_b, 3, 4, cap)];
            let err = model.mtp_verify_batch(&mut lanes).unwrap_err();
            assert!(
                err.to_string().contains("max_rows >= 2"),
                "unexpected batch error for cap={cap}: {err}"
            );
            assert!(lane_a.ready);
            assert_eq!(lane_a.consumed, 8);
            assert_eq!(lane_a.next_position, 8);
            assert!(lane_b.ready);
            assert_eq!(lane_b.consumed, 12);
            assert_eq!(lane_b.next_position, 12);
        }
    }

    #[test]
    fn deepseek41_step_savepoint_replays_from_the_same_frontier() {
        let (fixture, _) = super::deepseek41_fixture::Fixture::new();
        let model = TextModel::load_deepseek41(&fixture.0, 1, None).unwrap();
        let prompt: Vec<u32> = (0..145).map(|i| 3 + (i * 7) % 200).collect();
        let mut exact = model.session(256).unwrap();
        exact.set_plan(Plan::EXACT).unwrap();
        let input = exact.prefill(&prompt).unwrap().token_id;
        let expected = exact.decode(input).unwrap();

        for nested in [false, true] {
            let mut session = model.session(256).unwrap();
            session.set_plan(Plan::EXACT).unwrap();
            session.prefill(&prompt).unwrap();
            let turn = nested.then(|| session.savepoint().unwrap());
            let step = session.step_savepoint().unwrap();
            assert_eq!(session.savepoint_depth(), if nested { 2 } else { 1 });
            if !nested {
                assert!(session.step_savepoint().is_err());
                assert!(session.savepoint().is_err());
            }
            session.decode((input + 1) % model.vocab_size() as u32).unwrap();
            session.rollback(step).unwrap();
            assert_eq!(session.consumed(), prompt.len());
            assert_eq!(session.next_position, prompt.len() as i32);
            session.commit(step).unwrap();
            assert_eq!(session.savepoint_depth(), usize::from(nested));

            let replayed = session.decode(input).unwrap();
            assert_eq!(replayed.token_id, expected.token_id);
            assert_eq!(
                replayed.logits.iter().map(|logit| logit.to_bits()).collect::<Vec<_>>(),
                expected.logits.iter().map(|logit| logit.to_bits()).collect::<Vec<_>>(),
            );
            if let Some(turn) = turn {
                session.rollback(turn).unwrap();
                assert_eq!(session.consumed(), prompt.len());
                session.commit(turn).unwrap();
            }
        }
    }

    #[test]
    fn deepseek41_admitted_load_yields_before_materializing_a_shard() {
        let (fixture, _) = super::deepseek41_fixture::Fixture::new();
        let path = &fixture.0;
        let pinned = DeepSeek41Manifest::inspect_pinned(path, false).unwrap();
        let budget = pinned.manifest.device_projection_bytes(false, false, 0);
        let mut loader = TextModelLoader::new(TextModel::deepseek41_steps_with_hooks(
            path,
            1,
            None,
            Some(false),
            Some((budget, 0, false)),
            TextModel::TEST_DEEPSEEK41_WIRED_LIMITS,
            false,
            || Ok(()),
            || Ok(()),
        ));
        let (first, bytes) = loader.step_with_progress();
        assert!(first.is_pending());
        assert_eq!(bytes, 0);
        let mut loaded_bytes = 0;
        let loaded = loop {
            let (step, bytes) = loader.step_with_progress();
            match step {
                std::task::Poll::Ready(model) => break model.unwrap(),
                std::task::Poll::Pending => loaded_bytes += bytes,
            }
            std::thread::yield_now();
        };
        assert!(loaded_bytes > 0);
        assert_eq!(
            loaded.source_weight_fingerprint(),
            Some(crate::session_cache::weights_fingerprint(path).unwrap()),
        );
    }

    #[test]
    fn deepseek41_atomic_shard_replacement_during_load_does_not_cross_bind_snapshot() {
        use crate::session_cache::{CacheScope, SessionCache};

        let (fixture, _) = super::deepseek41_fixture::Fixture::new();
        let root = &fixture.0;
        let cache_dir = root.join("kv-cache");
        let digest_cache = root.join("digest-cache");
        let tokens: Vec<u32> = (0..257).map(|i| 9 + i % 101).collect();

        // Prepare a same-layout replacement shard with modified head.weight payload.
        let shard_path = root.join("model.safetensors");
        let staged_v2 = root.join("model.safetensors.v2");
        let mut shard_v2 = fs::read(&shard_path).unwrap();
        let header_len = u64::from_le_bytes(shard_v2[..8].try_into().unwrap()) as usize;
        let header: serde_json::Value =
            serde_json::from_slice(&shard_v2[8..8 + header_len]).unwrap();
        let head_start = header["language_model.head.weight"]["data_offsets"][0]
            .as_u64()
            .unwrap() as usize;
        let data_start = 8 + header_len;
        for byte in &mut shard_v2[data_start + head_start..data_start + head_start + 64] {
            *byte ^= 0x10;
        }
        fs::write(&staged_v2, &shard_v2).unwrap();

        let run_eval = |model: &TextModel| -> (u32, Vec<u32>) {
            let mut session = model.session(1024).unwrap();
            session.set_precision_mode(PrecisionMode::Exact);
            session.start_text_prefill(tokens.clone()).unwrap();
            assert_eq!(session.prefill_step_greedy().unwrap(), None);
            let seed = session.prefill_step_greedy().unwrap().unwrap();
            let logits = session
                .decode(seed)
                .unwrap()
                .logits
                .into_iter()
                .map(f32::to_bits)
                .collect();
            (seed, logits)
        };

        // 1. Baseline load of weights A: export and store a 256-token KV snapshot.
        let model_a = TextModel::load_deepseek41(root, 1, Some(&digest_cache)).unwrap();
        let fp_a = model_a.source_weight_fingerprint().unwrap();
        let (seed_a, logits_a) = run_eval(&model_a);

        let cache = Arc::new(SessionCache::open(&cache_dir).unwrap());
        let scope = CacheScope::durable(cache.clone());
        let mut export_session = model_a.session(1024).unwrap();
        export_session.set_precision_mode(PrecisionMode::Exact);
        export_session.start_text_prefill(tokens.clone()).unwrap();
        assert_eq!(export_session.prefill_step_greedy().unwrap(), None);
        let domain_a = model_a.session_cache_domain(fp_a, &export_session);
        let mut raw_blocks = Vec::new();
        let mut raw_anchor = Vec::new();
        export_session
            .export_snapshot(256, &[256], true, |record| {
                match record {
                    SnapshotRecord::Block { bytes, .. } => raw_blocks.push(bytes.to_vec()),
                    SnapshotRecord::Anchor { bytes, .. } => raw_anchor.extend_from_slice(bytes),
                }
                true
            })
            .unwrap();
        scope
            .store(&domain_a, &tokens, 256, |missing, sink| {
                export_session
                    .export_snapshot(256, missing, true, sink)
                    .is_ok()
            })
            .unwrap();
        drop(export_session);
        drop(scope);
        Arc::into_inner(cache).unwrap().finish().unwrap();
        let cache = Arc::new(SessionCache::open(&cache_dir).unwrap());
        let scope = CacheScope::durable(cache.clone());

        // 2. Unmodified reload still hits and restores the snapshot cleanly.
        let model_a_reloaded = TextModel::load_deepseek41(root, 1, Some(&digest_cache)).unwrap();
        assert_eq!(model_a_reloaded.source_weight_fingerprint(), Some(fp_a));
        let mut hit_session = model_a_reloaded.session(1024).unwrap();
        hit_session.set_precision_mode(PrecisionMode::Exact);
        let hit_domain = model_a_reloaded.session_cache_domain(fp_a, &hit_session);
        let plan = scope.probe(&hit_domain, &tokens, &[256]).unwrap();
        let restored = scope.load(&plan).unwrap();
        restored.start(&mut hit_session, tokens.clone()).unwrap();
        drop(restored);
        assert_eq!(hit_session.prefill_step_greedy().unwrap(), Some(seed_a));
        let restored_logits: Vec<u32> = hit_session
            .decode(seed_a)
            .unwrap()
            .logits
            .into_iter()
            .map(f32::to_bits)
            .collect();
        assert_eq!(restored_logits, logits_a);
        drop(hit_session);

        // 3. Atomically replace model.safetensors between fingerprinting and MLX shard load.
        // Pinned descriptors must keep both fingerprint and loaded tensors on weights A.
        let raced_model = TextModel::load_deepseek41_with_hook(root, 1, Some(&digest_cache), || {
            fs::rename(&staged_v2, &shard_path)
        })
        .unwrap();
        assert_eq!(raced_model.source_weight_fingerprint(), Some(fp_a));
        let (raced_seed, raced_logits) = run_eval(&raced_model);
        assert_eq!(raced_seed, seed_a);
        assert_eq!(raced_logits, logits_a);

        // 4. Subsequent load picks up weights B, never reuses weights A's snapshot,
        // and native snapshot import rejects A's anchor against B's bound identity.
        let model_b = TextModel::load_deepseek41(root, 1, Some(&digest_cache)).unwrap();
        let fp_b = model_b.source_weight_fingerprint().unwrap();
        assert_ne!(fp_b, fp_a);
        let (_seed_b, logits_b) = run_eval(&model_b);
        assert_ne!(logits_b, logits_a);

        let mut session_b = model_b.session(1024).unwrap();
        session_b.set_precision_mode(PrecisionMode::Exact);
        // Even if a caller passes stale fp_a, the loaded model binds its domain to fp_b.
        let domain_b = model_b.session_cache_domain(fp_a, &session_b);
        assert_ne!(domain_b, domain_a);
        assert!(scope.probe(&domain_b, &tokens, &[256]).is_none());

        let block_refs: Vec<&[u8]> = raw_blocks.iter().map(Vec::as_slice).collect();
        let err = session_b
            .start_text_prefill_restored(tokens.clone(), 256, &block_refs, &raw_anchor)
            .unwrap_err();
        assert!(
            err.to_string().contains("anchor identity mismatch"),
            "expected anchor identity mismatch, got: {err}"
        );

        drop(session_b);
        drop(scope);
        Arc::into_inner(cache).unwrap().finish().unwrap();
    }

    #[test]
    fn deepseek41_changed_engram_fails_every_snapshot_path() {
        use crate::session_cache::{CacheScope, SessionCache};
        use crate::text_engine::{Device, ModelDevice, SessionOpen, Snapshots};

        let (fixture, _) = super::deepseek41_fixture::Fixture::new();
        let root = &fixture.0;
        let model = TextModel::load_deepseek41(root, 1, Some(&root.join("digests"))).unwrap();
        let weights = model.source_weight_fingerprint().unwrap();
        let tokens: Vec<u32> = (0..257).map(|i| 9 + i % 101).collect();
        let cache = Arc::new(SessionCache::open(&root.join("kv")).unwrap());
        let scope = CacheScope::durable(cache.clone());

        let at_boundary = || {
            let mut session = model.session(1024).unwrap();
            session.set_precision_mode(PrecisionMode::Exact);
            session.start_text_prefill(tokens.clone()).unwrap();
            assert_eq!(session.prefill_step_greedy().unwrap(), None);
            session
        };
        let mut session = at_boundary();
        let domain = model.session_cache_domain(weights, &session);
        assert!(scope.capture(&domain, &mut session, &tokens).unwrap().is_some());
        drop(scope);
        Arc::into_inner(cache).unwrap().finish().unwrap();
        let scope = CacheScope::durable(Arc::new(SessionCache::open(&root.join("kv")).unwrap()));
        let plan = scope.probe(&domain, &tokens, &[256]).unwrap();
        let snapshots = || Snapshots {
            scope: scope.clone(),
            canonical: domain.clone(),
            ragged: model.layout().session_cache_domain(weights, Plan::EXACT, false, true),
            plan: Some((plan.clone(), false)),
            restored: None,
            weights: model.streaming_weights(),
        };
        let open = |snapshots| SessionOpen {
            prompt: tokens.clone(),
            context: Some(1024),
            stop_ids: Vec::new(),
            mode: PrecisionMode::Exact,
            plan: Plan::EXACT,
            mtp: false, dflash2: false,
            qsa_paging: Default::default(),
            snapshots: Some(snapshots), media: Vec::new() };
        let mut loaded = snapshots();
        loaded.load_restored().unwrap();
        let mut device = ModelDevice::new(&model);
        assert_eq!(device.open(0, open(loaded)).unwrap().cached_tokens, 256);
        let mut loaded = snapshots();
        loaded.load_restored().unwrap();
        let restored = scope.load(&plan).unwrap();
        let mut importing = model.session(1024).unwrap();
        importing.set_precision_mode(PrecisionMode::Exact);

        // The stored snapshot stays on disk and the caches are warm, so only the file check
        // separates a stale hit from an error.
        overwrite_last_byte(&root.join("engram/1.safetensors"));
        let changed = |result: Result<(), TextError>, path: &str| {
            let err = result.expect_err(path).to_string();
            assert!(err.contains("streamed weight file changed"), "{path}: {err}");
        };
        changed(model.streaming_weights().verify(), "probe");
        changed(snapshots().load_restored(), "payload read");
        changed(device.open(1, open(loaded)).map(|_| ()), "open");
        changed(restored.start(&mut importing, tokens.clone()), "import");
        let mut exported = 0;
        changed(session.export_snapshot(256, &[256], true, |_| {
            exported += 1;
            true
        }), "export");
        assert_eq!(exported, 0);
        changed(scope.capture(&domain, &mut session, &tokens).map(|_| ()), "publish");
        changed(session.prefill_step_greedy().map(|_| ()), "prefill");
    }

    #[test]
    fn collection_skips_a_snapshot_boundary_without_stalling_prefill() {
        use crate::protocol::SamplingSpec;
        use crate::session_cache::{CacheScope, SessionCache};
        use crate::text_engine::{Device, ModelDevice, Readout, SessionOpen, Snapshots};

        let (fixture, _) = super::deepseek41_fixture::Fixture::new();
        let root = &fixture.0;
        let model = TextModel::load_deepseek41(root, 1, Some(&root.join("digests"))).unwrap();
        let weights = model.source_weight_fingerprint().unwrap();
        let tokens: Vec<u32> = (0..257).map(|i| 9 + i % 101).collect();
        let cache = Arc::new(SessionCache::open(&root.join("kv")).unwrap());
        let domain = model.layout().session_cache_domain(weights, Plan::EXACT, false, false);
        let open = || SessionOpen {
            prompt: tokens.clone(),
            context: Some(1024),
            stop_ids: Vec::new(),
            mode: PrecisionMode::Exact,
            plan: Plan::EXACT,
            mtp: false, dflash2: false,
            snapshots: Some(Snapshots {
                scope: CacheScope::durable(cache.clone()),
                canonical: domain.clone(),
                ragged: model.layout().session_cache_domain(weights, Plan::EXACT, false, true),
                plan: None,
                restored: None,
                weights: model.streaming_weights(),
            }), media: Vec::new(), qsa_paging: Default::default() };
        let readout = Readout { spec: SamplingSpec { temperature: 0.0, ..SamplingSpec::default() }, mask: None };
        let mut device = ModelDevice::new(&model);

        // While collection runs, the boundary capture skips and the lane finishes its prefill.
        let collection = cache.store().hold_maintenance();
        device.open(0, open()).unwrap();
        assert_eq!(device.prefill(0, &readout).unwrap(), None);
        assert!(device.facts(0).capture_due);
        assert_eq!(device.capture(0, false).unwrap(), None);
        assert!(!device.facts(0).capture_due);
        assert!(device.prefill(0, &readout).unwrap().is_some());
        drop(collection);

        // After collection, the same boundary of a new lane is stored.
        device.open(1, open()).unwrap();
        assert_eq!(device.prefill(1, &readout).unwrap(), None);
        let tip = device.capture(1, false).unwrap().expect("anchor key");
        drop(device);
        Arc::into_inner(cache).unwrap().finish().unwrap();

        let scope = CacheScope::durable(Arc::new(SessionCache::open(&root.join("kv")).unwrap()));
        let plan = scope.probe(&domain, &tokens, &[256]).expect("durable snapshot");
        assert_eq!(plan.tip.0, tip);
        assert!(scope.load(&plan).is_some());
    }

    #[test]
    fn ernie55_disk_snapshot_restores_and_resumes_a_prefill() {
        use crate::session_cache::{CacheScope, SessionCache};
        use crate::text_engine::{Device, ModelDevice, Readout, SessionOpen, Snapshots};

        let (fixture, _) = super::deepseek41_fixture::Fixture::new();
        let root = &fixture.0;
        let weights_path = root.join("ernie-identity");
        fs::create_dir(&weights_path).unwrap();
        fs::write(weights_path.join("config.json"), b"{}").unwrap();
        let header = br#"{"fixture":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
        let mut shard = (header.len() as u64).to_le_bytes().to_vec();
        shard.extend(header);
        shard.push(31);
        fs::write(weights_path.join("model.safetensors"), shard).unwrap();
        let mut model = TextModel::synthetic_ernie55_for_test(true);
        model.source = Some(Arc::new(PinnedSource::open(&weights_path).unwrap()));
        let weights = model.fingerprint_source_weights(None).unwrap();
        assert_ne!(weights, [0; 32]);
        assert_eq!(model.source_weight_fingerprint(), Some(weights));

        let layout = model.layout();
        let domain = layout.session_cache_domain(weights, Plan::EXACT, true, false);
        let ragged = layout.session_cache_domain(weights, Plan::EXACT, true, true);
        let plain = layout.session_cache_domain(weights, Plan::EXACT, false, false);
        let prompt: Vec<u32> = (0..1031).map(|i| 7 + i * 13 % 80).collect();
        let scope = CacheScope::durable(Arc::new(SessionCache::open(&root.join("ernie-kv")).unwrap()));
        let open = |context, snapshots| SessionOpen {
            prompt: prompt.clone(),
            context,
            stop_ids: Vec::new(),
            mode: PrecisionMode::Exact,
            plan: Plan::EXACT,
            mtp: true,
            dflash2: false,
            snapshots,
            media: Vec::new(),
            qsa_paging: Default::default(),
        };
        let snapshots = |plan| Snapshots {
            scope: scope.clone(),
            canonical: domain.clone(),
            ragged: ragged.clone(),
            plan,
            restored: None,
            weights: model.streaming_weights(),
        };
        let readout = Readout {
            spec: SamplingSpec { temperature: 0.0, ..SamplingSpec::default() },
            mask: None,
        };
        let mut device = ModelDevice::new(&model);
        device.open(0, open(Some(2048), Some(snapshots(None)))).unwrap();
        assert_eq!(device.prefill(0, &readout).unwrap(), None);
        assert!(device.can_suspend_slot(0));
        let deadline = std::time::Instant::now() + crate::text_engine::SUSPEND_DURABLE_TIMEOUT;
        let suspended = device.suspend_slot(0, false, deadline).unwrap().expect("disk spill");
        assert!(!device.can_suspend_slot(0));
        assert_eq!(device.resume_slot(0, suspended, None).unwrap().cached_tokens, 1024);
        let seed = device.prefill(0, &readout).unwrap().unwrap();

        let plan = scope.probe(&domain, &prompt, &[1024]).unwrap();
        assert!(scope.verify_durable_plan(&plan));
        assert!(scope.probe(&plain, &prompt, &[1024]).is_none());
        let mut from_disk = snapshots(Some((plan, false)));
        from_disk.load_restored().unwrap();
        assert_eq!(device.open(1, open(None, Some(from_disk))).unwrap().cached_tokens, 1024);
        assert_eq!(device.prefill(1, &readout).unwrap(), Some(seed));

        let mut reference = model.session(2048).unwrap();
        reference.set_precision_mode(PrecisionMode::Exact);
        reference.enable_mtp().unwrap();
        let expected = reference.prefill(&prompt).unwrap();
        assert_eq!(seed, expected.token_id);
        let expected = reference.decode(seed).unwrap();
        let snapshot = scope.probe(&domain, &prompt, &[1024]).unwrap();
        let snapshot = scope.load(&snapshot).unwrap();
        let bounded = model.session(1023).unwrap();
        let mut importer = std::ptr::null_mut();
        let anchor = snapshot.anchor();
        // Exercise the native context check directly. Rust rejects the oversized prompt first.
        let error = native_call(|err, cap| unsafe {
            vf_text_session_snapshot_begin(
                bounded.native.as_ptr(), 1024, anchor.as_ptr(), anchor.len(), 0, None,
                std::ptr::null_mut(), None, &mut importer, err, cap,
            )
        }).unwrap_err();
        assert!(error.to_string().contains("ERNIE 5.5 snapshot does not fit this session"));
        assert!(importer.is_null());

        let mut restored = model.session_unbounded().unwrap();
        restored.set_precision_mode(PrecisionMode::Exact);
        restored.enable_mtp().unwrap();
        let first = snapshot.read_block(0).unwrap();
        let bad_blocks: &[&[u8]] = &[(*first).as_ref(), &[]];
        assert!(restored.start_text_prefill_restored(prompt.clone(), 1024, bad_blocks, snapshot.anchor()).is_err());
        assert_eq!(restored.consumed(), 0);
        snapshot.start(&mut restored, prompt).unwrap();
        assert!(unsafe { ernie55_runtime::vf_ernie55_dspark_ready(restored.native.as_ptr()) });
        assert_eq!(restored.prefill_step_greedy().unwrap(), Some(seed));
        assert!(restored.decode(seed).unwrap().logits.into_iter().map(f32::to_bits)
            .eq(expected.logits.into_iter().map(f32::to_bits)));
    }

    #[test]
    fn deepseek41_snapshot_export_withholds_the_anchor_when_weights_change_midway() {
        let (fixture, _) = super::deepseek41_fixture::Fixture::new();
        let root = &fixture.0;
        let model = TextModel::load_deepseek41(root, 1, Some(&root.join("digests"))).unwrap();
        let tokens: Vec<u32> = (0..257).map(|i| 9 + i % 101).collect();
        let mut session = model.session(1024).unwrap();
        session.start_text_prefill(tokens).unwrap();
        assert_eq!(session.prefill_step_greedy().unwrap(), None);
        let (mut blocks, mut anchors) = (0, 0);
        let result = session.export_snapshot(256, &[256], true, |record| {
            match record {
                SnapshotRecord::Block { .. } => {
                    blocks += 1;
                    overwrite_last_byte(&root.join("engram/1.safetensors"));
                }
                SnapshotRecord::Anchor { .. } => anchors += 1,
            }
            true
        });
        assert!(result.unwrap_err().to_string().contains("streamed weight file changed"));
        assert_eq!((blocks, anchors), (1, 0));
    }

    #[test]
    fn deepseek41_reordered_shard_replacement_after_inspect_fails_the_load() {
        let (fixture, _) = super::deepseek41_fixture::Fixture::new();
        let root = &fixture.0;
        let digest_cache = root.join("digest-cache");
        let tokens: Vec<u32> = (0..257).map(|i| 9 + i % 101).collect();

        // Build valid replacement shards whose tensors are laid out in reverse order with
        // shifted data_offsets and distinct payload bytes.
        let rewrite_reordered = |src: &Path, dst: &Path, mutate: &dyn Fn(&str, &mut [u8])| {
            let raw = fs::read(src).unwrap();
            let header_len = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
            let data_start = 8 + header_len;
            let parsed: serde_json::Map<String, serde_json::Value> =
                serde_json::from_slice(&raw[8..data_start]).unwrap();
            let mut tensors: Vec<(String, String, serde_json::Value, Vec<u8>)> = parsed
                .iter()
                .filter(|(k, _)| k.as_str() != "__metadata__")
                .map(|(name, entry)| {
                    let dtype = entry["dtype"].as_str().unwrap().to_owned();
                    let shape = entry["shape"].clone();
                    let start = entry["data_offsets"][0].as_u64().unwrap() as usize;
                    let end = entry["data_offsets"][1].as_u64().unwrap() as usize;
                    let mut payload = raw[data_start + start..data_start + end].to_vec();
                    mutate(name, &mut payload);
                    (name.clone(), dtype, shape, payload)
                })
                .collect();
            tensors.reverse();

            let mut new_header = serde_json::Map::new();
            let mut body = Vec::new();
            for (name, dtype, shape, payload) in tensors {
                let start = body.len();
                body.extend_from_slice(&payload);
                let end = body.len();
                new_header.insert(
                    name,
                    serde_json::json!({
                        "dtype": dtype,
                        "shape": shape,
                        "data_offsets": [start, end],
                    }),
                );
            }
            let header_bytes = serde_json::to_vec(&new_header).unwrap();
            let mut out = Vec::with_capacity(8 + header_bytes.len() + body.len());
            out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
            out.extend_from_slice(&header_bytes);
            out.extend_from_slice(&body);
            fs::write(dst, out).unwrap();
        };

        let main_path = root.join("model.safetensors");
        let staged_main_b = root.join("model.safetensors.reordered");
        rewrite_reordered(&main_path, &staged_main_b, &|name, payload| {
            if name.ends_with(".head.weight") || name.ends_with(".attn.wo_a.weight") {
                for byte in payload.iter_mut().take(64) {
                    *byte ^= 0x10;
                }
            }
        });

        let engram_path = root.join("engram").join("1.safetensors");
        let staged_engram_b = root.join("engram_1.safetensors.reordered");
        rewrite_reordered(&engram_path, &staged_engram_b, &|name, payload| {
            if name.contains(".engram.embed.") {
                for byte in payload.iter_mut() {
                    *byte ^= 0x05;
                }
            }
        });

        let run_eval = |model: &TextModel| -> (u32, Vec<u32>) {
            let mut session = model.session(1024).unwrap();
            session.set_precision_mode(PrecisionMode::Exact);
            session.start_text_prefill(tokens.clone()).unwrap();
            assert_eq!(session.prefill_step_greedy().unwrap(), None);
            let seed = session.prefill_step_greedy().unwrap().unwrap();
            let logits = session
                .decode(seed)
                .unwrap()
                .logits
                .into_iter()
                .map(f32::to_bits)
                .collect();
            (seed, logits)
        };

        let sample_rows = [0u64, 1, 2, 3];
        let model_a = TextModel::load_deepseek41(root, 1, Some(&digest_cache)).unwrap();
        let fp_a = model_a.source_weight_fingerprint().unwrap();
        let engram_a_t0 = model_a
            .deepseek_engram
            .as_ref()
            .unwrap()
            .rows
            .fetch_rows_ordered(0, 1, &sample_rows)
            .unwrap();
        let engram_a_t1 = model_a
            .deepseek_engram
            .as_ref()
            .unwrap()
            .rows
            .fetch_rows_ordered(1, 1, &sample_rows)
            .unwrap();
        let (_, logits_a) = run_eval(&model_a);

        // Replace both main and engram shards with offset-reordered versions right after
        // header inspection, before Engram binding, fingerprinting, MLX load and WOA8. No
        // fingerprint read the pinned files yet, so the unlink cannot be told from a write
        // that restored the mtime, and the load fails.
        let raced = TextModel::load_deepseek41_with_hooks(
            root,
            1,
            Some(&digest_cache),
            crate::load_policy::deepseek41_dspark_enabled_env(),
            None,
            || {
                fs::rename(&staged_main_b, &main_path)?;
                fs::rename(&staged_engram_b, &engram_path)
            },
            || Ok(()),
        );
        assert!(raced.is_err());

        // A fresh load reads the reordered replacement shards cleanly with distinct bytes.
        let model_b = TextModel::load_deepseek41(root, 1, Some(&digest_cache)).unwrap();
        assert_ne!(model_b.source_weight_fingerprint(), Some(fp_a));
        let engram_b_t0 = model_b
            .deepseek_engram
            .as_ref()
            .unwrap()
            .rows
            .fetch_rows_ordered(0, 1, &sample_rows)
            .unwrap();
        let engram_b_t1 = model_b
            .deepseek_engram
            .as_ref()
            .unwrap()
            .rows
            .fetch_rows_ordered(1, 1, &sample_rows)
            .unwrap();
        assert_ne!(engram_b_t0, engram_a_t0);
        assert_ne!(engram_b_t1, engram_a_t1);
        let (_seed_b, logits_b) = run_eval(&model_b);
        assert_ne!(logits_b, logits_a);
    }

    #[test]
    fn deepseek41_load_ignores_broken_unreferenced_safetensors_link() {
        let (fixture, _) = super::deepseek41_fixture::Fixture::new();
        let root = &fixture.0;
        let plain = TextModel::load_deepseek41(root, 1, None).unwrap().source_weight_fingerprint();
        std::os::unix::fs::symlink(root.join("missing.safetensors"), root.join("adapter_model.safetensors")).unwrap();
        let loaded = TextModel::load_with_wired_limits(root, TextModel::TEST_DEEPSEEK41_WIRED_LIMITS)
            .unwrap()
            .source_weight_fingerprint();
        assert_eq!(loaded, plain);
        assert_eq!(Some(crate::session_cache::weights_fingerprint(root).unwrap()), plain);
    }

    #[test]
    fn deepseek41_symlinked_shards_fingerprint_by_their_checkpoint_names() {
        use std::os::unix::fs::symlink;

        let (plain, _) = super::deepseek41_fixture::Fixture::new();
        let (linked, _) = super::deepseek41_fixture::Fixture::new();
        let root = &linked.0;
        // Both shards resolve to files under `objects/` through links inside the root.
        fs::create_dir(root.join("objects")).unwrap();
        fs::rename(root.join("model.safetensors"), root.join("objects/a.safetensors")).unwrap();
        symlink("objects/a.safetensors", root.join("model.safetensors")).unwrap();
        fs::rename(root.join("engram/1.safetensors"), root.join("objects/e.safetensors")).unwrap();
        symlink("../objects/e.safetensors", root.join("engram/1.safetensors")).unwrap();

        let digest_cache = root.join("digest-cache");
        let loaded = TextModel::load_deepseek41(root, 1, Some(&digest_cache))
            .unwrap()
            .source_weight_fingerprint()
            .unwrap();
        let unpinned = crate::session_cache::weights_fingerprint_in_cache(root, Some(&digest_cache)).unwrap();
        let plain_loaded = TextModel::load_deepseek41(&plain.0, 1, None).unwrap().source_weight_fingerprint();
        assert_eq!(loaded, unpinned);
        assert_eq!(Some(loaded), plain_loaded);
        assert_eq!(crate::session_cache::weights_fingerprint(&plain.0).unwrap(), unpinned);
    }

    #[test]
    fn an_unlinked_safetensors_shard_fails_when_only_its_header_changed() {
        use std::io::Write;
        use std::os::unix::fs::FileExt;

        let make_shard = |path: &Path| {
            let header = br#"{"a":{"dtype":"BF16","shape":[8],"data_offsets":[0,16]},"b":{"dtype":"BF16","shape":[8],"data_offsets":[16,32]}}"#;
            let mut f = fs::File::create(path).unwrap();
            f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
            f.write_all(header).unwrap();
            f.write_all(&[0x3fu8; 16]).unwrap();
            f.write_all(&[0x40u8; 16]).unwrap();
        };

        for header_swap in [false, true] {
            let dir = std::env::temp_dir().join(format!(
                "vf-hdr-unlink-{}-{}",
                if header_swap { "swap" } else { "plain" },
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join("config.json"), "{}").unwrap();
            let shard_path = dir.join("model.safetensors");
            make_shard(&shard_path);

            let source = PinnedSource::open(&dir).unwrap();
            let _fp = source.fingerprint(Some(&dir.join("digests"))).unwrap();
            let pinned = source.shard(&shard_path).unwrap();

            if header_swap {
                // Swap tensor offsets in an equal-length JSON header while leaving payload bytes
                // untouched and restoring the original mtime before atomic replacement.
                let swapped = br#"{"b":{"dtype":"BF16","shape":[8],"data_offsets":[0,16]},"a":{"dtype":"BF16","shape":[8],"data_offsets":[16,32]}}"#;
                let old = fs::File::options().write(true).open(&shard_path).unwrap();
                let modified = old.metadata().unwrap().modified().unwrap();
                old.write_all_at(swapped, 8).unwrap();
                old.set_times(fs::FileTimes::new().set_modified(modified)).unwrap();
            }

            let staged = dir.join("staged.safetensors");
            make_shard(&staged);
            fs::rename(&staged, &shard_path).unwrap();

            if header_swap {
                assert!(pinned.verify().is_err());
            } else {
                pinned.verify().unwrap();
            }
            let _ = fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn deepseek41_header_only_unlink_after_fingerprint_fails_the_load() {
        use std::os::unix::fs::FileExt;

        let (fixture, _) = super::deepseek41_fixture::Fixture::new();
        let root = &fixture.0;
        let digest_cache = root.join("digest-cache");
        let main_path = root.join("model.safetensors");

        let raw = fs::read(&main_path).unwrap();
        let header_len = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
        let header_str = std::str::from_utf8(&raw[8..8 + header_len]).unwrap().to_owned();
        let k0 = "language_model.layers.0.attn.q_norm.weight";
        let k1 = "language_model.layers.1.attn.q_norm.weight";
        assert!(header_str.contains(k0) && header_str.contains(k1));
        let swapped_header = header_str
            .replace(k0, "__SWAP_TMP_KEY_000000000000000000000000000")
            .replace(k1, k0)
            .replace("__SWAP_TMP_KEY_000000000000000000000000000", k1);
        assert_eq!(swapped_header.len(), header_len);
        assert_ne!(swapped_header, header_str);

        let staged = root.join("staged.safetensors");
        fs::copy(&main_path, &staged).unwrap();

        // Equal-length header swap with identical payload and restored mtime followed by atomic
        // replacement between fingerprint and shard load must fail the post-load check.
        let result = TextModel::load_deepseek41_with_hook(root, 1, Some(&digest_cache), || {
            let old = fs::File::options().write(true).open(&main_path)?;
            let modified = old.metadata()?.modified()?;
            old.write_all_at(swapped_header.as_bytes(), 8)?;
            old.set_times(fs::FileTimes::new().set_modified(modified))?;
            fs::rename(&staged, &main_path)
        });
        assert!(result.is_err());
    }

    #[test]
    fn deepseek41_post_fingerprint_backbone_overwrite_keeps_loaded_weights_and_snapshots() {
        use std::os::unix::fs::FileExt;
        use crate::session_cache::{CacheScope, SessionCache};

        let (fixture, _) = super::deepseek41_fixture::Fixture::new();
        let root = &fixture.0;
        let digest_cache = root.join("digest-cache");
        let cache_dir = root.join("kv-cache");
        let main_path = root.join("model.safetensors");
        let tokens: Vec<u32> = (0..257).map(|i| 9 + i % 101).collect();

        let run_eval = |model: &TextModel| -> (u32, Vec<u32>) {
            let mut session = model.session(1024).unwrap();
            session.set_precision_mode(PrecisionMode::Exact);
            session.start_text_prefill(tokens.clone()).unwrap();
            assert_eq!(session.prefill_step_greedy().unwrap(), None);
            let seed = session.prefill_step_greedy().unwrap().unwrap();
            let logits = session
                .decode(seed)
                .unwrap()
                .logits
                .into_iter()
                .map(f32::to_bits)
                .collect();
            (seed, logits)
        };

        let mut model_a = TextModel::load_deepseek41(root, 1, Some(&digest_cache)).unwrap();
        let mut model_b = TextModel::load_deepseek41(root, 1, Some(&digest_cache)).unwrap();
        model_a.ignore_live_host_pressure = true;
        model_b.ignore_live_host_pressure = true;
        let fp_a = model_a.source_weight_fingerprint().unwrap();
        assert_eq!(model_b.source_weight_fingerprint(), Some(fp_a));
        let (seed_a, logits_a) = run_eval(&model_a);

        // Overwrite language_model.head.weight in place after fingerprinting and before model_b
        // runs its first forward pass, leaving the streamed Engram shard untouched.
        let raw = fs::read(&main_path).unwrap();
        let header_len = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
        let data_start = 8 + header_len;
        let parsed: serde_json::Value = serde_json::from_slice(&raw[8..data_start]).unwrap();
        let head_offsets = &parsed["language_model.head.weight"]["data_offsets"];
        let head_start = data_start + head_offsets[0].as_u64().unwrap() as usize;
        let head_end = data_start + head_offsets[1].as_u64().unwrap() as usize;
        let mut flipped = raw[head_start..head_end].to_vec();
        for byte in flipped.iter_mut() {
            *byte ^= 0x10;
        }
        let main_file = fs::File::options().write(true).open(&main_path).unwrap();
        main_file.write_all_at(&flipped, head_start as u64).unwrap();
        drop(main_file);

        // Because resident tensors materialized before the post-load check, model_b still runs
        // weights A and publishes a snapshot that restores bit-identically on model_a.
        let (seed_b, logits_b) = run_eval(&model_b);
        assert_eq!(seed_b, seed_a);
        assert_eq!(logits_b, logits_a);

        let cache = Arc::new(SessionCache::open(&cache_dir).unwrap());
        let scope = CacheScope::durable(cache.clone());
        let mut export_session = model_b.session(1024).unwrap();
        export_session.set_precision_mode(PrecisionMode::Exact);
        export_session.start_text_prefill(tokens.clone()).unwrap();
        assert_eq!(export_session.prefill_step_greedy().unwrap(), None);
        let domain_b = model_b.session_cache_domain(fp_a, &export_session);
        scope
            .store(&domain_b, &tokens, 256, |missing, sink| {
                export_session.export_snapshot(256, missing, true, sink).is_ok()
            })
            .unwrap();
        drop(export_session);
        drop(scope);
        Arc::try_unwrap(cache).unwrap_or_else(|_| panic!("unique cache")).finish().unwrap();

        let cache = Arc::new(SessionCache::open(&cache_dir).unwrap());
        let scope = CacheScope::durable(cache);
        let mut restore_session = model_a.session(1024).unwrap();
        restore_session.set_precision_mode(PrecisionMode::Exact);
        let domain_a = model_a.session_cache_domain(fp_a, &restore_session);
        let plan = scope.probe(&domain_a, &tokens, &[256]).unwrap();
        let restored = scope.load(&plan).unwrap();
        restored.start(&mut restore_session, tokens.clone()).unwrap();
        assert_eq!(restore_session.prefill_step_greedy().unwrap(), Some(seed_a));
        let restored_logits: Vec<u32> = restore_session
            .decode(seed_a)
            .unwrap()
            .logits
            .into_iter()
            .map(f32::to_bits)
            .collect();
        assert_eq!(restored_logits, logits_a);

        // A fresh load reads the overwritten backbone with distinct fingerprint and logits.
        let model_c = TextModel::load_deepseek41(root, 1, Some(&digest_cache)).unwrap();
        assert_ne!(model_c.source_weight_fingerprint(), Some(fp_a));
        let (_, logits_c) = run_eval(&model_c);
        assert_ne!(logits_c, logits_a);
    }

    #[test]
    fn gguf_streaming_cache_reuses_full_cache_without_materializing_ple() {
        // Run inside an isolated child process so process-global MLX peak counters are never
        // perturbed by concurrent GPU tests in the same test binary.
        const CHILD_ENV: &str = "VESPERFORGE_GGUF_STREAM_PEAK_CHILD";
        if std::env::var_os(CHILD_ENV).is_none() {
            let exe = std::env::current_exe().unwrap();
            let output = std::process::Command::new(exe)
                .args([
                    "--exact",
                    "text::tests::gguf_streaming_cache_reuses_full_cache_without_materializing_ple",
                    "--nocapture",
                ])
                .env(CHILD_ENV, "1")
                .output()
                .unwrap();
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                output.status.success() && stderr.contains("gguf_streaming_peak "),
                "isolated GGUF streaming peak test failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&output.stdout),
                stderr,
            );
            eprint!("{stderr}");
            return;
        }
        gguf_streaming_fixture(None);
    }

    #[test]
    fn gguf_warm_cache_and_cold_nocache_pack_head_from_fd_0ulp() {
        gguf_head_child("text::tests::gguf_warm_cache_and_cold_nocache_pack_head_from_fd_0ulp",
                        &["packed"]);
    }

    #[test]
    fn gguf_tied_and_quantized_and_env_disabled_fallbacks() {
        gguf_head_child("text::tests::gguf_tied_and_quantized_and_env_disabled_fallbacks",
                        &["tied", "quantized", "generic_disabled", "dsv41_disabled", "refused"]);
    }

    #[test]
    fn gguf_invalid_full_cache_heals_and_reuses_stream_cache_with_bf16_head() {
        gguf_head_child("text::tests::gguf_invalid_full_cache_heals_and_reuses_stream_cache_with_bf16_head",
                        &["heal"]);
    }

    fn gguf_head_child(test: &str, cases: &[&str]) {
        const CHILD: &str = "VESPERFORGE_TEST_GGUF_HEAD";
        if let Ok(case) = env::var(CHILD) {
            assert!(cases.contains(&case.as_str()));
            gguf_streaming_fixture(Some(&case));
            return;
        }
        for case in cases {
            let output = std::process::Command::new(env::current_exe().unwrap())
                .args(["--exact", test, "--nocapture"])
                .env(CHILD, case)
                .env("VESPERFORGE_PACKED_HEAD", if *case == "generic_disabled" { "0" } else { "1" })
                .env("VESPERFORGE_DSV41_PACKED_HEAD", if *case == "dsv41_disabled" { "0" } else { "1" })
                .output().unwrap();
            assert_child_passed(&output, case);
        }
    }

    fn gguf_streaming_fixture(head_case: Option<&str>) {
        use crate::bench_memory::Memory;
        let ample_memory = GgufTestMemory {
            host: 16 << 30,
            limits: [12 << 30, 12 << 30, 1, 0],
            cache_bytes: 1 << 20,
        };
        let tight_memory = GgufTestMemory { limits: [12 << 30, 128 << 20, 2, 0], ..ample_memory };
        GGUF_TEST_MEMORY.set(Some(ample_memory));

        struct Cleanup(PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }

        let dir = std::env::temp_dir().join(format!(
            "vf-gguf-stream-miss-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let _cleanup = Cleanup(dir.clone());
        let cache_dir = dir.join("cache");
        fs::create_dir_all(&cache_dir).unwrap();

        // Build a valid qwen4exp GGUF with a 45 MiB IQ4_NL PLE table and a 3 MiB backbone.
        let heal = head_case == Some("heal");
        let vocab = if heal { 248_320 } else { 256 };
        const HIDDEN: usize = 2048;
        const HC_STREAMS: usize = 4;
        const HC_WIDTH: usize = HIDDEN * HC_STREAMS;
        let hc_lowrank = if heal { 256 } else { 64 };
        const PLE_WIDTH: usize = 128;
        const PLE_ROWS: usize = 655_360;
        const PLE_BYTES: u64 = (PLE_ROWS as u64) * ((PLE_WIDTH as u64) / 32) * 18;

        let mut embd_q4 = vec![0u8; vocab * (HIDDEN / 32) * 18];
        for (block_idx, block) in embd_q4.chunks_exact_mut(18).enumerate() {
            block[0..2].copy_from_slice(&0x2c00u16.to_le_bytes());
            for (j, byte) in block[2..].iter_mut().enumerate() {
                let lo = ((block_idx + j * 3 + 1) & 0x0f) as u8;
                let hi = ((block_idx * 5 + j * 7 + 2) & 0x0f) as u8;
                *byte = lo | (hi << 4);
            }
        }
        let mut hc_norm = vec![0u8; HC_WIDTH * 2];
        for (i, slot) in hc_norm.chunks_exact_mut(2).enumerate() {
            let bits: u16 = if i % 2 == 0 { 0x3c00 } else { 0xbc00 };
            slot.copy_from_slice(&bits.to_le_bytes());
        }
        let bf16_table: [u16; 8] = [0x3c00, 0xbc00, 0x3c80, 0xbc80, 0x3d00, 0xbd00, 0x3b80, 0xbb80];
        let mut hc_down = vec![0u8; hc_lowrank * HC_WIDTH * 2];
        for (i, slot) in hc_down.chunks_exact_mut(2).enumerate() {
            slot.copy_from_slice(&bf16_table[(i * 3 + 1) % bf16_table.len()].to_le_bytes());
        }
        let mut hc_up = vec![0u8; HC_WIDTH * hc_lowrank * 2];
        for (i, slot) in hc_up.chunks_exact_mut(2).enumerate() {
            slot.copy_from_slice(&bf16_table[(i * 5 + 2) % bf16_table.len()].to_le_bytes());
        }
        let mut out_q6k = vec![0u8; if heal { 0 } else { vocab * (HIDDEN / 256) * 210 }];
        for (block_idx, block) in out_q6k.chunks_exact_mut(210).enumerate() {
            for (j, b) in block[0..128].iter_mut().enumerate() {
                *b = (((block_idx * 7 + j * 11) & 0xff) as u8) ^ 0x5a;
            }
            for (j, b) in block[128..192].iter_mut().enumerate() {
                *b = ((block_idx + j * 5) & 0xff) as u8;
            }
            for (j, b) in block[192..208].iter_mut().enumerate() {
                let s: i8 = ((block_idx + j) % 7) as i8 - 3;
                *b = if s == 0 { 1u8 } else { s as u8 };
            }
            block[208..210].copy_from_slice(&0x2800u16.to_le_bytes());
        }
        let bf16_head: Vec<_> = if head_case.is_some() {
            (0..vocab * HIDDEN).flat_map(|i| {
                let bits = if head_case == Some("refused") {
                    0
                } else {
                    let row = i / HIDDEN;
                    let exponent = if head_case == Some("tied") { (row % 8) as u16 * 128 } else { 0 };
                    0x3d00 + exponent + ((i * 13 + row) % 127) as u16
                };
                bits.to_le_bytes()
            }).collect()
        } else {
            Vec::new()
        };
        let output_head = match head_case {
            Some("tied") => None,
            None | Some("quantized") => Some((14, out_q6k.as_slice())),
            _ => Some((30, bf16_head.as_slice())),
        };
        let mut ple_iq4 = vec![0u8; if head_case.is_none() { PLE_BYTES as usize } else { 0 }];
        for (block_idx, block) in ple_iq4.chunks_exact_mut(18).enumerate() {
            block[0..2].copy_from_slice(&0x2c00u16.to_le_bytes());
            block[2] = (block_idx & 0xff) as u8;
        }

        let gguf_path = dir.join("stream-test.gguf");
        let write_checkpoint = |path: &Path, encoding: u32, embedding: &[u8], include_ple: bool, split: Option<u32>| {
            let mut bytes = b"GGUF".to_vec();
            let push_u32 = |out: &mut Vec<u8>, v: u32| out.extend_from_slice(&v.to_le_bytes());
            let push_u64 = |out: &mut Vec<u8>, v: u64| out.extend_from_slice(&v.to_le_bytes());
            let push_i64 = |out: &mut Vec<u8>, v: i64| out.extend_from_slice(&v.to_le_bytes());
            let push_str = |out: &mut Vec<u8>, s: &str| {
                push_u64(out, s.len() as u64);
                out.extend_from_slice(s.as_bytes());
            };
            let push_u32_arr = |out: &mut Vec<u8>, key: &str, vals: &[u32]| {
                push_str(out, key);
                push_u32(out, 9);
                push_u32(out, 4);
                push_u64(out, vals.len() as u64);
                for &v in vals {
                    push_u32(out, v);
                }
            };
            let push_i64_arr = |out: &mut Vec<u8>, key: &str, vals: &[i64]| {
                push_str(out, key);
                push_u32(out, 9);
                push_u32(out, 11);
                push_u64(out, vals.len() as u64);
                for &v in vals {
                    push_i64(out, v);
                }
            };

            let table_dims = [HIDDEN as u64, vocab as u64];
            let down_dims = [HC_WIDTH as u64, hc_lowrank as u64];
            let up_dims = [hc_lowrank as u64, HC_WIDTH as u64];
            let mut tensors: Vec<(&str, &[u64], u32, &[u8])> = vec![
                ("token_embd.weight", &table_dims, encoding, embedding),
                ("output_hc_norm.weight", &[HC_WIDTH as u64], 30, &hc_norm),
                ("output_hc_down.weight", &down_dims, 30, &hc_down),
                ("output_hc_up.weight", &up_dims, 30, &hc_up),
            ];
            if let Some((encoding, head)) = output_head {
                tensors.push(("output.weight", &table_dims, encoding, head));
            }
            if include_ple {
                tensors.push(("per_layer_token_embd.weight", &[PLE_WIDTH as u64, PLE_ROWS as u64], 20, &ple_iq4));
            }

            if split == Some(1) {
                tensors.retain(|(name, ..)| *name == "per_layer_token_embd.weight");
            }
            push_u32(&mut bytes, 3);
            push_u64(&mut bytes, tensors.len() as u64);
            push_u64(&mut bytes, if split.is_some() { 11 } else { 9 });
            if let Some(index) = split {
                for (key, value) in [("split.no", index), ("split.count", 2)] {
                    push_str(&mut bytes, key);
                    push_u32(&mut bytes, 4);
                    push_u32(&mut bytes, value);
                }
            }

            push_str(&mut bytes, "general.architecture");
            push_u32(&mut bytes, 8);
            push_str(&mut bytes, "qwen4exp");
            push_str(&mut bytes, "qwen4exp.block_count");
            push_u32(&mut bytes, 4);
            push_u32(&mut bytes, 1);
            push_str(&mut bytes, "qwen4exp.embedding_length");
            push_u32(&mut bytes, 4);
            push_u32(&mut bytes, HIDDEN as u32);
            push_str(&mut bytes, "qwen4exp.ple.ngram_size");
            push_u32(&mut bytes, 4);
            push_u32(&mut bytes, 3);
            push_str(&mut bytes, "qwen4exp.ple.heads_per_ngram");
            push_u32(&mut bytes, 4);
            push_u32(&mut bytes, 8);
            push_u32_arr(&mut bytes, "qwen4exp.ple.layers", &[0]);
            push_i64_arr(&mut bytes, "qwen4exp.ple.layer_multipliers", &[1, 2, 3]);
            let head_vocab = [32i64; 16];
            let head_offsets: [i64; 16] = std::array::from_fn(|i| (i as i64) * 32);
            push_i64_arr(&mut bytes, "qwen4exp.ple.head_vocab_sizes", &head_vocab);
            push_i64_arr(&mut bytes, "qwen4exp.ple.head_offsets", &head_offsets);

            let mut offset = 0usize;
            for (name, dims, kind, data) in &tensors {
                push_str(&mut bytes, name);
                push_u32(&mut bytes, dims.len() as u32);
                for &d in *dims {
                    push_u64(&mut bytes, d);
                }
                push_u32(&mut bytes, *kind);
                push_u64(&mut bytes, offset as u64);
                offset += data.len().next_multiple_of(32);
            }
            bytes.resize(bytes.len().next_multiple_of(32), 0);
            for (_, _, _, data) in &tensors {
                bytes.extend_from_slice(data);
                bytes.resize(bytes.len().next_multiple_of(32), 0);
            }
            fs::write(path, bytes).unwrap();
        };
        if head_case == Some("tied") {
            write_checkpoint(&gguf_path, 30, &bf16_head, false, None);
        } else {
            write_checkpoint(&gguf_path, 2, &embd_q4, head_case.is_none(), None);
        }

        let make_shell = |stream_mode: StreamMode| -> TextModel {
            let mut native = std::ptr::null_mut();
            native_call(|err, cap| unsafe {
                vf_text_model_new(
                    std::ptr::null(),
                    0,
                    0,
                    8,
                    true,
                    32,
                    4,
                    0,
                    false,
                    false,
                    &mut native,
                    err,
                    cap,
                )
            })
            .unwrap();
            if heal {
                native_call(|err, cap| unsafe {
                    vf_flash_geometry_config(
                        native, 2048, 256, 16, 2, 16, 32, 256, 512, 512, 128, err, cap,
                    )
                }).unwrap();
            }
            unsafe { vf_text_model_set_max_context(native, 1024) };
            TextModel {
                native: NonNull::new(native).unwrap(),
                routing: KernelRouting::from_env(),
                vocab_size: vocab,
                max_context: 1024,
                spatial_merge_size: 2,
                kind: ModelKind::Qwen4Moe35B,
                ple_tables: None,
                ple_table_meta: None,
                glm_embedding: None,
            text_embedding: None,
                deepseek_engram: None,
                stream_mode,
                low_watermark_bytes: engram_stream::DEFAULT_LOW_WATERMARK_MIB << 20,
                ignore_live_host_pressure: false,
                has_standby_tables: false,
                resident_tables_evicted: Arc::new(AtomicBool::new(true)),
                loaded_weight_bytes: 0,
                streamed_table_bytes: 0,
                evicted_table_bytes: AtomicU64::new(0),
                last_memory_probe_ns: AtomicU64::new(0),
                last_kv_probe_bucket: AtomicU64::new(0),
                glm_prefill_width: None,
                streams: 1,
                mtp: false,
                policy_cap_bytes: None,
                source_weight_fingerprint: None,
                _allocator_lease: None,
                source: None,
                effective_weight_fingerprint: [0; 32],
            has_bos_sink_guard: false,
            defers_prefill: false,
            }
        };

        let eval_backbone_logits = |model: &TextModel| -> (u32, Vec<u32>) {
            let mut session = std::ptr::null_mut();
            native_call(|err, cap| unsafe {
                vf_text_session_new(model.native.as_ptr(), &mut session, err, cap)
            })
            .unwrap();
            let tokens = [1u32, 7, 42, 129];
            let positions = [0i32, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3];
            let mut logits = vec![0.0f32; vocab];
            let mut next_token = u32::MAX;
            let rc = native_call(|err, cap| unsafe {
                vf_text_forward_p(
                    session,
                    tokens.as_ptr(),
                    positions.as_ptr(),
                    tokens.len(),
                    std::ptr::null(),
                    0,
                    logits.as_mut_ptr(),
                    vocab,
                    &mut next_token,
                    Plan::EXACT.bits(),
                    0,
                    std::ptr::null_mut(),
                    err,
                    cap,
                )
            });
            unsafe { vf_text_session_free(session) };
            rc.unwrap();
            assert!(logits.iter().all(|v| v.is_finite()));
            let min = logits.iter().copied().fold(f32::INFINITY, f32::min);
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            if head_case != Some("refused") {
                assert!(max > min, "backbone logits must be non-trivial");
            }
            (next_token, logits.into_iter().map(f32::to_bits).collect())
        };

        let cache_header = |path: &Path| -> serde_json::Value {
            use std::io::Read as _;
            let mut file = fs::File::open(path).unwrap();
            let mut length = [0; 8];
            file.read_exact(&mut length).unwrap();
            let mut header = vec![0; u64::from_le_bytes(length) as usize];
            file.read_exact(&mut header).unwrap();
            serde_json::from_slice(&header).unwrap()
        };
        let count_ple_shards = |path: &Path| -> usize {
            cache_header(path)
                .as_object()
                .unwrap()
                .keys()
                .filter(|k| k.contains(".ple.ple_embedding.ngram_embedding.shards."))
                .count()
        };

        let _cache_guard = CACHE_LIMIT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let reset_mlx = || {
            let mut cache = crate::governor::WiredLimitArbiter::global().cache_lease(64 << 20).unwrap();
            cache.finish().unwrap();
            crate::upscale::reset_peak_memory();
        };

        let cp = gguf::Checkpoint::open(&gguf_path).unwrap();
        if heal {
            use std::io::Write as _;
            use std::os::unix::fs::MetadataExt as _;
            let full = cp.cache_path(&cache_dir, false).unwrap();
            let stream = full.with_extension("stream-v2.safetensors");
            let down_at = bf16_head.len();
            let up_at = down_at + hc_down.len();
            let header = serde_json::json!({
                "__metadata__": { "vesperforge_affine": "" },
                "language_model.lm_head.weight": {
                    "dtype": "BF16", "shape": [vocab, HIDDEN], "data_offsets": [0, down_at],
                },
                "language_model.model.hyper_connection_mixer.input_mix_weight_down.weight": {
                    "dtype": "BF16", "shape": [hc_lowrank, HC_WIDTH], "data_offsets": [down_at, up_at],
                },
                "language_model.model.hyper_connection_mixer.input_mix_weight_up.weight": {
                    "dtype": "BF16", "shape": [HC_WIDTH, hc_lowrank],
                    "data_offsets": [up_at, up_at + hc_up.len()],
                },
            });
            let mut header = serde_json::to_vec(&header).unwrap();
            header.resize(header.len().next_multiple_of(8), b' ');
            let mut bad = fs::File::create(&full).unwrap();
            bad.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
            bad.write_all(&header).unwrap();
            bad.write_all(&bf16_head).unwrap();
            bad.write_all(&hc_down).unwrap();
            bad.write_all(&hc_up).unwrap();
            drop(bad);
            drop(bf16_head);
            drop(embd_q4);

            let load = || {
                let source = PinnedSource::gguf(&gguf_path, Some(&cp)).unwrap();
                make_shell(StreamMode::Always)
                    .finish_gguf_with_check(source, &cp, Some(&cache_dir), true).unwrap()
            };
            assert!(!GGUF_TEST_SMALL_VOCAB.get());
            assert!(!stream.exists());
            GGUF_TEST_CACHE_EVENT.set(Some(GgufTestCacheEvent::MissingNorm));
            let healed = load();
            assert!(GGUF_TEST_CACHE_EVENT.get().is_none());
            assert!(!full.exists(), "the rejected full cache must be removed");
            assert!(healed.text_embedding.is_some() && healed.streamed_table_bytes > 0);
            let inode = fs::metadata(&stream).unwrap().ino();
            let logits = eval_backbone_logits(&healed);
            drop(healed);

            let warm = load();
            assert_eq!(fs::metadata(&stream).unwrap().ino(), inode);
            assert_eq!(eval_backbone_logits(&warm), logits);
            assert!(!full.exists());
            return;
        }
        if let Some(case) = head_case {
            GGUF_TEST_SMALL_VOCAB.set(true);
            let load = |cache, check_model| {
                let source = PinnedSource::gguf(&gguf_path, Some(&cp)).unwrap();
                make_shell(StreamMode::Never)
                    .finish_gguf_with_check(source, &cp, cache, check_model).unwrap()
            };
            let layout = |model: &TextModel| {
                let mut head = None;
                assert!(model.visit_weight_layout(|name, encoding, _, bytes, _, _| {
                    if name == "language_model.lm_head.weight" {
                        assert!(head.replace((encoding.to_owned(), bytes)).is_none());
                    }
                }));
                head.unwrap()
            };
            let baseline = load(None, false);
            let expected = eval_backbone_logits(&baseline);
            let baseline_layout = layout(&baseline);
            let cache = cp.cache_path(&cache_dir, false).unwrap();
            assert!(!cache.exists());
            let mut resident = None;
            let mut inode = None;
            for dir in [None, Some(cache_dir.as_path()), Some(cache_dir.as_path())] {
                use std::os::unix::fs::MetadataExt;
                let model = load(dir, true);
                let head = layout(&model);
                if case == "packed" {
                    assert_eq!(baseline_layout.0, "BF16");
                    assert_eq!(head.0, "PACKED_BF16");
                    assert!(head.1 < baseline_layout.1);
                } else {
                    assert_eq!(head, baseline_layout, "{case}");
                }
                assert_eq!(eval_backbone_logits(&model), expected, "{case}");
                if let Some(previous) = resident.filter(|_| case != "tied") {
                    assert_eq!(model.loaded_weight_bytes, previous, "{case}");
                }
                resident = Some(model.loaded_weight_bytes);
                if dir.is_some() {
                    assert_eq!(cache_header(&cache)["language_model.lm_head.weight"]["dtype"],
                               if case == "quantized" { "U32" } else { "BF16" });
                    let current = fs::metadata(&cache).unwrap().ino();
                    if let Some(previous) = inode { assert_eq!(current, previous); }
                    inode = Some(current);
                } else {
                    assert!(!cache.exists());
                }
            }
            if case == "packed" {
                use std::os::unix::fs::MetadataExt;
                let unchecked = load(Some(&cache_dir), false);
                assert_eq!(layout(&unchecked), baseline_layout);
                assert_eq!(eval_backbone_logits(&unchecked), expected);

                for event in [GgufTestCacheEvent::WarmReplace, GgufTestCacheEvent::ColdReplace,
                              GgufTestCacheEvent::NoSavedFd] {
                    if event != GgufTestCacheEvent::WarmReplace {
                        fs::remove_file(&cache).unwrap();
                    }
                    GGUF_TEST_CACHE_EVENT.set(Some(event));
                    let model = load(Some(&cache_dir), true);
                    assert!(GGUF_TEST_CACHE_EVENT.get().is_none());
                    assert_eq!(layout(&model).0, "PACKED_BF16");
                    assert_eq!(eval_backbone_logits(&model), expected);
                    if event != GgufTestCacheEvent::NoSavedFd {
                        assert_eq!(fs::metadata(&cache).unwrap().ino(), GGUF_TEST_REPLACEMENT_INODE.get());
                    }
                }

                // A bias entry prevents the cache loader from skipping the head. Its dense
                // head remains eligible for the ordinary in-memory pack.
                let bytes = fs::read(&cache).unwrap();
                let start = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
                let mut header = cache_header(&cache);
                let payload = &bytes[start..];
                header["language_model.lm_head.biases"] = serde_json::json!({
                    "dtype": "BF16", "shape": [1], "data_offsets": [payload.len(), payload.len() + 2],
                });
                let mut payload = payload.to_vec();
                payload.extend([0; 2]);
                write_head_test_shard(&cache, header, &payload);
                let model = load(Some(&cache_dir), true);
                assert_eq!(layout(&model).0, "PACKED_BF16");
                assert_eq!(eval_backbone_logits(&model), expected);
            }
            if case == "refused" {
                LOAD_STEP_BYTES.set(Some(0));
                let model = load(Some(&cache_dir), true);
                assert_eq!(layout(&model), baseline_layout);
                assert_eq!(LOAD_STEP_BYTES.replace(None), Some(model.loaded_weight_bytes));
            }
            GGUF_TEST_SMALL_VOCAB.set(false);
            return;
        }
        let embed_bytes = (vocab * HIDDEN / 32 * 20) as u64;
        let both_bytes = PLE_BYTES + embed_bytes;
        assert_eq!(cp.streamable_table_bytes().resident, both_bytes);
        let full_cache = cp.cache_path(&cache_dir, false).unwrap();
        let stream_cache = full_cache.with_extension("stream-v2.safetensors");
        let legacy_cache = full_cache.with_extension("stream.safetensors");

        // 1. Populate only the full GGUF cache containing all 128 PLE shards.
        reset_mlx();
        let active_before_full = Memory::sample().mlx_active_bytes;
        let full_source = PinnedSource::gguf(&gguf_path, Some(&cp)).unwrap();
        let full_model = make_shell(StreamMode::Never)
            .finish_gguf_with_check(full_source, &cp, Some(&cache_dir), false)
            .unwrap();
        let full_peak_delta = Memory::sample().mlx_peak_bytes.saturating_sub(active_before_full);
        let full_weight_bytes = unsafe { vf_text_model_weight_bytes(full_model.native.as_ptr()) };
        assert!(full_cache.is_file());
        assert!(!stream_cache.is_file());
        assert!(full_weight_bytes > PLE_BYTES);
        assert!(full_peak_delta >= PLE_BYTES, "full load peak {full_peak_delta} < PLE {PLE_BYTES}");
        assert_eq!(count_ple_shards(&full_cache), 128);
        let summary = full_model.ple_stream_summary().unwrap();
        assert!(!summary.active);
        assert_eq!(summary.mode, "never");
        assert_eq!(summary.disk_table_bytes, PLE_BYTES);
        assert_eq!(summary.resident_table_bytes, PLE_BYTES);
        assert_eq!(summary.streamed_table_bytes, 0);
        assert_eq!(summary.cache_allocated_bytes, 0);
        assert!(cache_header(&full_cache).get("language_model.model.embed_tokens.weight").is_some());
        let (direct_token, direct_logits) = eval_backbone_logits(&full_model);
        drop(full_model);
        let direct_weight_bytes = full_weight_bytes - both_bytes;

        use std::os::unix::fs::MetadataExt;
        let load = |mode| {
            reset_mlx();
            let before = Memory::sample().mlx_active_bytes;
            let source = PinnedSource::gguf(&gguf_path, Some(&cp)).unwrap();
            let model = make_shell(mode)
                .finish_gguf_with_check(source, &cp, Some(&cache_dir), false)
                .unwrap();
            let peak = Memory::sample().mlx_peak_bytes.saturating_sub(before);
            (model, peak)
        };
        let check_streamed = |model: &TextModel, peak| {
            let summary = model.ple_stream_summary().unwrap();
            assert!(summary.active);
            assert_eq!(summary.mode, "always");
            assert_eq!(summary.streamed_table_bytes, PLE_BYTES);
            assert_eq!(summary.resident_table_bytes, 0);
            assert!(summary.cache_allocated_bytes <= summary.cache_limit_bytes);
            assert!(peak < PLE_BYTES / 2, "stream load peak {peak} vs PLE {PLE_BYTES}");
            assert_eq!(unsafe { vf_text_model_weight_bytes(model.native.as_ptr()) }, direct_weight_bytes);
            assert_eq!(model.streamed_table_bytes, both_bytes);
            assert_eq!(model.loaded_weight_bytes, full_weight_bytes);
            let (token, logits) = eval_backbone_logits(model);
            assert_eq!(token, direct_token);
            assert_eq!(logits, direct_logits);
        };

        let (full_hit, stream_full_peak) = load(StreamMode::Always);
        assert!(!stream_cache.exists(), "streaming full cache hit wrote a second cache");
        check_streamed(&full_hit, stream_full_peak);
        drop(full_hit);
        fs::remove_file(&full_cache).unwrap();

        fs::write(&legacy_cache, b"unused legacy streaming cache").unwrap();
        let (stream_miss, stream_miss_peak) = load(StreamMode::Always);
        assert!(!full_cache.exists(), "streaming cache miss published a full cache");
        assert_eq!(fs::read(&legacy_cache).unwrap(), b"unused legacy streaming cache");
        let stream_inode = fs::metadata(&stream_cache).unwrap().ino();
        assert_eq!(count_ple_shards(&stream_cache), 0);
        let header = cache_header(&stream_cache);
        assert!(!header.as_object().unwrap().keys().any(|key| key.contains("embed_tokens")));
        assert!(!header["__metadata__"]["vesperforge_affine"].as_str().unwrap().contains("embed_tokens"));
        check_streamed(&stream_miss, stream_miss_peak);
        drop(stream_miss);

        let (stream_hit, stream_hit_peak) = load(StreamMode::Always);
        assert_eq!(fs::metadata(&stream_cache).unwrap().ino(), stream_inode);
        assert!(!full_cache.exists());
        check_streamed(&stream_hit, stream_hit_peak);
        drop(stream_hit);

        let (full_rebuild, full_rebuild_peak) = load(StreamMode::Never);
        assert_eq!(count_ple_shards(&full_cache), 128);
        assert!(!stream_cache.exists(), "full cache rebuild left the streaming cache");
        assert_eq!(unsafe { vf_text_model_weight_bytes(full_rebuild.native.as_ptr()) }, full_weight_bytes);
        assert!(full_rebuild_peak >= PLE_BYTES);
        drop(full_rebuild);

        let (full_hit, full_hit_peak) = load(StreamMode::Never);
        assert_eq!(unsafe { vf_text_model_weight_bytes(full_hit.native.as_ptr()) }, full_weight_bytes);
        assert!(full_hit_peak >= PLE_BYTES);
        drop(full_hit);

        for changed in 0..2 {
            use std::os::unix::fs::FileExt as _;
            let paths = [dir.join("tamper-00001-of-00002.gguf"), dir.join("tamper-00002-of-00002.gguf")];
            write_checkpoint(&paths[0], 2, &embd_q4, false, Some(0));
            write_checkpoint(&paths[1], 2, &embd_q4, true, Some(1));
            let cp = gguf::Checkpoint::open(&paths[0]).unwrap();
            let source = PinnedSource::gguf(&paths[0], Some(&cp)).unwrap();
            let model = make_shell(StreamMode::Always)
                .finish_gguf_with_check(source, &cp, None, false).unwrap();
            let guards = [
                model.text_embedding.as_ref().unwrap().guard(),
                model.ple_tables.as_ref().unwrap().guard(),
            ];
            model.verify_streaming_weights().unwrap();
            let name = ["token_embd.weight", "per_layer_token_embd.weight"][changed];
            let offset = cp.shards[changed].tensors.iter().find(|tensor| tensor.name == name).unwrap().offset;
            let file = fs::OpenOptions::new().write(true).open(&paths[changed]).unwrap();
            file.write_all_at(&[0xff], offset).unwrap();
            assert!(guards[changed].verify_all().is_err(), "{name}");
            assert!(model.verify_streaming_weights().is_err(), "{name}");
            guards[1 - changed].verify_all().unwrap();
        }

        use gguf::Encoding::*;
        for encoding in [Bf16, F16, Iq4Nl, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4K, Q5K, Q6K] {
            let (cols, block_bytes) = encoding.block();
            let mut embedding = vec![0; vocab * HIDDEN / cols as usize * block_bytes as usize];
            for (i, block) in embedding.chunks_exact_mut(block_bytes as usize).enumerate() {
                for (j, byte) in block.iter_mut().enumerate() {
                    *byte = (i * 17 + j * 13 + i / 7) as u8;
                }
                let half = |block: &mut [u8], offset, value: u16| {
                    block[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
                };
                let variation = (i % 127) as u16;
                match encoding {
                    Bf16 => half(block, 0, 0x3c00 + variation),
                    F16 => half(block, 0, 0x2800 + variation),
                    Q6K => half(block, 208, 0x2800 + variation),
                    Q4_1 | Q5_1 | Q4K | Q5K => {
                        half(block, 0, 0x2c00 + variation);
                        half(block, 2, 0x2800 + variation);
                    }
                    _ => half(block, 0, 0x2c00 + variation),
                }
            }
            let path = dir.join("encoding.gguf");
            write_checkpoint(&path, encoding as u32, &embedding, false, None);
            let cp = gguf::Checkpoint::open(&path).unwrap();
            let load = |mode| {
                let source = PinnedSource::gguf(&path, Some(&cp)).unwrap();
                make_shell(mode).finish_gguf_with_check(source, &cp, None, false).unwrap()
            };
            let resident = load(StreamMode::Never);
            assert!(resident.text_embedding.is_none());
            let expected = eval_backbone_logits(&resident);
            let streamed = load(StreamMode::Always);
            assert!(streamed.text_embedding.is_some(), "{}", encoding.name());
            assert_eq!(streamed.resident_table_bytes(), 0);
            assert_eq!(eval_backbone_logits(&streamed), expected, "{}", encoding.name());

            let auto = load(StreamMode::Auto);
            let table = auto.text_embedding.as_ref().unwrap();
            assert_eq!(auto.host_cache_memory(), Some((0, 0)));
            assert_eq!(auto.resident_table_bytes(), table.table_bytes());
            assert_eq!(eval_backbone_logits(&auto), expected, "{}", encoding.name());
            assert_eq!(auto.evict_resident_tables_bytes().unwrap(), table.table_bytes());
            assert_eq!(auto.resident_table_bytes(), 0);
            assert_eq!(auto.evict_resident_tables_bytes().unwrap(), 0);
            assert_eq!(eval_backbone_logits(&auto), expected, "{}", encoding.name());
            let (limit, allocated) = auto.host_cache_memory().unwrap();
            assert_eq!(limit, table.cache_limit() as u64);
            assert!(allocated > 0 && allocated <= limit);

            GGUF_TEST_MEMORY.set(Some(tight_memory));
            let startup_streamed = load(StreamMode::Auto);
            GGUF_TEST_MEMORY.set(Some(ample_memory));
            assert!(startup_streamed.text_embedding.is_some(), "{}", encoding.name());
            assert!(!startup_streamed.has_standby_tables);
            assert_eq!(startup_streamed.resident_table_bytes(), 0);
            assert_eq!(startup_streamed.host_cache_memory().unwrap().0, tight_memory.cache_bytes as u64);
            assert_eq!(eval_backbone_logits(&startup_streamed), expected, "{}", encoding.name());
        }

        eprintln!(
            "gguf_streaming_peak ple={PLE_BYTES} backbone={direct_weight_bytes} full_build={full_peak_delta} stream_full_hit={stream_full_peak} stream_miss={stream_miss_peak} stream_hit={stream_hit_peak} full_rebuild={full_rebuild_peak} full_hit={full_hit_peak} token={direct_token}"
        );
    }

    #[test]
    fn gguf_cache_rejects_shard_rewritten_after_header_and_reload_reads_current_weights() {
        struct Cleanup(PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let dir = std::env::temp_dir().join(format!(
            "vf-gguf-cache-rewrite-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let _cleanup = Cleanup(dir.clone());
        let cache_dir = dir.join("cache");
        let control_dir = dir.join("control");
        fs::create_dir_all(&control_dir).unwrap();

        // Two BF16 tensors of one shape with distinct payloads. Swapping their offsets keeps
        // the file length and the data start, so the old directory still parses the new bytes.
        let table: [u16; 8] = [0x3c00, 0xbc00, 0x3c80, 0xbc80, 0x3d00, 0xbd00, 0x3b80, 0xbb80];
        let payload = |stride: usize| -> Vec<u8> {
            (0..64 * 256).flat_map(|i| table[(i * stride + 1) % table.len()].to_le_bytes()).collect()
        };
        let embedding = payload(3);
        let query = payload(5);
        assert_ne!(embedding, query);
        let write_gguf = |swapped: bool, second_name: &str| -> Vec<u8> {
            let push_u32 = |out: &mut Vec<u8>, v: u32| out.extend_from_slice(&v.to_le_bytes());
            let push_u64 = |out: &mut Vec<u8>, v: u64| out.extend_from_slice(&v.to_le_bytes());
            let push_str = |out: &mut Vec<u8>, s: &str| {
                push_u64(out, s.len() as u64);
                out.extend_from_slice(s.as_bytes());
            };
            let mut bytes = b"GGUF".to_vec();
            push_u32(&mut bytes, 3);
            push_u64(&mut bytes, 2);
            push_u64(&mut bytes, 2);
            push_str(&mut bytes, "general.architecture");
            push_u32(&mut bytes, 8);
            push_str(&mut bytes, "qwen35");
            push_str(&mut bytes, "qwen35.block_count");
            push_u32(&mut bytes, 4);
            push_u32(&mut bytes, 4);
            let stride = embedding.len() as u64;
            let (embedding_at, query_at) = if swapped { (stride, 0) } else { (0, stride) };
            for (name, offset) in [("token_embd.weight", embedding_at), (second_name, query_at)] {
                push_str(&mut bytes, name);
                push_u32(&mut bytes, 2);
                push_u64(&mut bytes, 256);
                push_u64(&mut bytes, 64);
                push_u32(&mut bytes, 30);
                push_u64(&mut bytes, offset);
            }
            bytes.resize(bytes.len().next_multiple_of(32), 0);
            let (first, second) = if swapped { (&query, &embedding) } else { (&embedding, &query) };
            bytes.extend_from_slice(first);
            bytes.extend_from_slice(second);
            bytes
        };
        let gguf_path = dir.join("rewrite.gguf");
        let original = write_gguf(false, "blk.0.attn_q.weight");
        let rewritten = write_gguf(true, "blk.0.attn_q.weight");
        assert_eq!(original.len(), rewritten.len());
        assert_ne!(original, rewritten);
        fs::write(&gguf_path, &original).unwrap();

        let new_native = || -> NonNull<c_void> {
            let plan = [0u8; 4];
            let mut native = std::ptr::null_mut();
            native_call(|err, cap| unsafe {
                vf_text_model_new(plan.as_ptr(), plan.len(), 0, 0, false, 64, 4, 0, false, true, &mut native, err, cap)
            })
            .unwrap();
            NonNull::new(native).unwrap()
        };
        let make_shell = || TextModel {
            native: new_native(),
            routing: KernelRouting::from_env(),
            vocab_size: 256,
            max_context: 1024,
            spatial_merge_size: 2,
            kind: ModelKind::Qwen27,
            ple_tables: None,
            ple_table_meta: None,
            glm_embedding: None,
            text_embedding: None,
            deepseek_engram: None,
            stream_mode: StreamMode::Never,
            low_watermark_bytes: engram_stream::DEFAULT_LOW_WATERMARK_MIB << 20,
            ignore_live_host_pressure: false,
            has_standby_tables: false,
            resident_tables_evicted: Arc::new(AtomicBool::new(true)),
            loaded_weight_bytes: 0,
            streamed_table_bytes: 0,
            evicted_table_bytes: AtomicU64::new(0),
            last_memory_probe_ns: AtomicU64::new(0),
            last_kv_probe_bucket: AtomicU64::new(0),
            glm_prefill_width: None,
            streams: 1,
            mtp: false,
            policy_cap_bytes: None,
            source_weight_fingerprint: None,
            _allocator_lease: None,
            source: None,
            effective_weight_fingerprint: [0; 32],
            has_bos_sink_guard: false,
            defers_prefill: false,
        };
        // Each tensor of a converted cache by name, so the comparison ignores file order.
        let tensors = |path: &Path| -> BTreeMap<String, (serde_json::Value, Vec<u8>)> {
            let raw = fs::read(path).unwrap();
            let header_len = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
            let header: serde_json::Value = serde_json::from_slice(&raw[8..8 + header_len]).unwrap();
            let data = &raw[8 + header_len..];
            header
                .as_object()
                .unwrap()
                .iter()
                .filter(|(name, _)| name.as_str() != "__metadata__")
                .map(|(name, entry)| {
                    let span = entry["data_offsets"].as_array().unwrap();
                    let (start, end) = (span[0].as_u64().unwrap() as usize, span[1].as_u64().unwrap() as usize);
                    let layout = serde_json::json!([entry["dtype"], entry["shape"]]);
                    (name.clone(), (layout, data[start..end].to_vec()))
                })
                .collect()
        };
        // Converted caches and their temporary files, without the digest sidecar.
        let cache_files = || -> Vec<PathBuf> {
            fs::read_dir(&cache_dir)
                .map(|entries| {
                    entries
                        .map(|entry| entry.unwrap().path())
                        .filter(|path| path.extension().is_some_and(|ext| ext == "safetensors"))
                        .collect()
                })
                .unwrap_or_default()
        };

        // Parse the header, then rewrite the shard in place before the first load reads it.
        let stale = gguf::Checkpoint::open(&gguf_path).unwrap();
        {
            use std::os::unix::fs::FileExt;
            let file = fs::OpenOptions::new().write(true).open(&gguf_path).unwrap();
            file.write_all_at(&rewritten, 0).unwrap();
            file.sync_all().unwrap();
        }
        // The stale directory over the new bytes builds different tensors, so a published cache
        // from this load would hand the wrong weights to the next load.
        let stale_model = make_shell();
        stale.load_weights(stale_model.native.as_ptr(), false, false).unwrap();
        let stale_build = control_dir.join("stale.safetensors");
        gguf::save_cache(stale_model.native.as_ptr(), &stale_build, || Ok(())).unwrap();
        drop(stale_model);

        let source = PinnedSource::gguf(&gguf_path, Some(&stale)).unwrap();
        let err = make_shell()
            .finish_gguf_with_check(source, &stale, Some(&cache_dir), false)
            .err()
            .expect("a shard rewritten after its header was read must fail the load");
        assert!(err.to_string().contains("weights changed during load"), "{err}");
        assert_eq!(cache_files(), Vec::<PathBuf>::new(), "a failed load must leave no cache file");
        drop(stale);

        // A new load parses the current header, misses the cache and publishes current weights.
        let current = gguf::Checkpoint::open(&gguf_path).unwrap();
        let expected_model = make_shell();
        current.load_weights(expected_model.native.as_ptr(), false, false).unwrap();
        let expected_build = control_dir.join("expected.safetensors");
        gguf::save_cache(expected_model.native.as_ptr(), &expected_build, || Ok(())).unwrap();
        drop(expected_model);
        let expected = tensors(&expected_build);
        assert_ne!(tensors(&stale_build), expected, "the rewrite must change the converted tensors");

        let published = current.cache_path(&cache_dir, false).unwrap();
        let source = PinnedSource::gguf(&gguf_path, Some(&current)).unwrap();
        let loaded = make_shell()
            .finish_gguf_with_check(source, &current, Some(&cache_dir), false)
            .unwrap();
        drop(loaded);
        assert_eq!(cache_files(), vec![published.clone()]);
        assert_eq!(tensors(&published), expected);

        // The next load hits the published cache and keeps the current weights.
        let source = PinnedSource::gguf(&gguf_path, Some(&current)).unwrap();
        let tied = make_shell().finish_gguf_with_check(source, &current, Some(&cache_dir), false).unwrap();
        let head_layout = |model: &TextModel| {
            let mut head = None;
            assert!(model.visit_weight_layout(|name, encoding, _, bytes, _, _| {
                if name == "language_model.lm_head.weight" {
                    head = Some((encoding.to_owned(), bytes));
                }
            }));
            head.expect("the output projection is present")
        };
        let tied_stock = head_layout(&tied);
        assert_eq!(tied_stock.0, "BF16");
        tied.prepare_gguf_head(&current).unwrap();
        assert_eq!(head_layout(&tied), tied_stock, "cached tied head must stay BF16");
        assert_eq!(cache_files(), vec![published]);

        let untied_path = dir.join("untied.gguf");
        fs::write(&untied_path, write_gguf(false, "output.weight")).unwrap();
        let untied = gguf::Checkpoint::open(&untied_path).unwrap();
        let cache = untied.cache_path(&cache_dir, false).unwrap();
        for _ in 0..2 {
            let source = PinnedSource::gguf(&untied_path, Some(&untied)).unwrap();
            let model = make_shell().finish_gguf_with_check(source, &untied, Some(&cache_dir), false).unwrap();
            let stock = head_layout(&model);
            assert_eq!(stock, ("BF16".into(), query.len() as u64));
            model.prepare_gguf_head(&untied).unwrap();
            let packed = head_layout(&model);
            assert_eq!(packed.0, "PACKED_BF16");
            assert!(packed.1 < stock.1);
            assert_eq!(tensors(&cache)["language_model.lm_head.weight"].1, query);
        }
    }

    #[test]
    fn gguf_corrupt_cache_missing_norm_self_heals_and_rebuilds() {
        use std::io::Write;

        struct Cleanup(PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }

        let dir = std::env::temp_dir().join(format!(
            "vf-gguf-cache-heal-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let _cleanup = Cleanup(dir.clone());
        let cache_dir = dir.join("cache");
        fs::create_dir_all(&cache_dir).unwrap();
        let gguf_path = dir.join("glm.gguf");

        // Write a minimal valid glm5-next GGUF with MXFP4 token_embd (tied lm_head) and F32 output_norm.
        let vocab = 154_880usize;
        let hidden = 4096usize;
        let embd_bytes = (vocab * (hidden / 32)) * 17;
        let norm_bytes = hidden * 4;
        {
            let push_u32 = |out: &mut Vec<u8>, v: u32| out.extend_from_slice(&v.to_le_bytes());
            let push_u64 = |out: &mut Vec<u8>, v: u64| out.extend_from_slice(&v.to_le_bytes());
            let push_str = |out: &mut Vec<u8>, s: &str| {
                push_u64(out, s.len() as u64);
                out.extend_from_slice(s.as_bytes());
            };
            let mut hdr = b"GGUF".to_vec();
            push_u32(&mut hdr, 3);
            push_u64(&mut hdr, 2);
            push_u64(&mut hdr, 2);
            push_str(&mut hdr, "general.architecture");
            push_u32(&mut hdr, 8);
            push_str(&mut hdr, "glm5-next");
            push_str(&mut hdr, "glm5-next.block_count");
            push_u32(&mut hdr, 4);
            push_u32(&mut hdr, 1);

            let embd_aligned = embd_bytes.next_multiple_of(32);
            push_str(&mut hdr, "token_embd.weight");
            push_u32(&mut hdr, 2);
            push_u64(&mut hdr, hidden as u64);
            push_u64(&mut hdr, vocab as u64);
            push_u32(&mut hdr, 39); // MXFP4
            push_u64(&mut hdr, 0);

            push_str(&mut hdr, "output_norm.weight");
            push_u32(&mut hdr, 1);
            push_u64(&mut hdr, hidden as u64);
            push_u32(&mut hdr, 0); // F32
            push_u64(&mut hdr, embd_aligned as u64);

            hdr.resize(hdr.len().next_multiple_of(32), 0);
            let mut file = fs::File::create(&gguf_path).unwrap();
            file.write_all(&hdr).unwrap();
            let mut mxfp4_block = vec![0u8; 17];
            mxfp4_block[0] = 127;
            let row = mxfp4_block.repeat(hidden / 32);
            for _ in 0..vocab {
                file.write_all(&row).unwrap();
            }
            let pad = embd_aligned - embd_bytes;
            if pad > 0 {
                file.write_all(&vec![0u8; pad]).unwrap();
            }
            let norm = vec![0u8; norm_bytes];
            file.write_all(&norm).unwrap();
            file.sync_all().unwrap();
        }

        let new_glm_shell = || -> TextModel {
            let mut native = std::ptr::null_mut();
            native_call(|err, cap| unsafe { vf_glm_model_new(64, 4, 0, &mut native, err, cap) })
                .unwrap();
            TextModel {
                native: NonNull::new(native).unwrap(),
                routing: KernelRouting::from_env(),
                vocab_size: vocab,
                max_context: 1024,
                spatial_merge_size: 2,
                kind: ModelKind::Glm53,
                ple_tables: None,
                ple_table_meta: None,
                glm_embedding: None,
            text_embedding: None,
                deepseek_engram: None,
                stream_mode: StreamMode::Never,
                low_watermark_bytes: engram_stream::DEFAULT_LOW_WATERMARK_MIB << 20,
                ignore_live_host_pressure: false,
                has_standby_tables: false,
                resident_tables_evicted: Arc::new(AtomicBool::new(true)),
                loaded_weight_bytes: 0,
                streamed_table_bytes: 0,
                evicted_table_bytes: AtomicU64::new(0),
                last_memory_probe_ns: AtomicU64::new(0),
                last_kv_probe_bucket: AtomicU64::new(0),
                glm_prefill_width: None,
                streams: 1,
                mtp: false,
                policy_cap_bytes: None,
                source_weight_fingerprint: None,
                _allocator_lease: None,
                source: None,
                effective_weight_fingerprint: [0; 32],
            has_bos_sink_guard: false,
            defers_prefill: false,
            }
        };

        let cp = gguf::Checkpoint::open(&gguf_path).unwrap();
        let published = cp.cache_path(&cache_dir, false).unwrap();

        // Seed a structurally valid safetensors cache that lacks the required non-quantized norm.
        {
            let w_bytes = vocab * (hidden / 8) * 4;
            let s_bytes = vocab * (hidden / 32);
            let header = serde_json::json!({
                "__metadata__": {
                    "vesperforge_affine": "",
                    "vesperforge_mxfp4": "model.language_model.embed_tokens\nlm_head\n",
                },
                "model.language_model.embed_tokens.weight": {
                    "dtype": "U32", "shape": [vocab, hidden / 8], "data_offsets": [0, w_bytes],
                },
                "model.language_model.embed_tokens.scales": {
                    "dtype": "U8", "shape": [vocab, hidden / 32], "data_offsets": [w_bytes, w_bytes + s_bytes],
                },
                "lm_head.weight": {
                    "dtype": "U32", "shape": [vocab, hidden / 8], "data_offsets": [0, w_bytes],
                },
                "lm_head.scales": {
                    "dtype": "U8", "shape": [vocab, hidden / 32], "data_offsets": [w_bytes, w_bytes + s_bytes],
                },
            });
            let hdr_bytes = serde_json::to_vec(&header).unwrap();
            let mut file = fs::File::create(&published).unwrap();
            file.write_all(&(hdr_bytes.len() as u64).to_le_bytes()).unwrap();
            file.write_all(&hdr_bytes).unwrap();
            let zeros = vec![0u8; 4 << 20];
            let mut left = w_bytes + s_bytes;
            while left > 0 {
                let n = left.min(zeros.len());
                file.write_all(&zeros[..n]).unwrap();
                left -= n;
            }
            file.sync_all().unwrap();
        }

        // First load hits the corrupt cache, fails vf_text_model_check, clears weights, removes the
        // corrupt cache, rebuilds from source GGUF, and writes a complete valid cache.
        let source = PinnedSource::gguf(&gguf_path, Some(&cp)).unwrap();
        let healed = new_glm_shell()
            .finish_gguf_with_check(source, &cp, Some(&cache_dir), true)
            .unwrap();
        drop(healed);
        assert!(published.is_file(), "rebuilt cache must be written after self-healing");

        let rebuilt_raw = fs::File::open(&published).unwrap();
        let rebuilt_hdr = crate::moss_lora::SafetensorsHeader::read_from_fd(&rebuilt_raw, &published).unwrap();
        assert!(rebuilt_hdr.tensors.contains_key("model.language_model.norm.weight"));
        assert!(rebuilt_hdr.tensors.contains_key("model.language_model.embed_tokens.weight"));
        assert!(rebuilt_hdr.tensors.contains_key("lm_head.weight"));

        // Second load hits the repaired cache directly and passes vf_text_model_check.
        let source = PinnedSource::gguf(&gguf_path, Some(&cp)).unwrap();
        let reloaded = new_glm_shell()
            .finish_gguf_with_check(source, &cp, Some(&cache_dir), true)
            .unwrap();
        drop(reloaded);
    }

    #[cfg(unix)]
    #[test]
    fn gguf_non_corrupt_cache_error_preserves_cache_file() {
        use std::os::unix::fs::PermissionsExt;

        struct Cleanup(PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                if let Ok(entries) = fs::read_dir(&self.0) {
                    for entry in entries.flatten() {
                        let _ = fs::set_permissions(entry.path(), fs::Permissions::from_mode(0o644));
                    }
                }
                let _ = fs::remove_dir_all(&self.0);
            }
        }

        let dir = std::env::temp_dir().join(format!(
            "vf-gguf-cache-perm-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let _cleanup = Cleanup(dir.clone());
        let cache_dir = dir.join("cache");
        fs::create_dir_all(&cache_dir).unwrap();
        let gguf_path = dir.join("tiny.gguf");

        let push_u32 = |out: &mut Vec<u8>, v: u32| out.extend_from_slice(&v.to_le_bytes());
        let push_u64 = |out: &mut Vec<u8>, v: u64| out.extend_from_slice(&v.to_le_bytes());
        let push_str = |out: &mut Vec<u8>, s: &str| {
            push_u64(out, s.len() as u64);
            out.extend_from_slice(s.as_bytes());
        };
        let payload = vec![0u8; 64 * 256 * 2];
        let mut bytes = b"GGUF".to_vec();
        push_u32(&mut bytes, 3);
        push_u64(&mut bytes, 1);
        push_u64(&mut bytes, 2);
        push_str(&mut bytes, "general.architecture");
        push_u32(&mut bytes, 8);
        push_str(&mut bytes, "qwen35");
        push_str(&mut bytes, "qwen35.block_count");
        push_u32(&mut bytes, 4);
        push_u32(&mut bytes, 4);
        push_str(&mut bytes, "token_embd.weight");
        push_u32(&mut bytes, 2);
        push_u64(&mut bytes, 256);
        push_u64(&mut bytes, 64);
        push_u32(&mut bytes, 30);
        push_u64(&mut bytes, 0);
        bytes.resize(bytes.len().next_multiple_of(32), 0);
        bytes.extend_from_slice(&payload);
        fs::write(&gguf_path, bytes).unwrap();

        let make_shell = || -> TextModel {
            let plan = [0u8; 4];
            let mut native = std::ptr::null_mut();
            native_call(|err, cap| unsafe {
                vf_text_model_new(plan.as_ptr(), plan.len(), 0, 0, false, 64, 4, 0, false, true, &mut native, err, cap)
            })
            .unwrap();
            TextModel {
                native: NonNull::new(native).unwrap(),
                routing: KernelRouting::from_env(),
                vocab_size: 256,
                max_context: 1024,
                spatial_merge_size: 2,
                kind: ModelKind::Qwen27,
                ple_tables: None,
                ple_table_meta: None,
                glm_embedding: None,
            text_embedding: None,
                deepseek_engram: None,
                stream_mode: StreamMode::Never,
                low_watermark_bytes: engram_stream::DEFAULT_LOW_WATERMARK_MIB << 20,
                ignore_live_host_pressure: false,
                has_standby_tables: false,
                resident_tables_evicted: Arc::new(AtomicBool::new(true)),
                loaded_weight_bytes: 0,
                streamed_table_bytes: 0,
                evicted_table_bytes: AtomicU64::new(0),
                last_memory_probe_ns: AtomicU64::new(0),
                last_kv_probe_bucket: AtomicU64::new(0),
                glm_prefill_width: None,
                streams: 1,
                mtp: false,
                policy_cap_bytes: None,
                source_weight_fingerprint: None,
                _allocator_lease: None,
                source: None,
                effective_weight_fingerprint: [0; 32],
            has_bos_sink_guard: false,
            defers_prefill: false,
            }
        };

        let cp = gguf::Checkpoint::open(&gguf_path).unwrap();
        let published = cp.cache_path(&cache_dir, false).unwrap();
        let source = PinnedSource::gguf(&gguf_path, Some(&cp)).unwrap();
        drop(
            make_shell()
                .finish_gguf_with_check(source, &cp, Some(&cache_dir), false)
                .unwrap(),
        );
        assert!(published.is_file());

        if unsafe { libc::geteuid() } != 0 {
            fs::set_permissions(&published, fs::Permissions::from_mode(0o000)).unwrap();
            let source = PinnedSource::gguf(&gguf_path, Some(&cp)).unwrap();
            let err = make_shell()
                .finish_gguf_with_check(source, &cp, Some(&cache_dir), false)
                .err()
                .expect("unreadable cache must propagate transient error without deleting cache");
            assert!(err.to_string().contains("failed to open GGUF weight cache"), "{err}");
            assert!(published.is_file(), "non-corrupt cache error must not delete cache file");
            fs::set_permissions(&published, fs::Permissions::from_mode(0o644)).unwrap();
        }

        // Truncating the cache triggers CacheLoadError::Corrupt, deletes it, and rebuilds cleanly.
        fs::write(&published, b"corrupt").unwrap();
        let source = PinnedSource::gguf(&gguf_path, Some(&cp)).unwrap();
        drop(
            make_shell()
                .finish_gguf_with_check(source, &cp, Some(&cache_dir), false)
                .unwrap(),
        );
        assert!(published.is_file());
        assert!(fs::metadata(&published).unwrap().len() > 16);
    }

    /// One shard of a rotated bank (2 experts, 4 rows, 256 input columns in one block), the
    /// unrotated MTP bank and the index of both.
    fn write_rotated_shard(dir: &Path, signs: &[f32]) -> PathBuf {
        use std::io::Write;
        let gate = "language_model.model.layers.0.mlp.switch_mlp.gate_proj";
        let mtp = "mtp.layers.0.mlp.switch_mlp.gate_proj";
        let sign_bytes: Vec<u8> = signs
            .iter()
            .flat_map(|&value| (if value == 1.0 { 0x3c00u16 } else if value == -1.0 { 0xbc00 } else { 0 }).to_le_bytes())
            .collect();
        let tensors: Vec<(String, &str, Vec<usize>, Vec<u8>)> = vec![
            (format!("{gate}.weight"), "U32", vec![2, 4, 32], vec![0x11; 2 * 4 * 32 * 4]),
            (format!("{gate}.oqh_scales"), "F16", vec![2, 4, 2], vec![0x22; 2 * 4 * 2 * 2]),
            (format!("{gate}.oqh_biases"), "F16", vec![2, 4, 2], vec![0x33; 2 * 4 * 2 * 2]),
            (format!("{gate}.oqh_signs"), "F16", vec![1, 256], sign_bytes),
            (format!("{mtp}.weight"), "U32", vec![2, 4, 32], vec![0x44; 2 * 4 * 32 * 4]),
            (format!("{mtp}.scales"), "F16", vec![2, 4, 4], vec![0x55; 2 * 4 * 4 * 2]),
            (format!("{mtp}.biases"), "F16", vec![2, 4, 4], vec![0x66; 2 * 4 * 4 * 2]),
            ("language_model.lm_head".to_owned(), "F16", vec![2], vec![0x77; 4]),
            ("language_model.lm_head.weight".to_owned(), "F16", vec![2, 2], vec![0x77; 8]),
        ];
        let mut header = serde_json::Map::new();
        let mut cursor = 0usize;
        for (name, dtype, shape, bytes) in &tensors {
            header.insert(
                name.clone(),
                serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [cursor, cursor + bytes.len()]}),
            );
            cursor += bytes.len();
        }
        let header = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let path = dir.join("model-00001-of-00001.safetensors");
        let mut file = fs::File::create(&path).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        file.write_all(&header).unwrap();
        for (_, _, _, bytes) in &tensors {
            file.write_all(bytes).unwrap();
        }
        path
    }

    #[test]
    fn take_oqh_masks_reads_signs_and_loads_rotated_groups_under_model_names() {
        let dir = std::env::temp_dir().join(format!("vf-oqh-load-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let gate = "language_model.model.layers.0.mlp.switch_mlp.gate_proj";
        let raw = serde_json::json!({
            "quantization": {"group_size": 64, "bits": 4},
            "omlx_oqh": {"version": 1, "tensors": {gate: {"bits": 4, "block": 256, "group_size": 128}}},
        });
        let quant = Quantization::from_config(&raw).unwrap();
        let signs: Vec<f32> = (0..256).map(|c| if c % 3 == 0 { -1.0 } else { 1.0 }).collect();
        let path = write_rotated_shard(&dir, &signs);
        let names = |path: &Path| {
            let file = PinnedShard::open(path).unwrap();
            let header = crate::moss_lora::SafetensorsHeader::read_from_fd(&file.file, path).unwrap();
            header.tensors.keys().cloned().collect::<Vec<_>>()
        };
        let accepts = |_: &str| true;
        let mut shards = vec![(path.clone(), names(&path))];
        let masks = take_oqh_masks(&quant, &mut shards, &accepts, &[], |path: &Path| PinnedShard::open(path)).unwrap();
        assert_eq!(masks.len(), 1);
        assert_eq!((masks[0].prefix.as_str(), masks[0].block, masks[0].cols), (gate, 256, 256));
        for column in 0..256 {
            let minus = masks[0].words[column / 32] >> (column % 32) & 1 == 1;
            assert_eq!(minus, column % 3 == 0, "column {column}");
        }
        assert!(shards[0].1.iter().all(|name| !name.ends_with(".oqh_signs")));
        let loaded = loaded_names(shards[0].1.iter());
        for name in [".weight", ".scales", ".biases"] {
            assert!(loaded.contains(&format!("{gate}{name}")), "{name}");
        }
        assert!(loaded.contains(&"mtp.layers.0.mlp.switch_mlp.gate_proj.scales".to_owned()));
        let layouts = quant.packed_layouts(loaded.iter().map(String::as_str)).unwrap();
        assert_eq!(layouts[gate], QuantSpec::affine(128, 4));
        assert_eq!(layouts["mtp.layers.0.mlp.switch_mlp.gate_proj"], QuantSpec::affine(64, 4));

        // A sign that is not +1 or -1 stops the load.
        let mut broken = signs.clone();
        broken[100] = 0.0;
        let path = write_rotated_shard(&dir, &broken);
        let mut shards = vec![(path.clone(), names(&path))];
        assert!(take_oqh_masks(&quant, &mut shards, &accepts, &[], |path: &Path| PinnedShard::open(path)).is_err());
        // Without "omlx_oqh" the rotation tensors stop the load.
        let plain = Quantization::from_config(&serde_json::json!({"quantization": {"group_size": 64, "bits": 4}})).unwrap();
        let mut shards = vec![(path.clone(), names(&path))];
        assert!(take_oqh_masks(&plain, &mut shards, &accepts, &[], |path: &Path| PinnedShard::open(path)).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    /// Write one SafeTensors shard holding `tensors` (name, dtype, shape, bytes).
    fn write_named_shard(path: &Path, tensors: &[(String, &str, Vec<usize>, Vec<u8>)]) {
        use std::io::Write;
        let mut header = serde_json::Map::new();
        let mut cursor = 0usize;
        for (name, dtype, shape, bytes) in tensors {
            header.insert(
                name.clone(),
                serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [cursor, cursor + bytes.len()]}),
            );
            cursor += bytes.len();
        }
        let header = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut file = fs::File::create(path).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        file.write_all(&header).unwrap();
        for (_, _, _, bytes) in tensors {
            file.write_all(bytes).unwrap();
        }
    }

    #[test]
    fn glm_mlx_vlm_layout_resolves_layouts_and_rotations_under_stored_names() {
        let dir = std::env::temp_dir().join(format!("vf-glm-vlm-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let attn = "language_model.model.layers.0.self_attn";
        let gate = "language_model.model.layers.3.mlp.switch_mlp.gate_proj";
        let nextn = "language_model.mtp.0.block.mlp.switch_mlp.gate_proj";
        let signs: Vec<u8> = (0..256).flat_map(|c: u16| (if c % 5 == 0 { 0xbc00u16 } else { 0x3c00 }).to_le_bytes()).collect();
        let packed = |prefix: &str, scale: &str| -> Vec<(String, &'static str, Vec<usize>, Vec<u8>)> {
            vec![
                (format!("{prefix}.weight"), "U32", vec![4, 32], vec![0x11; 4 * 32 * 4]),
                (format!("{prefix}.{scale}scales"), "BF16", vec![4, 4], vec![0x22; 4 * 4 * 2]),
                (format!("{prefix}.{scale}biases"), "BF16", vec![4, 4], vec![0x33; 4 * 4 * 2]),
            ]
        };
        let rotated = |prefix: &str| -> Vec<(String, &'static str, Vec<usize>, Vec<u8>)> {
            vec![
                (format!("{prefix}.weight"), "U32", vec![2, 4, 32], vec![0x44; 2 * 4 * 32 * 4]),
                (format!("{prefix}.oqh_scales"), "BF16", vec![2, 4, 2], vec![0x55; 2 * 4 * 2 * 2]),
                (format!("{prefix}.oqh_biases"), "BF16", vec![2, 4, 2], vec![0x66; 2 * 4 * 2 * 2]),
                (format!("{prefix}.oqh_signs"), "F16", vec![1, 256], signs.clone()),
            ]
        };
        let mut tensors = Vec::new();
        tensors.extend(packed(&format!("{attn}.forget_gate.f_a_proj"), ""));
        tensors.extend(packed(&format!("{attn}.q_proj"), ""));
        tensors.extend(rotated(gate));
        tensors.extend(rotated(nextn));
        tensors.push(("language_model.mtp.0.eh_proj.weight".into(), "BF16", vec![2, 2], vec![0x77; 8]));
        tensors.push(("vision_model.blocks.0.attn.qkv.weight".into(), "BF16", vec![2, 2], vec![0x78; 8]));
        tensors.push(("language_model.lm_head.weight".into(), "BF16", vec![2, 2], vec![0x79; 8]));
        let path = dir.join("model-00001-of-00001.safetensors");
        write_named_shard(&path, &tensors);
        let spec = serde_json::json!({"bits": 4, "block": 256, "group_size": 128});
        // The 8-bit entry names the forget gate module, as mlx-vlm stores it. Renaming that
        // entry to the model name would widen it to every self_attn projection.
        let quant = Quantization::from_config(&serde_json::json!({
            "quantization": {"group_size": 64, "bits": 4,
                             (format!("{attn}.forget_gate")): {"group_size": 64, "bits": 8}},
            "omlx_oqh": {"version": 1, "tensors": {gate: spec, nextn: spec}},
        }))
        .unwrap();
        let all: Vec<String> = tensors.iter().map(|(name, ..)| name.clone()).collect();
        crate::glm53::check_names(all.iter().map(String::as_str), |name| {
            oqh::model_name(name).unwrap_or_else(|| name.to_owned())
        })
        .unwrap();
        let heads = &crate::glm53::NEXTN_PREFIXES;
        for (mtp, expected) in [(false, 1), (true, 2)] {
            let accepts = |name: &str| crate::glm53::text_tensor_with_mtp(name, mtp);
            let mut shards = vec![(path.clone(), all.iter().filter(|name| accepts(name)).cloned().collect::<Vec<_>>())];
            assert!(shards[0].1.iter().all(|name| !name.starts_with("vision_model.")));
            assert_eq!(shards[0].1.contains(&"language_model.mtp.0.eh_proj.weight".to_owned()), mtp);
            let masks = take_oqh_masks(&quant, &mut shards, &accepts, heads, |path: &Path| PinnedShard::open(path)).unwrap();
            assert_eq!(masks.len(), expected, "mtp={mtp}");
            assert_eq!(masks[0].prefix, gate);
            assert_eq!(crate::glm53::model_name(&masks[0].prefix).as_deref(),
                       Some("model.language_model.layers.3.mlp.switch_mlp.gate_proj"));
            if mtp {
                assert_eq!(crate::glm53::model_name(&masks[1].prefix).as_deref(),
                           Some("model.language_model.layers.45.mlp.switch_mlp.gate_proj"));
            }
            // The fingerprint reads the stored names of the config and the masks.
            let base = [7u8; 32];
            let fingerprint = oqh::fingerprint(base, quant.oqh.as_ref().unwrap(), &masks);
            assert_ne!(fingerprint, base);
            assert_eq!(fingerprint, oqh::fingerprint(base, quant.oqh.as_ref().unwrap(), &masks));
            let layouts = quant.packed_layouts(loaded_names(shards[0].1.iter()).iter().map(String::as_str)).unwrap();
            let layouts = model_layouts(layouts, true).unwrap();
            let layer0 = "model.language_model.layers.0.self_attn";
            assert_eq!(layouts[&format!("{layer0}.f_a_proj")], QuantSpec::affine(64, 8));
            assert_eq!(layouts[&format!("{layer0}.q_proj")], QuantSpec::affine(64, 4));
            assert_eq!(layouts["model.language_model.layers.3.mlp.switch_mlp.gate_proj"], QuantSpec::affine(128, 4));
            assert!(layouts.keys().all(|key| key.starts_with("model.language_model.layers.")));
            // The loaded bytes count every accepted tensor, under the stored names.
            let expected_bytes: usize = tensors.iter()
                .filter(|(name, ..)| accepts(name) && !name.ends_with(".oqh_signs"))
                .map(|(_, _, _, bytes)| bytes.len())
                .sum();
            let bytes = accepted_checkpoint_bytes(&shards, |path: &Path| PinnedShard::open(path), &mut 0).unwrap();
            assert_eq!(bytes, expected_bytes as u64, "mtp={mtp}");
        }
        // Two stored modules that load under one name stop the load.
        let mut twin = BTreeMap::new();
        twin.insert(format!("{attn}.forget_gate.f_a_proj"), QuantSpec::affine(64, 8));
        twin.insert(format!("{attn}.f_a_proj"), QuantSpec::affine(64, 8));
        assert!(model_layouts(twin, true).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn single_shard_rotated_checkpoint_names_every_loaded_tensor_and_drops_the_signs() {
        let dir = std::env::temp_dir().join(format!("vf-oqh-single-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let gate = "language_model.model.layers.0.mlp.switch_mlp.gate_proj";
        let raw = serde_json::json!({
            "quantization": {"group_size": 64, "bits": 4},
            "omlx_oqh": {"version": 1, "tensors": {gate: {"bits": 4, "block": 256, "group_size": 128}}},
        });
        let quant = Quantization::from_config(&raw).unwrap();
        let signs: Vec<f32> = (0..256).map(|c| if c % 5 == 1 { -1.0 } else { 1.0 }).collect();
        let path = write_rotated_shard(&dir, &signs);
        let file = PinnedShard::open(&path).unwrap();
        let header = crate::moss_lora::SafetensorsHeader::read_from_fd(&file.file, &path).unwrap();
        let accepts = non_glm_accepts(false);
        let names = single_shard_names(header.tensors.keys(), &accepts);
        assert!(!names.iter().any(|name| name == "language_model.lm_head"));
        assert!(names.iter().any(|name| name == "language_model.lm_head.weight"));
        assert!(!names.iter().any(|name| name.starts_with("mtp.")), "the MTP head does not load");
        let mut rotated = vec![(path.clone(), names)];
        let masks = take_oqh_masks(&quant, &mut rotated, &accepts, &[], |path: &Path| PinnedShard::open(path)).unwrap();
        assert_eq!(masks.len(), 1);
        assert_eq!(masks[0].words[0] & 0b111_1111, 0b100_0010);
        let loaded = loaded_names(rotated[0].1.iter());
        let mut expected: Vec<String> =
            [".weight", ".scales", ".biases"].iter().map(|suffix| format!("{gate}{suffix}")).collect();
        expected.push("language_model.lm_head.weight".into());
        expected.sort();
        let mut loaded_sorted = loaded.clone();
        loaded_sorted.sort();
        assert_eq!(loaded_sorted, expected);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn model_load_plain_resolves_explicit_false_want_mtp_for_deepseek41() {
        use crate::load_policy::{EnvKnobs, ModelLoad, deepseek41_want_dspark};

        let (plain_mtp, plain_auto) = TextModel::served_policy_flags(ModelLoad::Plain);
        let plain_want = TextModel::checkpoint_want_mtp(plain_mtp, plain_auto);
        assert_eq!(plain_want, Some(false));
        assert!(!deepseek41_want_dspark(plain_want, 1, false, &EnvKnobs::default()));

        let (auto_mtp, auto_flags) =
            TextModel::served_policy_flags(ModelLoad::AutoMtp { dense: true, flash: false });
        let auto_want = TextModel::checkpoint_want_mtp(auto_mtp, auto_flags);
        assert_eq!(auto_want, None);
        assert!(deepseek41_want_dspark(auto_want, 1, false, &EnvKnobs::default()));

        let (explicit_mtp, explicit_auto) = TextModel::served_policy_flags(ModelLoad::Mtp);
        let explicit_want = TextModel::checkpoint_want_mtp(explicit_mtp, explicit_auto);
        assert_eq!(explicit_want, Some(true));
        assert!(deepseek41_want_dspark(explicit_want, 4, false, &EnvKnobs::default()));
    }

    #[test]
    fn multimodal_chunked_prefill_matches_oneshot_zero_ulp() {
        use crate::text_engine::{Device, MediaAttachment, ModelDevice, Readout, SessionOpen};
        use crate::vision::{DecodedImageInput, VisionEncoder, VisionSpec};
        use std::io::Write;
        use std::os::fd::AsRawFd;

        struct TempDir(PathBuf);
        impl Drop for TempDir {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }

        fn f32_to_bf16(v: f32) -> u16 {
            (v.to_bits() >> 16) as u16
        }

        fn write_streamed_safetensors(
            path: &Path,
            specs: &[(String, &str, Vec<usize>, u64)],
            mut fill: impl FnMut(usize, &mut dyn Write),
        ) {
            let mut header = serde_json::Map::new();
            let mut offset = 0u64;
            for (name, dtype, shape, nbytes) in specs {
                let end = offset + *nbytes;
                header.insert(
                    name.clone(),
                    serde_json::json!({
                        "dtype": dtype,
                        "shape": shape,
                        "data_offsets": [offset, end],
                    }),
                );
                offset = end;
            }
            let mut header_bytes = serde_json::Value::Object(header).to_string().into_bytes();
            while header_bytes.len() % 8 != 0 {
                header_bytes.push(b' ');
            }
            let mut out = std::io::BufWriter::with_capacity(1 << 20, fs::File::create(path).unwrap());
            out.write_all(&(header_bytes.len() as u64).to_le_bytes()).unwrap();
            out.write_all(&header_bytes).unwrap();
            for (idx, _) in specs.iter().enumerate() {
                fill(idx, &mut out);
            }
            out.flush().unwrap();
        }

        fn write_bf16_pattern(out: &mut dyn Write, elems: usize, scale: f32, mut seed: u32) {
            let period = elems.min(4096);
            let mut pat = Vec::with_capacity(period * 2);
            for _ in 0..period {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let u = ((seed >> 8) & 0xFFFF) as f32 / 32768.0 - 1.0;
                pat.extend_from_slice(&f32_to_bf16(u * scale).to_le_bytes());
            }
            let mut left = elems;
            while left > 0 {
                let take = left.min(period);
                out.write_all(&pat[..take * 2]).unwrap();
                left -= take;
            }
        }

        fn write_u32_pattern(out: &mut dyn Write, elems: usize, mut seed: u32) {
            let period = elems.min(4096);
            let mut pat = Vec::with_capacity(period * 4);
            for _ in 0..period {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                pat.extend_from_slice(&seed.to_le_bytes());
            }
            let mut left = elems;
            while left > 0 {
                let take = left.min(period);
                out.write_all(&pat[..take * 4]).unwrap();
                left -= take;
            }
        }

        let root_path = std::env::temp_dir().join(format!(
            "vf-multimodal-chunk-parity-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root_path);
        fs::create_dir_all(&root_path).unwrap();
        let _dir_guard = TempDir(root_path.clone());
        let root = root_path.as_path();

        // 1. Write synthetic QwenVision checkpoint (out_hidden_size = 5120).
        fs::write(
            root.join("config.json"),
            serde_json::json!({
                "model_type": "qwen3_5",
                "image_token_id": 248056,
                "video_token_id": 248057,
                "vision_start_token_id": 248053,
                "vision_end_token_id": 248054,
                "vision_config": {
                    "depth": 27,
                    "hidden_size": 1152,
                    "intermediate_size": 4304,
                    "num_heads": 16,
                    "out_hidden_size": 5120,
                    "patch_size": 16,
                    "spatial_merge_size": 2,
                    "temporal_patch_size": 2
                }
            })
            .to_string(),
        )
        .unwrap();
        fs::write(
            root.join("preprocessor_config.json"),
            serde_json::json!({
                "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5],
                "patch_size": 16,
                "merge_size": 2,
                "temporal_patch_size": 2,
                "size": {
                    "shortest_edge": 65536,
                    "longest_edge": 16777216
                }
            })
            .to_string(),
        )
        .unwrap();

        let hidden = 1152usize;
        let inter = 4304usize;
        let merged = hidden * 4;
        let out_hidden = 5120usize;
        let mut vision_specs: Vec<(String, &str, Vec<usize>, u64)> = Vec::new();
        let mut vision_scales: Vec<f32> = Vec::new();
        let mut push_vis = |name: String, shape: Vec<usize>, scale: f32| {
            let elems: usize = shape.iter().product();
            vision_specs.push((format!("model.visual.{name}"), "BF16", shape, (elems * 2) as u64));
            vision_scales.push(scale);
        };
        push_vis("patch_embed.proj.weight".into(), vec![hidden, 2, 16, 16, 3], 0.02);
        push_vis("patch_embed.proj.bias".into(), vec![hidden], 0.01);
        push_vis("pos_embed.weight".into(), vec![48 * 48, hidden], 0.02);
        for i in 0..27 {
            let p = format!("blocks.{i}");
            push_vis(format!("{p}.norm1.weight"), vec![hidden], 1.0);
            push_vis(format!("{p}.norm1.bias"), vec![hidden], 0.01);
            push_vis(format!("{p}.norm2.weight"), vec![hidden], 1.0);
            push_vis(format!("{p}.norm2.bias"), vec![hidden], 0.01);
            push_vis(format!("{p}.attn.qkv.weight"), vec![hidden * 3, hidden], 0.015);
            push_vis(format!("{p}.attn.qkv.bias"), vec![hidden * 3], 0.01);
            push_vis(format!("{p}.attn.proj.weight"), vec![hidden, hidden], 0.015);
            push_vis(format!("{p}.attn.proj.bias"), vec![hidden], 0.01);
            push_vis(format!("{p}.mlp.linear_fc1.weight"), vec![inter, hidden], 0.015);
            push_vis(format!("{p}.mlp.linear_fc1.bias"), vec![inter], 0.01);
            push_vis(format!("{p}.mlp.linear_fc2.weight"), vec![hidden, inter], 0.015);
            push_vis(format!("{p}.mlp.linear_fc2.bias"), vec![hidden], 0.01);
        }
        push_vis("merger.norm.weight".into(), vec![hidden], 1.0);
        push_vis("merger.norm.bias".into(), vec![hidden], 0.01);
        push_vis("merger.linear_fc1.weight".into(), vec![merged, merged], 0.015);
        push_vis("merger.linear_fc1.bias".into(), vec![merged], 0.01);
        push_vis("merger.linear_fc2.weight".into(), vec![out_hidden, merged], 0.015);
        push_vis("merger.linear_fc2.bias".into(), vec![out_hidden], 0.01);

        let vision_shard = root.join("vision.safetensors");
        write_streamed_safetensors(&vision_shard, &vision_specs, |idx, out| {
            let elems: usize = vision_specs[idx].2.iter().product();
            write_bf16_pattern(out, elems, vision_scales[idx], 7001u32 + idx as u32);
        });

        let spec = VisionSpec::load(root).unwrap();
        let vision = VisionEncoder::from_spec(&spec).unwrap();

        // 2. Write minimal 1-layer 4-bit Dense27B text shard (embed_tokens reused as lm_head).
        let vocab = 248_320usize;
        let width = 5120usize;
        let mlp_inter = 17_408usize;
        let mut text_specs: Vec<(String, &str, Vec<usize>, u64)> = Vec::new();
        enum FillKind {
            Bf16(f32),
            U32,
        }
        let mut text_fills: Vec<FillKind> = Vec::new();
        {
            let mut push_bf16 = |name: &str, shape: Vec<usize>, scale: f32| {
                let elems: usize = shape.iter().product();
                text_specs.push((name.to_owned(), "BF16", shape, (elems * 2) as u64));
                text_fills.push(FillKind::Bf16(scale));
            };
            push_bf16("language_model.model.norm.weight", vec![width], 1.0);
            push_bf16("language_model.model.layers.0.input_layernorm.weight", vec![width], 1.0);
            push_bf16("language_model.model.layers.0.post_attention_layernorm.weight", vec![width], 1.0);
            push_bf16("language_model.model.layers.0.self_attn.q_norm.weight", vec![256], 1.0);
            push_bf16("language_model.model.layers.0.self_attn.k_norm.weight", vec![256], 1.0);
        }
        {
            let mut push_q4 = |prefix: &str, out_dim: usize, in_dim: usize| {
                let w_shape = vec![out_dim, in_dim / 8];
                let s_shape = vec![out_dim, in_dim / 64];
                let w_elems: usize = w_shape.iter().product();
                let s_elems: usize = s_shape.iter().product();
                text_specs.push((format!("{prefix}.weight"), "U32", w_shape, (w_elems * 4) as u64));
                text_fills.push(FillKind::U32);
                text_specs.push((format!("{prefix}.scales"), "BF16", s_shape.clone(), (s_elems * 2) as u64));
                text_fills.push(FillKind::Bf16(0.004));
                text_specs.push((format!("{prefix}.biases"), "BF16", s_shape, (s_elems * 2) as u64));
                text_fills.push(FillKind::Bf16(0.002));
            };
            push_q4("language_model.model.embed_tokens", vocab, width);
            push_q4("language_model.model.layers.0.self_attn.q_proj", 24 * 256 * 2, width);
            push_q4("language_model.model.layers.0.self_attn.k_proj", 4 * 256, width);
            push_q4("language_model.model.layers.0.self_attn.v_proj", 4 * 256, width);
            push_q4("language_model.model.layers.0.self_attn.o_proj", width, 24 * 256);
            push_q4("language_model.model.layers.0.mlp.gate_proj", mlp_inter, width);
            push_q4("language_model.model.layers.0.mlp.up_proj", mlp_inter, width);
            push_q4("language_model.model.layers.0.mlp.down_proj", width, mlp_inter);
        }

        let text_shard = root.join("text.safetensors");
        write_streamed_safetensors(&text_shard, &text_specs, |idx, out| {
            let elems: usize = text_specs[idx].2.iter().product();
            match text_fills[idx] {
                FillKind::Bf16(scale) => write_bf16_pattern(out, elems, scale, 9001u32 + idx as u32),
                FillKind::U32 => write_u32_pattern(out, elems, 9001u32 + idx as u32),
            }
        });

        let plan = [0u8; 1];
        let mut native = std::ptr::null_mut();
        native_call(|err, cap| unsafe {
            vf_text_model_new(plan.as_ptr(), plan.len(), 0, 0, false, 64, 4, 0, false, true, &mut native, err, cap)
        })
        .unwrap();
        let file = fs::File::open(&text_shard).unwrap();
        let shard_c = cstring(text_shard.as_os_str().as_bytes()).unwrap();
        let mut handle = std::ptr::null_mut();
        native_call(|err, cap| unsafe {
            vf_text_shard_load_open(file.as_raw_fd(), shard_c.as_ptr(), &mut handle, err, cap)
        })
        .unwrap();
        let mut names_c = Vec::new();
        let mut keys_c = Vec::new();
        for (name, _, _, _) in &text_specs {
            names_c.push(cstring(name.as_bytes()).unwrap());
            keys_c.push(cstring(name.as_bytes()).unwrap());
        }
        let name_ptrs: Vec<*const c_char> = names_c.iter().map(|s| s.as_ptr()).collect();
        let key_ptrs: Vec<*const c_char> = keys_c.iter().map(|s| s.as_ptr()).collect();
        let mut loaded_bytes = 0u64;
        native_call(|err, cap| unsafe {
            vf_text_shard_load_step(
                native,
                handle,
                name_ptrs.as_ptr(),
                key_ptrs.as_ptr(),
                name_ptrs.len(),
                &mut loaded_bytes,
                err,
                cap,
            )
        })
        .unwrap();
        unsafe { vf_text_shard_load_free(handle) };

        // Load lm_head from the same embed_tokens tensors in a second shard pass to keep disk small.
        let mut head_handle = std::ptr::null_mut();
        native_call(|err, cap| unsafe {
            vf_text_shard_load_open(file.as_raw_fd(), shard_c.as_ptr(), &mut head_handle, err, cap)
        })
        .unwrap();
        let head_names_c: Vec<_> = ["weight", "scales", "biases"]
            .iter()
            .map(|suffix| cstring(format!("language_model.model.embed_tokens.{suffix}").as_bytes()).unwrap())
            .collect();
        let head_keys_c: Vec<_> = ["weight", "scales", "biases"]
            .iter()
            .map(|suffix| cstring(format!("language_model.lm_head.{suffix}").as_bytes()).unwrap())
            .collect();
        let head_name_ptrs: Vec<*const c_char> = head_names_c.iter().map(|s| s.as_ptr()).collect();
        let head_key_ptrs: Vec<*const c_char> = head_keys_c.iter().map(|s| s.as_ptr()).collect();
        let mut head_bytes = 0u64;
        native_call(|err, cap| unsafe {
            vf_text_shard_load_step(
                native,
                head_handle,
                head_name_ptrs.as_ptr(),
                head_key_ptrs.as_ptr(),
                head_name_ptrs.len(),
                &mut head_bytes,
                err,
                cap,
            )
        })
        .unwrap();
        unsafe { vf_text_shard_load_free(head_handle) };
        loaded_bytes += head_bytes;
        native_call(|err, cap| unsafe { vf_text_model_check(native, err, cap) }).unwrap();

        let model = TextModel {
            native: NonNull::new(native).unwrap(),
            routing: KernelRouting::from_env(),
            vocab_size: vocab,
            max_context: 4096,
            spatial_merge_size: 2,
            kind: ModelKind::Qwen27,
            ple_tables: None,
            ple_table_meta: None,
            glm_embedding: None,
            text_embedding: None,
            deepseek_engram: None,
            stream_mode: StreamMode::Never,
            low_watermark_bytes: engram_stream::DEFAULT_LOW_WATERMARK_MIB << 20,
            ignore_live_host_pressure: false,
            has_standby_tables: false,
            resident_tables_evicted: Arc::new(AtomicBool::new(true)),
            loaded_weight_bytes: loaded_bytes,
            streamed_table_bytes: 0,
            evicted_table_bytes: AtomicU64::new(0),
            last_memory_probe_ns: AtomicU64::new(0),
            last_kv_probe_bucket: AtomicU64::new(0),
            glm_prefill_width: None,
            streams: 1,
            mtp: false,
            policy_cap_bytes: None,
            source_weight_fingerprint: None,
            _allocator_lease: None,
            source: None,
            effective_weight_fingerprint: [0; 32],
            has_bos_sink_guard: false,
            defers_prefill: false,
        };

        // 3. Build two distinct 128x128 RGB images (16 merged visual tokens each).
        let make_image = |seed: u8| -> DecodedImageInput {
            let (w, h) = (128usize, 128usize);
            let mut rgb = vec![0u8; w * h * 3];
            for y in 0..h {
                for x in 0..w {
                    let off = (y * w + x) * 3;
                    rgb[off] = seed.wrapping_add((x * 3) as u8);
                    rgb[off + 1] = seed.wrapping_mul(3).wrapping_add((y * 5) as u8);
                    rgb[off + 2] = seed.wrapping_add(((x ^ y) * 7) as u8);
                }
            }
            let mut digest = [0u8; 32];
            digest[0] = seed;
            DecodedImageInput {
                width: w,
                height: h,
                rgb: Arc::from(rgb),
                sha256: digest,
                grid_thw: [1, 8, 8],
                rows: 16,
                is_video: false,
            }
        };
        let img0 = make_image(17);
        let img1 = make_image(93);

        // Prompt spans 3 chunks (0..1024, 1024..2048, 2048..2080):
        // - img0 at 8..24 lies wholly inside chunk 0
        // - img1 at 1016..1032 straddles the 1024 chunk seam (8 rows in chunk 0, 8 rows in chunk 1)
        // - chunk 2 (2048..2080) is pure trailing text after both images finish
        let mut prompt: Vec<u32> = (0..2080u32).map(|i| 100 + (i % 500)).collect();
        prompt[7] = 248053;
        for t in &mut prompt[8..24] {
            *t = 248056;
        }
        prompt[24] = 248054;
        prompt[1015] = 248053;
        for t in &mut prompt[1016..1032] {
            *t = 248056;
        }
        prompt[1032] = 248054;

        // 4. Reference path: one-shot prefill_with_vision.
        let emb0 = vision.encode_prepared(&spec.preprocess_resized(&img0).unwrap()).unwrap();
        let emb1 = vision.encode_prepared(&spec.preprocess_resized(&img1).unwrap()).unwrap();
        let mut ref_session = model.session(2200).unwrap();
        ref_session.set_precision_mode(PrecisionMode::Exact);
        ref_session.set_scheduled_plan(Plan::EXACT).unwrap();
        let ref_first = ref_session
            .prefill_with_vision(
                &prompt,
                &[
                    VisionSpan { offset: 8, embedding: &emb0 },
                    VisionSpan { offset: 1016, embedding: &emb1 },
                ],
            )
            .unwrap()
            .token_id;

        // 5. Device path: ModelDevice::open -> start_multimodal_prefill -> chunked prefill_step_readout.
        let mut device = ModelDevice::with_vision(&model, Some(vision));
        device
            .open(
                0,
                SessionOpen {
                    prompt: prompt.clone(),
                    context: Some(2200),
                    plan: Plan::EXACT,
                    mode: PrecisionMode::Exact,
                    mtp: false, dflash2: false,
                    stop_ids: Vec::new(),
                    snapshots: None,
                    media: vec![
                        MediaAttachment { offset: 8, first_row: 0, rows: 16, input: Arc::new(img0) },
                        MediaAttachment { offset: 1016, first_row: 0, rows: 16, input: Arc::new(img1) },
                    ],
                    qsa_paging: Default::default(),
                },
            )
            .unwrap();
        assert!(device.facts(0).has_media);
        assert_eq!(device.facts(0).prefill_remaining, 2080);

        let greedy = Readout {
            spec: SamplingSpec::default(),
            mask: None,
        };
        // Chunk 0 (0..1024): consumes img0 completely and first 8 rows of img1.
        assert_eq!(device.prefill(0, &greedy).unwrap(), None);
        assert_eq!(device.facts(0).prefill_remaining, 1056);
        assert!(device.facts(0).has_media);
        assert_eq!(
            device.lane_session(0).pending_prefill.as_ref().unwrap().vision_spans.len(),
            1,
            "img0 span must be dropped after chunk 0 finishes it"
        );

        // Chunk 1 (1024..2048): finishes remaining 8 rows of img1 and releases its Arc.
        assert_eq!(device.prefill(0, &greedy).unwrap(), None);
        assert_eq!(device.facts(0).prefill_remaining, 32);
        assert!(
            device.lane_session(0).pending_prefill.as_ref().unwrap().vision_spans.is_empty(),
            "all image spans must be released once consumed"
        );
        assert!(
            device.facts(0).has_media,
            "has_media must stay sticky on trailing text-only chunks"
        );
        // Trailing text-only chunk must still be rejected from prefill_cohort.
        let cohort_res = device.prefill_cohort(&[0], std::slice::from_ref(&greedy));
        assert!(cohort_res[0].is_err(), "sticky multimodal lane must never enter prefill_cohort");

        // Chunk 2 (2048..2080): pure trailing text finishes prefill and emits first token.
        let dev_first = device.prefill(0, &greedy).unwrap().expect("final chunk emits token");
        assert_eq!(dev_first, ref_first, "chunked multimodal prefill first token must match one-shot");

        // Verify next 3 decode steps match bit-for-bit (0-ULP across full 248K vocabulary).
        let mut tok = ref_first;
        for step in 0..3 {
            let ref_next = ref_session.decode_greedy_capture(tok, 0).unwrap();
            let dev_next = device.lane_session_mut(0).decode_greedy_capture(tok, 1).unwrap();
            assert_eq!(dev_next, ref_next, "decode step {step} token mismatch");
            let stats = TextSession::compare_captured(&mut ref_session, device.lane_session_mut(0), Some(ref_next)).unwrap();
            assert_eq!(stats.finite, 1, "decode step {step} logits must be finite");
            assert_eq!(stats.kl_full, 0.0, "decode step {step} KL must be 0.0 (0-ULP)");
            assert_eq!(stats.exact_top1, stats.cand_top1, "decode step {step} top1 mismatch");
            assert_eq!(
                stats.exact_margin.to_bits(),
                stats.cand_margin.to_bits(),
                "decode step {step} margin bits must match 0-ULP"
            );
            assert_eq!(
                stats.nll_exact.to_bits(),
                stats.nll_cand.to_bits(),
                "decode step {step} NLL bits must match 0-ULP"
            );
            tok = ref_next;
        }

        // 6. Video path (4 frames, grid_t = 2, two 16-row temporal pairs) with chunk seam 1024
        // cutting inside pair 1 (4 rows in chunk 0, 12 rows in chunk 1), matching processing_qwen4.py.
        let make_frame = |seed: u8| -> Vec<u8> {
            let (w, h) = (128usize, 128usize);
            let mut rgb = vec![0u8; w * h * 3];
            for y in 0..h {
                for x in 0..w {
                    let off = (y * w + x) * 3;
                    rgb[off] = seed.wrapping_add((x * 5) as u8);
                    rgb[off + 1] = seed.wrapping_mul(7).wrapping_add((y * 3) as u8);
                    rgb[off + 2] = seed.wrapping_add(((x ^ y) * 11) as u8);
                }
            }
            rgb
        };
        let f0 = make_frame(11);
        let f1 = make_frame(29);
        let f2 = make_frame(47);
        let f3 = make_frame(73);
        let mut video_rgb = Vec::with_capacity(128 * 128 * 3 * 4);
        for f in [&f0, &f1, &f2, &f3] {
            video_rgb.extend_from_slice(f);
        }
        let video_input = Arc::new(DecodedImageInput {
            width: 128,
            height: 128,
            rgb: Arc::from(video_rgb),
            sha256: [0x5Au8; 32],
            grid_thw: [2, 8, 8],
            rows: 32,
            is_video: true,
        });
        // Pair 0 at 1000..1016 (wholly in chunk 0), timestamp tokens at 1017..1019,
        // pair 1 at 1020..1036 (straddling chunk seam 1024: 4 rows in chunk 0, 12 rows in chunk 1).
        let mut vprompt: Vec<u32> = (0..2080u32).map(|i| 200 + (i % 500)).collect();
        vprompt[999] = 248053;
        for t in &mut vprompt[1000..1016] {
            *t = 248057;
        }
        vprompt[1016] = 248054;
        vprompt[1019] = 248053;
        for t in &mut vprompt[1020..1036] {
            *t = 248057;
        }
        vprompt[1036] = 248054;

        // Reference: encode pair 0 and pair 1 independently as grid_t = 1 and prefill one-shot.
        let vision_ref2 = VisionEncoder::from_spec(&spec).unwrap();
        let make_pair_input = |a: &[u8], b: &[u8], tag: u8| DecodedImageInput {
            width: 128,
            height: 128,
            rgb: Arc::from([a, b].concat()),
            sha256: [tag; 32],
            grid_thw: [1, 8, 8],
            rows: 16,
            is_video: true,
        };
        let p0_emb = vision_ref2
            .encode_prepared(&spec.preprocess_resized(&make_pair_input(&f0, &f1, 1)).unwrap())
            .unwrap();
        let p1_emb = vision_ref2
            .encode_prepared(&spec.preprocess_resized(&make_pair_input(&f2, &f3, 2)).unwrap())
            .unwrap();
        let mut vref_session = model.session(2200).unwrap();
        vref_session.set_precision_mode(PrecisionMode::Exact);
        vref_session.set_scheduled_plan(Plan::EXACT).unwrap();
        let vref_first = vref_session
            .prefill_with_vision(
                &vprompt,
                &[
                    VisionSpan { offset: 1000, embedding: &p0_emb },
                    VisionSpan { offset: 1020, embedding: &p1_emb },
                ],
            )
            .unwrap()
            .token_id;

        // Device: single grid_t=2 encode shared across two per-pair OwnedVisionSpan slices.
        device
            .open(
                1,
                SessionOpen {
                    prompt: vprompt.clone(),
                    context: Some(2200),
                    plan: Plan::EXACT,
                    mode: PrecisionMode::Exact,
                    mtp: false, dflash2: false,
                    stop_ids: Vec::new(),
                    snapshots: None,
                    media: vec![
                        MediaAttachment { offset: 1000, first_row: 0, rows: 16, input: Arc::clone(&video_input) },
                        MediaAttachment { offset: 1020, first_row: 16, rows: 16, input: video_input },
                    ],
                    qsa_paging: Default::default(),
                },
            )
            .unwrap();
        assert!(device.facts(1).has_media);
        // Assert golden per-pair t == 1 3D M-RoPE positions (pair 0 at 1000..1016, pair 1 at 1020..1036).
        {
            let pos = &device.lane_session(1).pending_prefill.as_ref().unwrap().positions;
            // Text before pair 0 ends at 999 -> pair 0 starts at next = 1000 with 4x4 spatial grid.
            assert_eq!(pos[1000], [1000, 1000, 1000]);
            assert_eq!(pos[1015], [1000, 1003, 1003]);
            // After pair 0, next is 1004, and 4 text/control tokens at 1016..1020 advance next to 1008.
            assert_eq!(pos[1016], [1004, 1004, 1004]);
            assert_eq!(pos[1019], [1007, 1007, 1007]);
            // Pair 1 starts at next = 1008 with its own t == 1 4x4 spatial grid.
            assert_eq!(pos[1020], [1008, 1008, 1008]);
            assert_eq!(pos[1035], [1008, 1011, 1011]);
            assert_eq!(pos[1036], [1012, 1012, 1012]);
        }
        // Chunk 0 (0..1024): consumes pair 0 completely and first 4 rows of pair 1.
        assert_eq!(device.prefill(1, &greedy).unwrap(), None);
        assert_eq!(
            device.lane_session(1).pending_prefill.as_ref().unwrap().vision_spans.len(),
            1,
            "pair 0 span must drop after chunk 0 while pair 1 stays active across seam 1024"
        );
        assert!(device.facts(1).has_media);
        // Chunk 1 (1024..2048): finishes remaining 12 rows of pair 1 and releases Arc.
        assert_eq!(device.prefill(1, &greedy).unwrap(), None);
        assert!(device.lane_session(1).pending_prefill.as_ref().unwrap().vision_spans.is_empty());
        assert!(device.facts(1).has_media);
        assert!(device.prefill_cohort(&[1], std::slice::from_ref(&greedy))[0].is_err());
        // Chunk 2 (2048..2080): pure trailing text emits first token.
        let vdev_first = device.prefill(1, &greedy).unwrap().expect("final video chunk emits token");
        assert_eq!(vdev_first, vref_first, "chunked video prefill first token must match one-shot");
        let mut vtok = vref_first;
        for step in 0..3 {
            let r = vref_session.decode_greedy_capture(vtok, 0).unwrap();
            let d = device.lane_session_mut(1).decode_greedy_capture(vtok, 1).unwrap();
            assert_eq!(d, r, "video decode step {step} token mismatch");
            let stats = TextSession::compare_captured(&mut vref_session, device.lane_session_mut(1), Some(r)).unwrap();
            assert_eq!(stats.finite, 1);
            assert_eq!(stats.kl_full, 0.0, "video decode step {step} KL must be 0.0 (0-ULP)");
            assert_eq!(stats.exact_margin.to_bits(), stats.cand_margin.to_bits());
            assert_eq!(stats.nll_exact.to_bits(), stats.nll_cand.to_bits());
            vtok = r;
        }
    }

    #[test]
    fn bailing_multimodal_chunked_prefill_matches_oneshot_zero_ulp() {
        use crate::text_engine::{Device, MediaAttachment, ModelDevice, Readout, SessionOpen};
        use crate::vision::{DecodedImageInput, VisionEncoder, VisionSpec};
        use std::io::Write;

        struct TempDir(PathBuf);
        impl Drop for TempDir {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }

        fn f32_to_bf16(v: f32) -> u16 {
            (v.to_bits() >> 16) as u16
        }

        fn write_safetensors(
            path: &Path,
            specs: &[(String, &str, Vec<usize>, u64)],
            mut fill: impl FnMut(usize, &mut dyn Write),
        ) {
            let mut header = serde_json::Map::new();
            let mut offset = 0u64;
            for (name, dtype, shape, nbytes) in specs {
                let end = offset + *nbytes;
                header.insert(
                    name.clone(),
                    serde_json::json!({
                        "dtype": dtype,
                        "shape": shape,
                        "data_offsets": [offset, end],
                    }),
                );
                offset = end;
            }
            let mut header_bytes = serde_json::Value::Object(header).to_string().into_bytes();
            while header_bytes.len() % 8 != 0 {
                header_bytes.push(b' ');
            }
            let mut out = std::io::BufWriter::with_capacity(1 << 20, fs::File::create(path).unwrap());
            out.write_all(&(header_bytes.len() as u64).to_le_bytes()).unwrap();
            out.write_all(&header_bytes).unwrap();
            for (idx, _) in specs.iter().enumerate() {
                fill(idx, &mut out);
            }
            out.flush().unwrap();
        }

        fn write_bf16_pattern(out: &mut dyn Write, elems: usize, scale: f32, mut seed: u32) {
            let period = elems.min(4096);
            let mut pat = Vec::with_capacity(period * 2);
            for _ in 0..period {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let u = ((seed >> 8) & 0xFFFF) as f32 / 32768.0 - 1.0;
                pat.extend_from_slice(&f32_to_bf16(u * scale).to_le_bytes());
            }
            let mut left = elems;
            while left > 0 {
                let take = left.min(period);
                out.write_all(&pat[..take * 2]).unwrap();
                left -= take;
            }
        }

        fn write_f32_pattern(out: &mut dyn Write, elems: usize, scale: f32, mut seed: u32) {
            for _ in 0..elems {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let u = ((seed >> 8) & 0xFFFF) as f32 / 32768.0 - 1.0;
                out.write_all(&(u * scale).to_le_bytes()).unwrap();
            }
        }

        let root_path = std::env::temp_dir().join(format!(
            "vf-bailing-mm-chunk-parity-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root_path);
        fs::create_dir_all(&root_path).unwrap();
        let _dir_guard = TempDir(root_path.clone());
        let root = root_path.as_path();

        let d = 256usize;
        let vocab = 256usize;
        let heads = 4usize;
        let head_dim = 32usize;
        let p = heads * head_dim;
        let kv_lora = 64usize;
        let qk_nope = 32usize;
        let qk_rope = 16usize;
        let v_dim = 32usize;
        let q_dim = heads * (qk_nope + qk_rope);
        let dense_inter = 256usize;

        fs::write(
            root.join("config.json"),
            r#"{
                "model_type": "bailing_moe_v3_vl",
                "vocab_size": 256,
                "hidden_size": 256,
                "num_hidden_layers": 2,
                "num_nextn_predict_layers": 0,
                "layer_group_size": 2,
                "first_k_dense_replace": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "head_dim": 32,
                "intermediate_size": 256,
                "moe_intermediate_size": 128,
                "moe_shared_expert_intermediate_size": 128,
                "num_experts": 16,
                "num_experts_per_tok": 4,
                "num_shared_experts": 1,
                "n_group": 4,
                "topk_group": 2,
                "routed_scaling_factor": 2.5,
                "norm_topk_prob": true,
                "rms_norm_eps": 1e-6,
                "kv_lora_rank": 64,
                "qk_nope_head_dim": 32,
                "qk_rope_head_dim": 16,
                "v_head_dim": 32,
                "rotary_dim": 16,
                "short_conv_kernel_size": 4,
                "kda_safe_gate": true,
                "kda_lower_bound": -5.0,
                "no_kda_lora": true,
                "max_position_embeddings": 2048,
                "rope_theta": 6000000.0,
                "mrope_section": [2, 3, 3],
                "eos_token_id": [255],
                "pad_token_id": 0,
                "image_token_id": 240,
                "video_token_id": 241,
                "vision_start_token_id": 242,
                "vision_end_token_id": 243,
                "video_start_token_id": 244,
                "video_end_token_id": 245,
                "vision_config": {
                    "model_type": "qwen3_moe_vit",
                    "depth": 27,
                    "hidden_size": 1152,
                    "intermediate_size": 4304,
                    "num_heads": 16,
                    "patch_size": 16,
                    "temporal_patch_size": 2,
                    "spatial_merge_size": 2,
                    "out_hidden_size": 4608,
                    "disable_merger_proj": true
                }
            }"#,
        )
        .unwrap();
        fs::write(
            root.join("preprocessor_config.json"),
            serde_json::json!({
                "patch_size": 16,
                "temporal_patch_size": 2,
                "merge_size": 2,
                "min_pixels": 3136,
                "max_pixels": 65536,
                "image_mean": [0.48145466, 0.4578275, 0.40821073],
                "image_std": [0.26862954, 0.26130258, 0.27577711]
            })
            .to_string(),
        )
        .unwrap();

        // Build one combined safetensors shard with synthetic text + vision + linear_proj weights.
        let mut specs: Vec<(String, &str, Vec<usize>, u64)> = Vec::new();
        let mut scales: Vec<(f32, bool)> = Vec::new();
        let mut push_tensor = |name: String, shape: Vec<usize>, scale: f32, is_f32: bool| {
            let elems: usize = shape.iter().product();
            let (dtype, width) = if is_f32 { ("F32", 4usize) } else { ("BF16", 2usize) };
            specs.push((name, dtype, shape, (elems * width) as u64));
            scales.push((scale, is_f32));
        };

        // Top-level Bailing text weights.
        push_tensor("model.word_embeddings.weight".into(), vec![vocab, d], 0.05, false);
        push_tensor("model.norm.weight".into(), vec![d], 1.0, false);
        push_tensor("lm_head.weight".into(), vec![vocab, d], 0.05, false);

        // Layer 0: KDA + dense MLP.
        push_tensor("model.layers.0.input_layernorm.weight".into(), vec![d], 1.0, false);
        push_tensor("model.layers.0.post_attention_layernorm.weight".into(), vec![d], 1.0, false);
        for proj in ["q_proj", "k_proj", "v_proj", "f_proj", "g_proj"] {
            push_tensor(format!("model.layers.0.attention.{proj}.weight"), vec![p, d], 0.03, false);
        }
        push_tensor("model.layers.0.attention.b_proj.weight".into(), vec![heads, d], 0.03, false);
        push_tensor("model.layers.0.attention.o_proj.weight".into(), vec![d, p], 0.03, false);
        for conv in ["q_conv1d", "k_conv1d", "v_conv1d"] {
            push_tensor(format!("model.layers.0.attention.{conv}.weight"), vec![p, 1, 4], 0.05, false);
        }
        push_tensor("model.layers.0.attention.A_log".into(), vec![heads], 0.2, true);
        push_tensor("model.layers.0.attention.dt_bias".into(), vec![p], 0.1, true);
        push_tensor("model.layers.0.attention.o_norm.weight".into(), vec![head_dim], 1.0, false);
        push_tensor("model.layers.0.mlp.gate_proj.weight".into(), vec![dense_inter, d], 0.03, false);
        push_tensor("model.layers.0.mlp.up_proj.weight".into(), vec![dense_inter, d], 0.03, false);
        push_tensor("model.layers.0.mlp.down_proj.weight".into(), vec![d, dense_inter], 0.03, false);

        // Layer 1: MLA + dense MLP.
        push_tensor("model.layers.1.input_layernorm.weight".into(), vec![d], 1.0, false);
        push_tensor("model.layers.1.post_attention_layernorm.weight".into(), vec![d], 1.0, false);
        push_tensor("model.layers.1.attention.q_proj.weight".into(), vec![q_dim, d], 0.03, false);
        push_tensor(
            "model.layers.1.attention.kv_a_proj_with_mqa.weight".into(),
            vec![kv_lora + qk_rope, d],
            0.03,
            false,
        );
        push_tensor("model.layers.1.attention.kv_a_layernorm.weight".into(), vec![kv_lora], 1.0, false);
        push_tensor(
            "model.layers.1.attention.kv_b_proj.weight".into(),
            vec![heads * (qk_nope + v_dim), kv_lora],
            0.03,
            false,
        );
        push_tensor("model.layers.1.attention.g_proj.weight".into(), vec![heads, d], 0.03, false);
        push_tensor("model.layers.1.attention.dense.weight".into(), vec![d, heads * v_dim], 0.03, false);
        push_tensor("model.layers.1.mlp.gate_proj.weight".into(), vec![dense_inter, d], 0.03, false);
        push_tensor("model.layers.1.mlp.up_proj.weight".into(), vec![dense_inter, d], 0.03, false);
        push_tensor("model.layers.1.mlp.down_proj.weight".into(), vec![d, dense_inter], 0.03, false);

        // Vision tower (model.visual.*) + Bailing linear_proj.0/2.
        let vh = 1152usize;
        let vi = 4304usize;
        let vm = vh * 4;
        push_tensor("model.visual.patch_embed.proj.weight".into(), vec![vh, 2, 16, 16, 3], 0.02, false);
        push_tensor("model.visual.patch_embed.proj.bias".into(), vec![vh], 0.01, false);
        push_tensor("model.visual.pos_embed.weight".into(), vec![48 * 48, vh], 0.02, false);
        for i in 0..27 {
            let pfx = format!("model.visual.blocks.{i}");
            push_tensor(format!("{pfx}.norm1.weight"), vec![vh], 1.0, false);
            push_tensor(format!("{pfx}.norm1.bias"), vec![vh], 0.01, false);
            push_tensor(format!("{pfx}.norm2.weight"), vec![vh], 1.0, false);
            push_tensor(format!("{pfx}.norm2.bias"), vec![vh], 0.01, false);
            push_tensor(format!("{pfx}.attn.qkv.weight"), vec![vh * 3, vh], 0.015, false);
            push_tensor(format!("{pfx}.attn.qkv.bias"), vec![vh * 3], 0.01, false);
            push_tensor(format!("{pfx}.attn.proj.weight"), vec![vh, vh], 0.015, false);
            push_tensor(format!("{pfx}.attn.proj.bias"), vec![vh], 0.01, false);
            push_tensor(format!("{pfx}.mlp.linear_fc1.weight"), vec![vi, vh], 0.015, false);
            push_tensor(format!("{pfx}.mlp.linear_fc1.bias"), vec![vi], 0.01, false);
            push_tensor(format!("{pfx}.mlp.linear_fc2.weight"), vec![vh, vi], 0.015, false);
            push_tensor(format!("{pfx}.mlp.linear_fc2.bias"), vec![vh], 0.01, false);
        }
        push_tensor("model.visual.merger.norm.weight".into(), vec![vh], 1.0, false);
        push_tensor("model.visual.merger.norm.bias".into(), vec![vh], 0.01, false);
        push_tensor("linear_proj.0.weight".into(), vec![d, vm], 0.01, false);
        push_tensor("linear_proj.0.bias".into(), vec![d], 0.01, false);
        push_tensor("linear_proj.2.weight".into(), vec![d, d], 0.01, false);
        push_tensor("linear_proj.2.bias".into(), vec![d], 0.01, false);

        let shard = root.join("model.safetensors");
        write_safetensors(&shard, &specs, |idx, out| {
            let elems: usize = specs[idx].2.iter().product();
            let (scale, is_f32) = scales[idx];
            if is_f32 {
                write_f32_pattern(out, elems, scale, 7001 + idx as u32);
            } else {
                write_bf16_pattern(out, elems, scale, 5001 + idx as u32);
            }
        });

        // Verify manifest vision_bytes and wired planning with vision bytes.
        let manifest = crate::bailing_loader::BailingManifest::inspect(root, false).unwrap();
        assert!(manifest.vision_bytes() > 0, "BailingManifest::vision_bytes must include vision weights");
        let vis_spec = VisionSpec::load(root).unwrap();
        assert_eq!(vis_spec.flavor(), crate::vision::VisionFlavor::Bailing);
        let vision = VisionEncoder::from_spec(&vis_spec).unwrap();
        assert_eq!(vision.weight_bytes(), manifest.vision_bytes());

        GGUF_TEST_MEMORY.set(Some(GgufTestMemory {
            host: 14 << 30, limits: [5 << 30, 5 << 30, 1, 0], cache_bytes: 1 << 20,
        }));
        engram_stream::EMBEDDING_TEST_POLICY.set(Some((StreamMode::Always, 1 << 20)));
        let model = TextModel::load_bailing_for_context_admitted(root, 1, false, 0, None, false);
        engram_stream::EMBEDDING_TEST_POLICY.set(None);
        GGUF_TEST_MEMORY.set(None);
        let mut model = model.unwrap();
        model.ignore_live_host_pressure = true;
        assert_eq!(model.streamed_table_bytes(), manifest.embed_table_bytes());

        // Encode a 64x128 RGB image (grid_thw = [1, 4, 8], merged 2x4 = 8 visual tokens).
        let (img_w, img_h) = (128usize, 64usize);
        let mut img_rgb = vec![0u8; img_w * img_h * 3];
        for y in 0..img_h {
            for x in 0..img_w {
                let off = (y * img_w + x) * 3;
                img_rgb[off] = ((x * 3 + y * 5) & 0xFF) as u8;
                img_rgb[off + 1] = ((x * 7 ^ y * 11) & 0xFF) as u8;
                img_rgb[off + 2] = ((x + y * 13) & 0xFF) as u8;
            }
        }
        let img_input = DecodedImageInput {
            width: img_w,
            height: img_h,
            rgb: Arc::from(img_rgb),
            sha256: [0x5Au8; 32],
            grid_thw: [1, 4, 8],
            rows: 8,
            is_video: false,
        };
        let img_emb = Arc::new(
            vision
                .encode_prepared(&vis_spec.preprocess_resized(&img_input).unwrap())
                .unwrap(),
        );

        // 26-token prompt (seq_len > 8 -> expanded MLA path):
        // 10 prefix text + 8 image pads (10..18) + 8 trailing text.
        // KV length = 26, rope_pos = 10 + max(2, 4) + 8 = 22.
        let mut prompt: Vec<u32> = (1..=26u32).map(|t| (t * 7) % 200).collect();
        for tok in &mut prompt[10..18] {
            *tok = 240;
        }

        // Reference: oneshot multimodal prefill (26 tokens -> expanded MLA path) + 2 decode steps.
        let mut ref_session = model.session(256).unwrap();
        ref_session.set_precision_mode(PrecisionMode::Exact);
        ref_session.set_scheduled_plan(Plan::EXACT).unwrap();
        let ref_span = [VisionSpan {
            embedding: &img_emb,
            offset: 10,
        }];
        let ref_first = ref_session
            .prefill_with_vision(&prompt, &ref_span)
            .unwrap()
            .token_id;
        assert_eq!(ref_session.next_position, 22);

        // Device path: ModelDevice::open -> chunked prefill (8-token chunks: pure text, cross-image,
        // remainder + trailing text) -> Device::decode (DecodeLane passing position == rope_pos).
        let mut device = ModelDevice::with_vision(&model, Some(vision));
        device
            .open(
                0,
                SessionOpen {
                    prompt: prompt.clone(),
                    context: Some(256),
                    plan: Plan::EXACT,
                    mode: PrecisionMode::Exact,
                    mtp: false, dflash2: false,
                    stop_ids: Vec::new(),
                    snapshots: None,
                    media: vec![MediaAttachment {
                        input: Arc::new(img_input),
                        offset: 10,
                        first_row: 0,
                        rows: 8,
                    }],
                    qsa_paging: Default::default(),
                },
            )
            .unwrap();
        // Force 8-token chunk schedule: Chunk 0 pure text (0..8), Chunk 1 cuts across image (8..16),
        // Chunk 2 finishes image + trailing text (16..24), Chunk 3 pure trailing text (24..26).
        device
            .lane_session_mut(0)
            .pending_prefill
            .as_mut()
            .unwrap()
            .schedule = PrefillChunks::Full(8);
        let greedy = Readout {
            spec: SamplingSpec::default(),
            mask: None,
        };
        assert_eq!(device.prefill(0, &greedy).unwrap(), None);
        assert!(device.facts(0).has_media);
        assert_eq!(device.prefill(0, &greedy).unwrap(), None);
        assert_eq!(
            device.lane_session(0).pending_prefill.as_ref().unwrap().vision_spans.len(),
            1
        );
        assert_eq!(device.prefill(0, &greedy).unwrap(), None);
        assert!(
            device.lane_session(0).pending_prefill.as_ref().unwrap().vision_spans.is_empty()
        );
        assert!(device.facts(0).has_media);
        assert!(device.prefill_cohort(&[0], std::slice::from_ref(&greedy))[0].is_err());
        let dev_first = device
            .prefill(0, &greedy)
            .unwrap()
            .expect("final chunk emits token");
        assert_eq!(
            dev_first, ref_first,
            "chunked Bailing multimodal prefill first token mismatch"
        );
        assert_eq!(device.lane_session(0).next_position, 22);

        // Run 2 Device::decode steps (exercises DecodeLane -> decode_bailing_lanes -> bailing_validate
        // checking position == rope_pos) and assert 0-ULP parity against oneshot.
        let mut tok = ref_first;
        let mut ref_tokens = Vec::new();
        for step in 0..2 {
            let ref_next = ref_session.decode_greedy_capture(tok, 0).unwrap();
            let dev_out = device.decode(&[(0, tok)]);
            let dev_next = dev_out[0].as_ref().copied().unwrap();
            assert_eq!(
                dev_next, ref_next,
                "Device::decode step {step} token mismatch after Bailing multimodal prefill"
            );
            ref_tokens.push(ref_next);
            tok = ref_next;
        }
        assert_eq!(device.lane_session(0).next_position, 24);

        // Also assert 0-ULP full-vocab logits parity (KL == 0.0, exact margin & NLL bits)
        // on chunked multimodal prefill + 2 decode steps against a fresh oneshot session.
        let mut ref2 = model.session(256).unwrap();
        ref2.set_precision_mode(PrecisionMode::Exact);
        ref2.set_scheduled_plan(Plan::EXACT).unwrap();
        let r2_first = ref2.prefill_with_vision(&prompt, &ref_span).unwrap().token_id;
        assert_eq!(r2_first, ref_first);

        let mut chk = model.session(256).unwrap();
        chk.set_precision_mode(PrecisionMode::Exact);
        chk.set_scheduled_plan(Plan::EXACT).unwrap();
        chk.start_multimodal_prefill(
            prompt.clone(),
            vec![OwnedVisionSpan {
                embedding: Arc::clone(&img_emb),
                offset: 10,
                first_row: 0,
                rows: 8,
                grid_thw: [1, 4, 8],
            }],
        )
        .unwrap();
        chk.pending_prefill.as_mut().unwrap().schedule = PrefillChunks::Full(8);
        let mut got_first = None;
        while got_first.is_none() {
            got_first = chk.prefill_step_sampled(&SamplingSpec::default(), None).unwrap();
        }
        assert_eq!(got_first, Some(ref_first));

        let mut ctok = ref_first;
        for step in 0..2 {
            let r = ref2.decode_greedy_capture(ctok, 0).unwrap();
            let d = chk.decode_greedy_capture(ctok, 1).unwrap();
            assert_eq!(d, r, "chunked decode step {step} token mismatch");
            let stats = TextSession::compare_captured(&mut ref2, &mut chk, Some(r)).unwrap();
            assert_eq!(stats.finite, 1);
            assert_eq!(stats.kl_full, 0.0, "Bailing decode step {step} KL must be 0.0 (0-ULP)");
            assert_eq!(stats.exact_margin.to_bits(), stats.cand_margin.to_bits());
            assert_eq!(stats.nll_exact.to_bits(), stats.nll_cand.to_bits());
            ctok = r;
        }
    }

    #[test]
    fn inkling2_prefill_chunk_defaults_to_2048_and_distinguishes_cache_domains() {
        assert_eq!(inkling2_prefill_chunk_from_env(None), 2048);
        assert_eq!(inkling2_prefill_chunk_from_env(Some(OsStr::new("1024"))), 1024);
        assert_eq!(inkling2_prefill_chunk_from_env(Some(OsStr::new("2048"))), 2048);
        assert_eq!(inkling2_prefill_chunk_from_env(Some(OsStr::new("512"))), 2048);
        assert_eq!(prefill_schedule_for_cores(ModelKind::Ernie55, 80), PrefillChunks::Full(1024));
        assert_eq!(ernie55_cohort_rows(None), 2048);
        assert_eq!(ernie55_cohort_rows(Some(64 << 30)), 2048);
        assert_eq!(ernie55_cohort_rows(Some(128 << 30)), 4096);
        assert_eq!(ernie55_cohort_rows(Some(256 << 30)), 4096);

        let equal_16k = [16 * 1024; 4].map(|len| pending_prompt(len, 1024));
        let pending_16k = equal_16k.each_ref();
        assert_eq!(
            longest_remaining_layout(&pending_16k, 1, 4096, 1024, false),
            [(0, 0..1024), (1, 0..1024), (2, 0..1024), (3, 0..1024)],
        );
        assert_eq!(
            fair_cohort_layout(ModelKind::Ernie55, &pending_16k, 1, 4096, 1024, false),
            [(0, 0..1024), (1, 0..1024), (2, 0..1024), (3, 0..1024)],
        );
        assert_eq!(
            fair_cohort_layout(ModelKind::Ernie55, &pending_16k, 1, 2048, 1024, false),
            [(0, 0..1024), (1, 0..1024)],
        );
        let ragged_tails = [900, 700, 500, 300].map(|len| pending_prompt(len, 1024));
        assert_eq!(
            fair_cohort_layout(ModelKind::Ernie55, &ragged_tails.each_ref(), 1, 4096, 1024, false),
            [(0, 0..900), (1, 0..700), (2, 0..500), (3, 0..300)],
        );
        assert_eq!(
            fair_cohort_layout(ModelKind::Ernie55, &ragged_tails.each_ref(), 1, 2048, 1024, false),
            [(0, 0..900), (1, 0..700), (3, 0..300)],
        );

        let weights = [0x42_u8; 32];
        let layout_1024 = TextLayout {
            kind: ModelKind::Inkling2,
            mtp: true,
            schedule: PrefillChunks::Full(1024),
            source_weights: Some(weights),
            effective_weights: weights,
            bos_sink_guard: false,
        };
        let layout_2048 = TextLayout {
            schedule: PrefillChunks::Full(2048),
            ..layout_1024
        };
        assert_ne!(
            layout_1024.session_cache_domain(weights, Plan::EXACT, true, false),
            layout_2048.session_cache_domain(weights, Plan::EXACT, true, false),
        );
    }

    #[test]
    fn deepseek41_deferred_replay_restores_the_same_decode_frontier() {
        let (fixture, _) = super::deepseek41_fixture::Fixture::new();
        let model = TextModel::load_deepseek41(&fixture.0, 1, None).unwrap();
        let tokens: Vec<u32> = (0..769).map(|i| 9 + i % 101).collect();
        let open = || {
            let mut session = model.session(1024).unwrap();
            session.set_precision_mode(PrecisionMode::Exact);
            session
        };
        let mut uninterrupted = open();
        uninterrupted.start_text_prefill(tokens.clone()).unwrap();
        let mut seed = loop {
            if let Some(seed) = uninterrupted.prefill_step_greedy().unwrap() {
                break seed;
            }
        };

        let mut prefix = open();
        prefix.start_text_prefill(tokens.clone()).unwrap();
        assert_eq!(prefix.prefill_step_greedy().unwrap(), None);
        assert_eq!(prefix.prefill_step_greedy().unwrap(), None);
        let mut blocks = Vec::new();
        let mut anchor = Vec::new();
        prefix.export_snapshot(512, &[256, 512], true, |record| {
            match record {
                SnapshotRecord::Block { bytes, .. } => blocks.push(bytes.to_vec()),
                SnapshotRecord::Anchor { bytes, .. } => anchor.extend_from_slice(bytes),
            }
            true
        }).unwrap();

        let mut restored = open();
        let block_refs: Vec<_> = blocks.iter().map(Vec::as_slice).collect();
        restored.start_text_prefill_restored(tokens, 512, &block_refs, &anchor).unwrap();
        assert_eq!(restored.prefill_step_greedy().unwrap(), None);
        assert_eq!(restored.prefill_step_greedy().unwrap(), Some(seed));
        for _ in 0..8 {
            let expected = uninterrupted.decode(seed).unwrap();
            let actual = restored.decode(seed).unwrap();
            assert_eq!(actual.token_id, expected.token_id);
            assert_eq!(
                actual.logits.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                expected.logits.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
            );
            seed = expected.token_id;
        }
    }

    #[test]
    fn deepseek41_exact_snapshot_restores_across_step_widths_with_the_same_logits() {
        let (fixture, _) = super::deepseek41_fixture::Fixture::new();
        let mut model = TextModel::load_deepseek41_for_test(&fixture.0, 4, None, Some(false)).unwrap();
        let tokens: Vec<u32> = (0..1700).map(|i| 9 + (i * 7) % 101).collect();
        let narrow = [256; 4];
        let wide = [1024, 512, 256, 256];
        fn open(model: &TextModel) -> TextSession<'_> {
            let mut session = model.session(2048).unwrap();
            session.set_precision_mode(PrecisionMode::Exact);
            session
        }
        // Prefill to the first token, then decode eight steps. Return the last chunk widths and every logit.
        let finish = |session: &mut TextSession<'_>| {
            let mut chunks = Vec::new();
            let mut seed = loop {
                let before = session.prefill_remaining();
                let seed = session.prefill_step_greedy().unwrap();
                chunks.push(before - session.prefill_remaining());
                if let Some(seed) = seed {
                    break seed;
                }
            };
            let mut trace = Vec::new();
            for _ in 0..8 {
                let output = session.decode(seed).unwrap();
                trace.push((seed, output.logits.iter().map(|value| value.to_bits()).collect::<Vec<_>>()));
                seed = output.token_id;
            }
            (chunks, trace)
        };
        for (captured, restored, expected_chunks) in [
            (narrow, wide, vec![1024, 164]),
            (wide, narrow, vec![256, 256, 164]),
        ] {
            let widest = captured[0];
            let end = if widest == 256 { 512 } else { 1024 };
            model.deepseek_engram.as_mut().unwrap().step_rows = captured;
            let mut from_zero = open(&model);
            from_zero.start_text_prefill(tokens.clone()).unwrap();
            let (_, expected) = finish(&mut from_zero);
            drop(from_zero);

            let mut prefix = open(&model);
            prefix.start_text_prefill(tokens.clone()).unwrap();
            for _ in 0..end / widest {
                assert_eq!(prefix.prefill_step_greedy().unwrap(), None);
            }
            assert_eq!(prefix.prefill_remaining(), tokens.len() - end);
            let ends: Vec<u64> = (1..=end as u64 / 256).map(|block| block * 256).collect();
            let mut blocks = Vec::new();
            let mut anchor = Vec::new();
            prefix.export_snapshot(end, &ends, true, |record| {
                match record {
                    SnapshotRecord::Block { bytes, .. } => blocks.push(bytes.to_vec()),
                    SnapshotRecord::Anchor { bytes, .. } => anchor.extend_from_slice(bytes),
                }
                true
            }).unwrap();
            drop(prefix);

            model.deepseek_engram.as_mut().unwrap().step_rows = restored;
            let mut session = open(&model);
            let block_refs: Vec<_> = blocks.iter().map(Vec::as_slice).collect();
            session.start_text_prefill_restored(tokens.clone(), end, &block_refs, &anchor).unwrap();
            let (chunks, actual) = finish(&mut session);
            assert_eq!(chunks, expected_chunks, "captured at {widest}");
            assert!(actual == expected, "captured at {widest}: restored logits differ from a prefill from zero");
        }
    }

    #[test]
    fn deepseek41_prefill_chunk_sizes_have_distinct_cache_domains() {
        let weights = [0x43_u8; 32];
        let layout_1024 = TextLayout {
            kind: ModelKind::DeepSeek41,
            mtp: false,
            schedule: PrefillChunks::Full(1024),
            source_weights: Some(weights),
            effective_weights: weights,
            bos_sink_guard: false,
        };
        let layout_2048 = TextLayout { schedule: PrefillChunks::Full(2048), ..layout_1024 };
        let layout_4096 = TextLayout { schedule: PrefillChunks::Full(4096), ..layout_1024 };
        assert_ne!(
            layout_1024.session_cache_domain(weights, Plan::EXACT, false, false),
            layout_2048.session_cache_domain(weights, Plan::EXACT, false, false),
        );
        assert_ne!(
            layout_2048.session_cache_domain(weights, Plan::EXACT, false, false),
            layout_4096.session_cache_domain(weights, Plan::EXACT, false, false),
        );
        assert_ne!(
            layout_1024.session_cache_domain(weights, Plan::EXACT, false, false),
            layout_4096.session_cache_domain(weights, Plan::EXACT, false, false),
        );
    }

    #[test]
    fn deepseek41_bos_sink_guard_isolates_exact_and_auto_cache_domains() {
        let weights = [0x44_u8; 32];
        let guarded = TextLayout {
            kind: ModelKind::DeepSeek41,
            mtp: false,
            schedule: PrefillChunks::Full(2048),
            source_weights: Some(weights),
            effective_weights: weights,
            bos_sink_guard: true,
        };
        let unguarded = TextLayout { bos_sink_guard: false, ..guarded };

        // Even when Plan::EXACT is passed (decode or Sentinel rollback), exact and auto/fast
        // sessions on a guarded checkpoint must never share snapshot identities or cache domains.
        let exact_id = guarded.snapshot_identity_for_mode(Plan::EXACT, PrecisionMode::Exact, false, false);
        let auto_id = guarded.snapshot_identity_for_mode(Plan::EXACT, PrecisionMode::Auto, false, false);
        let fast_id = guarded.snapshot_identity_for_mode(Plan::EXACT, PrecisionMode::Fast, false, false);
        let veryfast_id = guarded.snapshot_identity_for_mode(Plan::EXACT, PrecisionMode::VeryFast, false, false);
        assert_ne!(exact_id, auto_id);
        assert_eq!(auto_id, fast_id);
        assert_ne!(veryfast_id, exact_id);
        assert_ne!(veryfast_id, auto_id);
        assert_ne!(veryfast_id, fast_id);
        assert_ne!(
            guarded.session_cache_domain_for_mode(weights, Plan::EXACT, PrecisionMode::Exact, false, false),
            guarded.session_cache_domain_for_mode(weights, Plan::EXACT, PrecisionMode::Auto, false, false),
        );
        assert_ne!(
            guarded.session_cache_domain_for_mode(weights, Plan::EXACT, PrecisionMode::Auto, false, false),
            guarded.session_cache_domain_for_mode(weights, Plan::EXACT, PrecisionMode::VeryFast, false, false),
        );
        assert_ne!(
            unguarded.session_cache_domain_for_mode(weights, Plan::EXACT, PrecisionMode::Auto, false, false),
            unguarded.session_cache_domain_for_mode(weights, Plan::EXACT, PrecisionMode::VeryFast, false, false),
        );

        // Non-guarded checkpoints keep identical domains across exact and auto on Plan::EXACT.
        assert_eq!(
            unguarded.snapshot_identity_for_mode(Plan::EXACT, PrecisionMode::Exact, false, false),
            unguarded.snapshot_identity_for_mode(Plan::EXACT, PrecisionMode::Auto, false, false),
        );
        assert_eq!(
            unguarded.session_cache_domain_for_mode(weights, Plan::EXACT, PrecisionMode::Exact, false, false),
            unguarded.session_cache_domain_for_mode(weights, Plan::EXACT, PrecisionMode::Auto, false, false),
        );
    }

    #[test]
    fn bailing_manifest_rejects_replaced_or_truncated_embedding_shards() {
        for replace in [false, true] {
            let fixture = bailing_fixture::session_fixture("bailing-shard-change", false, false);
            let manifest = crate::bailing_loader::BailingManifest::inspect(fixture.root(), false).unwrap();
            let previous = PinnedSource::open(fixture.root()).unwrap();
            manifest.verify_source(&previous).unwrap();
            let tensor = &manifest.tensors["model.word_embeddings.weight"];
            if replace {
                let replacement = tensor.path.with_extension("replacement");
                fs::copy(&tensor.path, &replacement).unwrap();
                fs::rename(replacement, &tensor.path).unwrap();
            } else {
                fs::OpenOptions::new().write(true).open(&tensor.path).unwrap()
                    .set_len(tensor.range.end - 1).unwrap();
            }
            let current = PinnedSource::open(fixture.root()).unwrap();
            for source in [&previous, &current] {
                assert!(manifest.verify_source(source).is_err());
                assert!(manifest.open_embedding(source, 0).is_err());
            }
        }
    }

    #[test]
    fn bailing_embedding_stream_and_pressure_eviction_are_bit_exact() {
        const TEST: &str = "text::tests::bailing_embedding_stream_and_pressure_eviction_are_bit_exact";
        if env::var_os("VF_TEST_BAILING_EMBEDDING").is_none() {
            let output = std::process::Command::new(env::current_exe().unwrap())
                .args(["--exact", TEST, "--nocapture"])
                .env("VF_TEST_BAILING_EMBEDDING", "1")
                .env("VESPERFORGE_ENGRAM_STREAM", "auto")
                .env("VESPERFORGE_STREAM_CACHE_MIB", "1")
                .env("VESPERFORGE_MTP", "1")
                .output().unwrap();
            assert_child_passed(&output, TEST);
            return;
        }

        use std::os::unix::fs::FileExt;
        let fixture = bailing_fixture::session_fixture("stream-embedding", false, false);
        let manifest = crate::bailing_loader::BailingManifest::inspect(fixture.root(), true).unwrap();
        let table = manifest.embed_table_bytes();
        assert!(table > 0);
        assert!(manifest.load_peak_bytes_for(true) <= manifest.load_peak_bytes() - table);
        let load = |mode, force, host, limits| {
            GGUF_TEST_MEMORY.set(Some(GgufTestMemory { host, limits, cache_bytes: 1 << 20 }));
            engram_stream::EMBEDDING_TEST_POLICY.set(Some((mode, 1 << 20)));
            let mut model = TextModel::load_bailing_admitted_steps(
                fixture.root(), 2, true, None, None, Some(0), limits, force,
            ).finish().unwrap();
            engram_stream::EMBEDDING_TEST_POLICY.set(None);
            model.ignore_live_host_pressure = true;
            model
        };
        let resident = load(StreamMode::Auto, false, 64 << 30, [48 << 30, 48 << 30, 1, 0]);
        let streamed = load(StreamMode::Always, false, 14 << 30, [5 << 30, 5 << 30, 1, 0]);
        let evicted = load(StreamMode::Auto, false, 14 << 30, [5 << 30, 5 << 30, 1, 0]);
        let never = load(StreamMode::Never, true, 64 << 30, [48 << 30, 48 << 30, 1, 0]);
        assert!(never.text_embedding.is_none());
        assert_eq!(never.resident_weight_bytes(), resident.resident_weight_bytes());
        assert_eq!(never.evict_resident_tables_bytes().unwrap(), 0);
        assert_eq!(resident.resident_table_bytes(), table);
        assert_eq!(streamed.streamed_table_bytes(), table);
        assert_eq!(resident.loaded_weight_bytes, streamed.loaded_weight_bytes);
        assert_eq!(resident.resident_weight_bytes() - streamed.resident_weight_bytes(), table);

        fn open(model: &TextModel) -> TextSession<'_> {
            let mut session = model.session(512).unwrap();
            session.set_precision_mode(PrecisionMode::Exact);
            session.set_scheduled_plan(Plan::EXACT).unwrap();
            session.enable_mtp().unwrap();
            session
        }
        let digest = |model| {
            let mut session = open(model);
            session.start_text_prefill((0..257).map(|i| 1 + i % 7).collect()).unwrap();
            session.pending_prefill.as_mut().unwrap().schedule = PrefillChunks::Full(256);
            assert!(session.prefill_step_greedy().unwrap().is_none());
            let mut digest = None;
            session.export_snapshot(256, &[], true, |record| {
                if let SnapshotRecord::Anchor { bytes, .. } = record {
                    digest = Some(u64::from_le_bytes(bytes[8..16].try_into().unwrap()));
                }
                true
            }).unwrap();
            digest.unwrap()
        };
        let expected_digest = digest(&resident);
        assert_eq!(digest(&streamed), expected_digest);
        let mut sessions = [&resident, &streamed, &evicted].map(open);
        let mut seed = 0;
        for step in 0..4 {
            if step == 2 {
                evicted.probe_resident_tables(true, 1, 0, || Some((1, 2)), || None).unwrap();
                assert_eq!(evicted.resident_table_bytes(), 0);
                assert_eq!(evicted.take_evicted_table_bytes(), table);
                assert_eq!(evicted.resident_weight_bytes(), streamed.resident_weight_bytes());
                assert_eq!(digest(&evicted), expected_digest);
            }
            let outputs = sessions.each_mut().map(|session| {
                let token = if step == 0 {
                    session.prefill_capture(&[1, 7, 1, 8, 3, 5], 0).unwrap()
                } else {
                    session.decode_greedy_capture(seed, 0).unwrap()
                };
                let logits = session.take_captured_logits(0).unwrap();
                assert!(logits.iter().all(|v| v.is_finite()));
                (token, logits.into_iter().map(f32::to_bits).collect::<Vec<_>>())
            });
            assert_eq!(outputs[0], outputs[1]);
            assert_eq!(outputs[0], outputs[2]);
            seed = outputs[0].0;
        }
        let drafts = sessions.each_mut().map(|session| session.mtp_draft(seed).unwrap());
        assert_eq!(drafts, [drafts[0]; 3]);
        let steps = sessions.each_mut().map(|session| session.mtp_verify(seed, drafts[0], 2).unwrap());
        for step in &steps[1..] {
            assert_eq!(step.committed(), steps[0].committed());
            assert_eq!(step.proposal(), steps[0].proposal());
        }
        let batch_trace = |model| {
            let (mut a, mut b) = (open(model), open(model));
            let ta = a.prefill(&[1, 2, 3, 4]).unwrap().token_id;
            let tb = b.prefill(&[5, 8, 7, 1, 5]).unwrap().token_id;
            let drafts = model.mtp_draft_batch(&mut [(&mut a, ta), (&mut b, tb)]).unwrap();
            let steps = model.mtp_verify_batch(&mut [
                (&mut a, ta, drafts[0], 2), (&mut b, tb, drafts[1], 2),
            ]).unwrap();
            [a, b].into_iter().zip(steps).map(|(mut lane, step)| {
                let readout = lane.decode(step.proposal().unwrap_or(1)).unwrap();
                (step.committed().to_vec(), step.proposal(),
                    readout.logits.into_iter().map(f32::to_bits).collect::<Vec<_>>())
            }).collect::<Vec<_>>()
        };
        let expected_batch = batch_trace(&resident);
        for model in [&streamed, &evicted, &never] {
            assert_eq!(batch_trace(model), expected_batch);
        }
        assert!(open(&streamed).prefill(&[streamed.vocab_size() as u32]).is_err());
        assert!(open(&streamed).prefill(&[u32::MAX]).is_err());

        let tensor = &manifest.tensors["model.word_embeddings.weight"];
        let file = fs::OpenOptions::new().write(true).open(&tensor.path).unwrap();
        file.write_all_at(&[0xa5], tensor.range.start).unwrap();
        assert!(resident.evict_resident_tables_bytes().is_err());
        assert_eq!(resident.resident_table_bytes(), table);
        assert!(open(&streamed).prefill(&[1, 2]).is_err());
        assert!(open(&evicted).prefill(&[1, 2]).is_err());

        let tied = bailing_fixture::session_fixture("tied-embedding", false, false);
        let mut config: serde_json::Value = read_json(&tied.root().join("config.json")).unwrap();
        config["text_config"]["tie_word_embeddings"] = serde_json::Value::Bool(true);
        tied.write_config(&config);
        let tied_model = TextModel::load_bailing_admitted_steps(
            tied.root(), 1, true, None, None, Some(0), [5 << 30, 5 << 30, 1, 0], true,
        ).finish().unwrap();
        assert!(tied_model.text_embedding.is_none());
        assert_eq!(tied_model.streamed_table_bytes(), 0);
        assert_eq!(tied_model.evict_resident_tables_bytes().unwrap(), 0);
        GGUF_TEST_MEMORY.set(None);
    }

    #[test]
    fn bailing_snapshot_identity_includes_version_byte_2_without_ragged_collision() {
        let weights = [0x55_u8; 32];
        let legacy_no_version = TextLayout {
            kind: ModelKind::Qwen27,
            mtp: true,
            schedule: PrefillChunks::Full(1024),
            source_weights: Some(weights),
            effective_weights: weights,
            bos_sink_guard: false,
        };
        let bailing = TextLayout { kind: ModelKind::Bailing, ..legacy_no_version };
        let legacy_ragged = legacy_no_version.snapshot_identity_with_qsa_override(Plan::EXACT, true, true, None);
        let bailing_canon = bailing.snapshot_identity_with_qsa_override(Plan::EXACT, true, false, None);
        let bailing_ragged = bailing.snapshot_identity_with_qsa_override(Plan::EXACT, true, true, None);
        assert_eq!(bailing_canon.last().copied(), Some(BAILING_SNAPSHOT_VERSION));
        assert_ne!(bailing_canon, legacy_ragged);
        assert_ne!(bailing_canon, bailing_ragged);
        assert_eq!(bailing_ragged.last().copied(), Some(1));
    }

    #[test]
    fn inkling2_snapshot_identity_includes_format_version_byte() {
        let weights = [0x33_u8; 32];
        let base = TextLayout {
            kind: ModelKind::Qwen27,
            mtp: true,
            schedule: PrefillChunks::Full(1024),
            source_weights: Some(weights),
            effective_weights: weights,
            bos_sink_guard: false,
        };
        let inkling = TextLayout { kind: ModelKind::Inkling2, ..base };
        let base_id = base.snapshot_identity_with_qsa_override(Plan::EXACT, true, false, None);
        let inkling_id = inkling.snapshot_identity_with_qsa_override(Plan::EXACT, true, false, None);
        assert_eq!(inkling_id.len(), base_id.len() + 1);
        assert_eq!(&inkling_id[..base_id.len()], base_id.as_slice());
        assert_eq!(inkling_id[base_id.len()], INKLING2_SNAPSHOT_VERSION);
    }

    #[test]
    fn nemochonk_snapshot_identity_includes_format_version_byte() {
        let weights = [0x44_u8; 32];
        let base = TextLayout {
            kind: ModelKind::Qwen27,
            mtp: false,
            schedule: PrefillChunks::Full(1024),
            source_weights: Some(weights),
            effective_weights: weights,
            bos_sink_guard: false,
        };
        let nemochonk = TextLayout { kind: ModelKind::NemoChonk, ..base };
        let base_id = base.snapshot_identity_with_qsa_override(Plan::EXACT, false, false, None);
        let nc_id = nemochonk.snapshot_identity_with_qsa_override(Plan::EXACT, false, false, None);
        let nc_ragged = nemochonk.snapshot_identity_with_qsa_override(Plan::EXACT, false, true, None);
        assert_eq!(nc_id.len(), base_id.len() + 1);
        assert_eq!(&nc_id[..base_id.len()], base_id.as_slice());
        assert_eq!(nc_id[base_id.len()], NEMOCHONK_SNAPSHOT_VERSION);
        assert_ne!(nc_id, nc_ragged);
    }

    #[test]
    fn inkling2_prompt_positions_are_linear_1d_and_validate_spans() {
        let (pos_mrope, next_mrope, native_mrope) = prompt_positions(6, &[], 2, true).unwrap();
        let (pos_1d, next_1d, native_1d) = prompt_positions(6, &[], 2, false).unwrap();
        assert_eq!(pos_mrope, pos_1d);
        assert_eq!(next_mrope, 6);
        assert_eq!(next_1d, 6);
        assert!(native_mrope.is_empty() && native_1d.is_empty());

        let (owned_pos, owned_next, owned_native) = prompt_positions_owned(10, &[], 2, false).unwrap();
        assert_eq!(owned_next, 10);
        assert!(owned_native.is_empty());
        for (i, p) in owned_pos.iter().enumerate() {
            assert_eq!(*p, [i as i32; 3]);
        }
    }

    #[test]
    fn inkling2_multimodal_chunked_prefill_matches_oneshot_zero_ulp() {
        use crate::text_engine::{Device, MediaAttachment, ModelDevice, Readout, SessionOpen};
        use crate::vision::{DecodedImageInput, VisionEncoder, VisionSpec};
        use std::io::Write;

        struct TempDir(PathBuf);
        impl Drop for TempDir {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }

        fn f32_to_bf16(v: f32) -> u16 {
            (v.to_bits() >> 16) as u16
        }

        let root_path = std::env::temp_dir().join(format!(
            "vf-inkling2-mm-chunk-parity-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root_path);
        fs::create_dir_all(&root_path).unwrap();
        let _dir_guard = TempDir(root_path.clone());
        let root = root_path.as_path();

        let d = 128usize;
        let vh = 1024usize;
        let vi = 4096usize;
        fs::write(
            root.join("config.json"),
            r#"{
                "model_type": "inkling2_loop",
                "image_token_id": 110,
                "text_config": { "hidden_size": 128 },
                "vision_config": {
                    "model_type": "inkling2_vision",
                    "num_hidden_layers": 1,
                    "hidden_size": 1024,
                    "mlp_ratio": 4.0,
                    "num_attention_heads": 16,
                    "native_patch_size": 20,
                    "adapter_merge_size": 2,
                    "posemb_grid_size": 32,
                    "projection_hidden_dim": 4096,
                    "text_hidden_size": 128,
                    "layer_norm_eps": 1e-5,
                    "rope_theta": 10000.0,
                    "projector_bias": false
                }
            }"#,
        )
        .unwrap();

        let mut specs: Vec<(String, Vec<usize>, f32, f32)> = Vec::new();
        let mut add = |name: &str, shape: Vec<usize>, scale: f32, bias: f32| {
            specs.push((name.to_string(), shape, scale, bias));
        };
        add("model.visual.backbone.embeddings.class_embedding", vec![vh], 0.05, 0.01);
        add("model.visual.backbone.embeddings.cls_position_embedding", vec![vh], 0.04, -0.02);
        add("model.visual.backbone.embeddings.patch_embedding.weight", vec![vh, 1200], 0.02, 0.0);
        add("model.visual.backbone.embeddings.position_embedding", vec![1024, vh], 0.03, 0.0);
        add("model.visual.backbone.ln_pre.weight", vec![vh], 0.05, 1.0);
        add("model.visual.backbone.ln_pre.bias", vec![vh], 0.01, 0.0);
        let lp = "model.visual.backbone.layers.0";
        add(&format!("{lp}.ln_1.weight"), vec![vh], 0.05, 1.0);
        add(&format!("{lp}.ln_1.bias"), vec![vh], 0.01, 0.0);
        add(&format!("{lp}.ln_2.weight"), vec![vh], 0.05, 1.0);
        add(&format!("{lp}.ln_2.bias"), vec![vh], 0.01, 0.0);
        add(&format!("{lp}.ls_1.gamma"), vec![vh], 0.1, 0.9);
        add(&format!("{lp}.ls_2.gamma"), vec![vh], 0.1, 0.9);
        add(&format!("{lp}.self_attn.q_proj.weight"), vec![vh, vh], 0.02, 0.0);
        add(&format!("{lp}.self_attn.q_proj.bias"), vec![vh], 0.01, 0.0);
        add(&format!("{lp}.self_attn.k_proj.weight"), vec![vh, vh], 0.02, 0.0);
        add(&format!("{lp}.self_attn.k_proj.bias"), vec![vh], 0.01, 0.0);
        add(&format!("{lp}.self_attn.v_proj.weight"), vec![vh, vh], 0.02, 0.0);
        add(&format!("{lp}.self_attn.v_proj.bias"), vec![vh], 0.01, 0.0);
        add(&format!("{lp}.self_attn.out_proj.weight"), vec![vh, vh], 0.02, 0.0);
        add(&format!("{lp}.self_attn.out_proj.bias"), vec![vh], 0.01, 0.0);
        add(&format!("{lp}.mlp.c_fc.weight"), vec![vi, vh], 0.02, 0.0);
        add(&format!("{lp}.mlp.c_fc.bias"), vec![vi], 0.01, 0.0);
        add(&format!("{lp}.mlp.c_proj.weight"), vec![vh, vi], 0.02, 0.0);
        add(&format!("{lp}.mlp.c_proj.bias"), vec![vh], 0.01, 0.0);
        add("model.visual.proj_in.weight", vec![vi, vi], 0.015, 0.0);
        add("model.visual.proj_out.weight", vec![d, vi], 0.015, 0.0);

        let shard = root.join("vision.safetensors");
        {
            let mut header = serde_json::Map::new();
            let mut offset = 0u64;
            for (name, shape, _, _) in &specs {
                let elems: u64 = shape.iter().map(|&x| x as u64).product();
                let end = offset + elems * 2;
                header.insert(
                    name.clone(),
                    serde_json::json!({ "dtype": "BF16", "shape": shape, "data_offsets": [offset, end] }),
                );
                offset = end;
            }
            let mut hbytes = serde_json::Value::Object(header).to_string().into_bytes();
            while hbytes.len() % 8 != 0 {
                hbytes.push(b' ');
            }
            let mut out = std::io::BufWriter::with_capacity(1 << 20, fs::File::create(&shard).unwrap());
            out.write_all(&(hbytes.len() as u64).to_le_bytes()).unwrap();
            out.write_all(&hbytes).unwrap();
            for (idx, (_, shape, scale, bias)) in specs.iter().enumerate() {
                let elems: usize = shape.iter().product();
                let period = elems.min(4096);
                let mut pat = Vec::with_capacity(period * 2);
                let mut seed = 9001u32 + idx as u32;
                for _ in 0..period {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let u = ((seed >> 8) & 0xFFFF) as f32 / 32768.0 - 1.0;
                    pat.extend_from_slice(&f32_to_bf16(*bias + u * *scale).to_le_bytes());
                }
                let mut left = elems;
                while left > 0 {
                    let take = left.min(period);
                    out.write_all(&pat[..take * 2]).unwrap();
                    left -= take;
                }
            }
            out.flush().unwrap();
        }

        let vis_spec = VisionSpec::load(root).unwrap();
        assert_eq!(vis_spec.flavor(), crate::vision::VisionFlavor::Inkling2);
        let vision = VisionEncoder::from_spec(&vis_spec).unwrap();
        let model = TextModel::synthetic_inkling2_for_test(false);
        assert!(!model.uses_mrope());

        // 160x80 RGB image -> 4x2 = 8 Inkling-2 cells (grid_thw = [1, 4, 8], rows = 8).
        let (img_w, img_h) = (160usize, 80usize);
        let mut img_rgb = vec![0u8; img_w * img_h * 3];
        for y in 0..img_h {
            for x in 0..img_w {
                let off = (y * img_w + x) * 3;
                img_rgb[off] = ((x * 5 + y * 3) & 0xFF) as u8;
                img_rgb[off + 1] = ((x * 7 ^ y * 11) & 0xFF) as u8;
                img_rgb[off + 2] = ((x + y * 13) & 0xFF) as u8;
            }
        }
        let img_input = DecodedImageInput {
            width: img_w,
            height: img_h,
            rgb: Arc::from(img_rgb),
            sha256: [0xA5u8; 32],
            grid_thw: [1, 4, 8],
            rows: 8,
            is_video: false,
        };
        let img_emb = Arc::new(
            vision
                .encode_prepared(&vis_spec.preprocess_resized(&img_input).unwrap())
                .unwrap(),
        );

        // 26-token prompt: 10 prefix text + 8 image pads (10..18) + 8 trailing text.
        let mut prompt: Vec<u32> = (1..=26u32).map(|t| (t * 7) % 100).collect();
        for tok in &mut prompt[10..18] {
            *tok = 110;
        }

        // Reference: oneshot multimodal prefill + 2 decode steps.
        let mut ref_session = model.session(256).unwrap();
        ref_session.set_precision_mode(PrecisionMode::Exact);
        ref_session.set_scheduled_plan(Plan::EXACT).unwrap();
        let ref_span = [VisionSpan {
            embedding: &img_emb,
            offset: 10,
        }];
        let ref_first = ref_session
            .prefill_with_vision(&prompt, &ref_span)
            .unwrap()
            .token_id;
        assert_eq!(ref_session.next_position, 26);

        // Device path: ModelDevice::open -> 4-chunk Full(8) prefill (pure text, cross-image,
        // image tail + text, trailing text) -> Device::decode 2 steps.
        let mut device = ModelDevice::with_vision(&model, Some(vision));
        device
            .open(
                0,
                SessionOpen {
                    prompt: prompt.clone(),
                    context: Some(256),
                    plan: Plan::EXACT,
                    mode: PrecisionMode::Exact,
                    mtp: false, dflash2: false,
                    stop_ids: Vec::new(),
                    snapshots: None,
                    media: vec![MediaAttachment {
                        input: Arc::new(img_input),
                        offset: 10,
                        first_row: 0,
                        rows: 8,
                    }],
                    qsa_paging: Default::default(),
                },
            )
            .unwrap();
        device
            .lane_session_mut(0)
            .pending_prefill
            .as_mut()
            .unwrap()
            .schedule = PrefillChunks::Full(8);
        let greedy = Readout {
            spec: SamplingSpec::default(),
            mask: None,
        };
        assert_eq!(device.prefill(0, &greedy).unwrap(), None); // Chunk 1: 0..8 pure text
        assert!(device.facts(0).has_media);
        assert_eq!(device.prefill(0, &greedy).unwrap(), None); // Chunk 2: 8..16 cross-image seam
        assert_eq!(device.prefill(0, &greedy).unwrap(), None); // Chunk 3: 16..24 image tail + text
        assert!(device.prefill_cohort(&[0], std::slice::from_ref(&greedy))[0].is_err());
        let dev_first = device.prefill(0, &greedy).unwrap().expect("Chunk 4 finishes prefill");
        assert_eq!(dev_first, ref_first);
        let facts = device.facts(0);
        assert_eq!(device.lane_session(0).consumed, 26);
        assert_eq!(device.lane_session(0).next_position, 26);
        assert!(!facts.copy_ready);

        // Two Device::decode steps match oneshot reference token-for-token.
        let mut tok = ref_first;
        for step in 0..2 {
            let ref_next = ref_session.decode(tok).unwrap().token_id;
            let dev_out = device.decode(&[(0, tok)]);
            let dev_next = dev_out[0].as_ref().copied().unwrap();
            assert_eq!(dev_next, ref_next, "Inkling-2 Device::decode step {step} mismatch");
            tok = ref_next;
        }
        assert_eq!(device.lane_session(0).next_position, 28);

        // Logit-level 0-ULP verification via compare_captured across chunked vs oneshot + 2 decode steps.
        let mut ref2 = model.session(256).unwrap();
        ref2.set_precision_mode(PrecisionMode::Exact);
        ref2.set_scheduled_plan(Plan::EXACT).unwrap();
        assert_eq!(ref2.prefill_with_vision(&prompt, &ref_span).unwrap().token_id, ref_first);

        let mut chk = model.session(256).unwrap();
        chk.set_precision_mode(PrecisionMode::Exact);
        chk.set_scheduled_plan(Plan::EXACT).unwrap();
        chk.start_multimodal_prefill(
            prompt,
            vec![OwnedVisionSpan {
                embedding: Arc::clone(&img_emb),
                offset: 10,
                first_row: 0,
                rows: 8,
                grid_thw: [1, 4, 8],
            }],
        )
        .unwrap();
        chk.pending_prefill.as_mut().unwrap().schedule = PrefillChunks::Full(8);
        let mut got_first = None;
        while got_first.is_none() {
            got_first = chk.prefill_step_sampled(&SamplingSpec::default(), None).unwrap();
        }
        assert_eq!(got_first, Some(ref_first));
        assert_eq!(chk.next_position, 26);

        let mut ctok = ref_first;
        for step in 0..2 {
            let r = ref2.decode_greedy_capture(ctok, 0).unwrap();
            let d_tok = chk.decode_greedy_capture(ctok, 1).unwrap();
            assert_eq!(d_tok, r, "chunked decode step {step} token mismatch");
            let stats = TextSession::compare_captured(&mut ref2, &mut chk, Some(r)).unwrap();
            assert_eq!(stats.finite, 1);
            assert_eq!(stats.kl_full, 0.0, "Inkling-2 decode step {step} KL must be 0.0 (0-ULP)");
            assert_eq!(stats.exact_margin.to_bits(), stats.cand_margin.to_bits());
            assert_eq!(stats.nll_exact.to_bits(), stats.nll_cand.to_bits());
            ctok = r;
        }
    }

    /// The tokens of a `draft_run` and the cohort steps that produced them.
    #[derive(Default)]
    struct DraftRun {
        tokens: Vec<Vec<u32>>,
        undrafted: u64, // Steps in which no lane had a draft.
        mixed: u64,     // Steps in which only some lanes had a draft.
    }

    /// Decode `sessions` until each lane holds `len` tokens after `first`. One session uses copy or
    /// DSpark steps. More sessions use cohort steps, and a spare session joins the last lane.
    fn draft_run<'model>(
        model: &'model TextModel, sessions: &mut [TextSession<'model>], first: &[u32], len: usize,
    ) -> DraftRun {
        let alone = sessions.len() == 1;
        let mut spare = model.session(256).unwrap();
        let mut spare_token = spare.prefill(&copy_prompt(model, 0)).unwrap().token_id;
        let mut run = DraftRun { tokens: first.iter().map(|&token| vec![token]).collect(), ..DraftRun::default() };
        while run.tokens.iter().any(|tokens| tokens.len() <= len) {
            let mut lanes: Vec<_> = sessions
                .iter_mut()
                .zip(&run.tokens)
                .filter(|(_, tokens)| tokens.len() <= len)
                .map(|(session, tokens)| (session, *tokens.last().unwrap(), len + 1 - tokens.len()))
                .collect();
            let live = lanes.len();
            let committed: Vec<Vec<u32>> = if alone {
                let (session, token, room) = &mut lanes[0];
                vec![session.copy_step(*token, *room).unwrap().committed().to_vec()]
            } else {
                if live == 1 {
                    lanes.push((&mut spare, spare_token, 1));
                }
                let mut steps = model.decode_copy_batch(&mut lanes).unwrap();
                if live == 1 {
                    spare_token = steps.pop().unwrap().committed()[0];
                }
                let drafted = steps.iter().filter(|step| step.verify_rows() > 1).count();
                run.undrafted += u64::from(drafted == 0);
                run.mixed += u64::from(drafted > 0 && drafted < live);
                steps.iter().map(|step| step.committed().to_vec()).collect()
            };
            let unfinished = run.tokens.iter_mut().filter(|tokens| tokens.len() <= len);
            unfinished.zip(committed).for_each(|(tokens, step)| tokens.extend(step));
        }
        run
    }

    #[test]
    fn inkling2_history_copies_keep_greedy_tokens_across_widths_and_rollback() {
        check_history_copies(&TextModel::synthetic_inkling2_for_test(true));
    }

    #[test]
    fn ernie55_history_copies_keep_greedy_tokens_across_widths_and_rollback() {
        check_history_copies(&TextModel::synthetic_ernie55_for_test(true));
    }

    fn copy_prompt(model: &TextModel, lane: u32) -> Vec<u32> {
        (1..=24u32).map(|t| (t * 7 + lane * 31) % (model.vocab_size as u32 - 40)).collect()
    }

    fn check_history_copies(model: &TextModel) {
        const LEN: usize = 160;
        let prompt = |lane: u32| copy_prompt(model, lane);
        let expected: Vec<Vec<u32>> = (0..4)
            .map(|lane| {
                let mut plain = model.session(256).unwrap();
                let mut tokens = vec![plain.prefill(&prompt(lane)).unwrap().token_id];
                while tokens.len() <= LEN {
                    tokens.push(plain.decode(*tokens.last().unwrap()).unwrap().token_id);
                }
                tokens
            })
            .collect();

        for width in 1..=4usize {
            let mut sessions = Vec::new();
            for lane in 0..width {
                let mut session = model.session(256).unwrap();
                assert_eq!(session.prefill(&prompt(lane as u32)).unwrap().token_id, expected[lane][0]);
                sessions.push(session);
            }
            let first: Vec<u32> = expected[..width].iter().map(|tokens| tokens[0]).collect();
            let half = LEN / 2;
            let got = draft_run(model, &mut sessions, &first, half).tokens;
            for lane in 0..width {
                assert_eq!(got[lane], expected[lane][..=half], "W={width} lane {lane}");
                let stats = sessions[lane].history_copy_stats().unwrap();
                assert!(stats.steps > 0, "W={width} lane {lane} copied nothing");
                assert!(stats.accepted <= stats.draft_tokens);
                let dspark = sessions[lane].dspark_stats();
                let drafted = stats.committed + dspark.committed;
                match (model.kind(), width) {
                    // A lane skips DSpark only when one token is left.
                    (ModelKind::Ernie55, _) => {
                        assert!((half as u64 - 1..=half as u64).contains(&drafted));
                        assert!(dspark.steps > 0, "W={width} lane {lane} ran no DSpark");
                    }
                    _ => assert_eq!(drafted, half as u64, "each committed token belongs to one drafter"),
                }
            }

            // Discard a stretch of decode, then decode the same stretch again.
            let ids: Vec<_> = sessions.iter_mut().map(|session| session.savepoint().unwrap()).collect();
            let anchors: Vec<u32> = got.iter().map(|tokens| *tokens.last().unwrap()).collect();
            let mut steps = Vec::new();
            for pass in 0..2 {
                let tail = draft_run(model, &mut sessions, &anchors, LEN - half).tokens;
                for lane in 0..width {
                    assert_eq!(tail[lane], expected[lane][half..], "W={width} lane {lane} pass {pass}");
                }
                steps.push(sessions.iter().map(|s| s.history_copy_stats().unwrap().steps).collect::<Vec<_>>());
                if pass == 0 {
                    for (session, id) in sessions.iter_mut().zip(&ids) {
                        session.rollback(*id).unwrap();
                    }
                }
            }
            assert!(
                steps[0].iter().zip(&steps[1]).all(|(before, after)| after > before),
                "W={width} stopped copying after a rollback: {steps:?}"
            );
        }
    }

    #[test]
    fn sampled_and_masked_rows_never_copy_and_stay_in_the_copy_history() {
        for model in [TextModel::synthetic_inkling2_for_test(true), TextModel::synthetic_ernie55_for_test(true)] {
            let mut plain = model.session(256).unwrap();
            let mut copied = model.session(256).unwrap();
            let first = plain.prefill(&copy_prompt(&model, 0)).unwrap().token_id;
            assert_eq!(copied.prefill(&copy_prompt(&model, 0)).unwrap().token_id, first);
            let greedy = |session: &mut TextSession<'_>, mut token: u32, count: usize| -> Vec<u32> {
                let mut tokens = vec![token];
                for _ in 0..count {
                    token = session.decode(token).unwrap().token_id;
                    tokens.push(token);
                }
                tokens
            };
            let expected = greedy(&mut plain, first, 80);
            let got = draft_run(&model, std::slice::from_mut(&mut copied), &[first], 80).tokens.remove(0);
            assert_eq!(got, expected);
            let before = copied.history_copy_stats().unwrap();
            assert!(before.steps > 0, "{:?} copied nothing", model.kind());

            let sampling = SamplingSpec { temperature: 0.8, seed: 7, ..SamplingSpec::default() };
            let even = vec![0x5555_5555u32; model.vocab_size.div_ceil(32)];
            let mut token = expected[80];
            for (spec, mask) in [(&sampling, None), (&SamplingSpec::default(), Some(even.as_slice()))] {
                for _ in 0..8 {
                    let next = plain.decode_sampled(token, spec, mask, None).unwrap();
                    assert_eq!(copied.decode_sampled(token, spec, mask, None).unwrap(), next);
                    assert!(mask.is_none() || next % 2 == 0);
                    token = next;
                }
            }
            assert_eq!(copied.history_copy_stats().unwrap(), before, "{:?}", model.kind());

            let expected = greedy(&mut plain, token, 80);
            let got = draft_run(&model, std::slice::from_mut(&mut copied), &[token], 80).tokens.remove(0);
            assert_eq!(got, expected);
            assert!(copied.history_copy_stats().unwrap().steps > before.steps, "{:?} stopped copying", model.kind());
        }
    }

    #[test]
    fn ernie55_without_dspark_neither_copies_nor_changes_greedy_tokens() {
        let run = |with_dspark: bool| {
            let model = TextModel::synthetic_ernie55_for_test(with_dspark);
            let mut session = model.session(256).unwrap();
            let mut tokens = vec![session.prefill(&copy_prompt(&model, 0)).unwrap().token_id];
            assert_eq!(session.copy_ready(), with_dspark);
            while tokens.len() <= 160 {
                tokens.push(session.decode(*tokens.last().unwrap()).unwrap().token_id);
            }
            assert_eq!(session.history_copy_stats(), Some(HistoryCopyStats::default()));
            tokens
        };
        assert_eq!(run(false), run(true));
    }

    #[test]
    fn copy_switch_keeps_greedy_tokens_and_reset_isolates_history() {
        const CHILD: &str = "VESPERFORGE_TEST_COPY_SWITCH";
        const LEN: usize = 160;
        // One lane of a run: its model, cohort width, copy steps, DSpark steps and tokens.
        type Lane = (bool, usize, u64, u64, Vec<u32>);
        if std::env::var_os(CHILD).is_none() {
            // A session reads the switch when it is created, so each setting gets its own process.
            let run = |copy: &str, batch_propose: &str| -> (Vec<Lane>, [u64; 2]) {
                let output = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", "text::tests::copy_switch_keeps_greedy_tokens_and_reset_isolates_history",
                           "--nocapture"])
                    .env(CHILD, "1")
                    .env("VESPERFORGE_COPY_DRAFT", copy)
                    .env("VESPERFORGE_ERNIE55_BATCH_PROPOSE", batch_propose)
                    .output()
                    .unwrap();
                let stdout = String::from_utf8_lossy(&output.stdout);
                let stderr = String::from_utf8_lossy(&output.stderr);
                assert!(output.status.success(), "{stdout}\n{stderr}");
                assert!(stdout.contains("1 passed"), "child test did not run\n{stdout}\n{stderr}");
                let line = stderr.lines().find_map(|line| line.strip_prefix("copy switch ")).expect("child result");
                serde_json::from_str(line).unwrap()
            };
            let (on, _) = run("1", "1");
            let (off, _) = run("0", "1");
            let (on_serial, [undrafted, mixed]) = run("1", "0");
            let (off_serial, [off_undrafted, off_mixed]) = run("0", "0");
            assert!(undrafted > 0 && mixed > 0, "the serial cohort must miss in all lanes and in one lane");
            assert!(off_undrafted > 0 && off_mixed == 0, "a serial cohort without copies must decode one row per lane");
            assert_eq!(on.len(), off.len());
            let ernie_wide: Vec<&Lane> = on.iter().filter(|&&(ernie55, width, ..)| ernie55 && width > 1).collect();
            assert_eq!(ernie_wide.len(), on_serial.len());
            assert_eq!(ernie_wide.len(), off_serial.len());
            for (on, off) in on.iter().zip(&off) {
                let &(ernie55, width, copies, _dspark, ref tokens) = on;
                let &(_, _, off_copies, off_dspark, ref off_tokens) = off;
                let lane = format!("ernie55={ernie55} W={width}");
                assert_eq!(tokens, off_tokens, "{lane}");
                assert!(copies > 0, "{lane} must copy by default");
                assert_eq!(off_copies, 0, "{lane} must not copy when the switch is off");
                assert!(off_dspark > 0, "{lane} must fall back to DSpark");
            }
            for ((on, on_s), off_s) in ernie_wide.into_iter().zip(&on_serial).zip(&off_serial) {
                let &(ernie55, width, _, _, ref tokens) = on;
                let &(s_ernie55, s_width, s_copies, s_dspark, ref s_tokens) = on_s;
                let &(off_s_ernie55, off_s_width, off_s_copies, off_s_dspark, ref off_s_tokens) = off_s;
                let lane = format!("ernie55={ernie55} W={width}");
                assert_eq!((s_ernie55, s_width), (ernie55, width), "{lane} serial");
                assert_eq!((off_s_ernie55, off_s_width), (ernie55, width), "{lane} off serial");
                assert_eq!(tokens, s_tokens, "{lane} serial");
                assert_eq!(tokens, off_s_tokens, "{lane} off serial");
                assert!(s_copies > 0, "{lane} serial must copy by default");
                assert_eq!(off_s_copies, 0, "{lane} serial must not copy when the switch is off");
                assert_eq!([s_dspark, off_s_dspark], [0, 0], "{lane} runs no DSpark when batch propose is off");
            }
            return;
        }

        fn run<'model>(
            model: &'model TextModel, sessions: &mut [TextSession<'model>], prompts: &[u32],
        ) -> (Vec<Lane>, [u64; 2]) {
            let first: Vec<u32> = sessions
                .iter_mut()
                .zip(prompts)
                .map(|(session, &lane)| session.prefill(&copy_prompt(model, lane)).unwrap().token_id)
                .collect();
            let run = draft_run(model, sessions, &first, LEN);
            let ernie55 = model.kind() == ModelKind::Ernie55;
            let lanes = sessions
                .iter()
                .zip(run.tokens)
                .map(|(session, tokens)| {
                    let copies = session.history_copy_stats().unwrap().steps;
                    (ernie55, prompts.len(), copies, session.dspark_stats().steps, tokens)
                })
                .collect();
            (lanes, [run.undrafted, run.mixed])
        }

        let mut lanes: Vec<Lane> = Vec::new();
        let mut cohort = [0; 2];
        if std::env::var("VESPERFORGE_ERNIE55_BATCH_PROPOSE").ok().as_deref() == Some("0") {
            let model = TextModel::synthetic_ernie55_for_test(true);
            for prompts in [vec![0, 1], vec![1, 0]] {
                let mut sessions: Vec<_> = (0..prompts.len()).map(|_| model.session(256).unwrap()).collect();
                let fresh = run(&model, &mut sessions, &prompts);
                cohort = fresh.1;
                lanes.extend(fresh.0);
            }
        } else {
            for model in [TextModel::synthetic_inkling2_for_test(true), TextModel::synthetic_ernie55_for_test(true)] {
                // Each prefill resets the reused sessions, which must then match new ones.
                for cases in [vec![vec![0], vec![1], vec![0]], vec![vec![0, 1], vec![1, 0]]] {
                    let sessions = || (0..cases[0].len()).map(|_| model.session(256).unwrap()).collect::<Vec<_>>();
                    let mut reused = sessions();
                    for prompts in &cases {
                        let fresh = run(&model, &mut sessions(), prompts);
                        assert_eq!(run(&model, &mut reused, prompts), fresh, "{:?} {prompts:?} after a reset", model.kind());
                        if model.kind() == ModelKind::Ernie55 && prompts.len() > 1 {
                            cohort = fresh.1;
                        }
                        lanes.extend(fresh.0);
                    }
                }
            }
        }
        eprintln!("copy switch {}", serde_json::to_string(&(lanes, cohort)).unwrap());
    }

    /// A small DeepSeek-V4.1 checkpoint with a vision tower and one encoded image of eight rows.
    struct DeepSeekVisionFixture {
        fixture: super::deepseek41_fixture::Fixture,
        image_token_id: u32,
        vision: crate::vision::VisionEncoder,
        img_input: crate::vision::DecodedImageInput,
        img_emb: Arc<ImageEmbedding>,
    }

    fn deepseek41_vision_fixture() -> DeepSeekVisionFixture {
        use std::io::Write;
        use crate::vision::{DecodedImageInput, VisionEncoder, VisionSpec};

        let (fixture, _) = super::deepseek41_fixture::Fixture::new();
        let root = &fixture.0;
        let image_token_id: u32 = 250;

        // Extend synthetic DeepSeek-V4.1 config with image_token_id=250 and 1-layer DeepSeek-V4.1 vision tower.
        let mut cfg: serde_json::Value =
            serde_json::from_slice(&fs::read(root.join("config.json")).unwrap()).unwrap();
        cfg["image_token_id"] = serde_json::json!(image_token_id);
        cfg["text_config"]["hidden_size"] = serde_json::json!(64);
        cfg["vision_config"] = serde_json::json!({
            "model_type": "deepseek_v41_vision",
            "num_hidden_layers": 1,
            "hidden_size": 1024,
            "intermediate_size": 2816,
            "num_attention_heads": 16,
            "patch_size": 14,
            "downsample_ratio": 3,
            "rope_theta": 10000.0
        });
        fs::write(root.join("config.json"), cfg.to_string()).unwrap();

        let f32_to_bf16 = |v: f32| -> u16 { (v.to_bits() >> 16) as u16 };
        let (vh, vi, d) = (1024usize, 2816usize, 64usize);
        let mut specs: Vec<(String, Vec<usize>, f32, f32)> = Vec::new();
        let mut add = |name: &str, shape: Vec<usize>, scale: f32, bias: f32| {
            specs.push((name.to_owned(), shape, scale, bias));
        };
        add("vision.patch_embed.proj.weight", vec![vh, 588], 0.02, 0.004);
        add("vision.patch_embed.proj.bias", vec![vh], 0.01, 0.0);
        add("vision.blocks.0.norm1.weight", vec![vh], 0.05, 1.0);
        add("vision.blocks.0.norm2.weight", vec![vh], 0.05, 1.0);
        add("vision.blocks.0.attn.wqkv.weight", vec![vh * 3, vh], 0.02, 0.0);
        add("vision.blocks.0.attn.wqkv.bias", vec![vh * 3], 0.01, 0.0);
        add("vision.blocks.0.attn.wo.weight", vec![vh, vh], 0.02, 0.0);
        add("vision.blocks.0.attn.wo.bias", vec![vh], 0.01, 0.0);
        add("vision.blocks.0.ffn.w1.weight", vec![vi * 2, vh], 0.02, 0.002);
        add("vision.blocks.0.ffn.w2.weight", vec![vh, vi], 0.02, -0.002);
        add("vision.norm.weight", vec![vh], 0.05, 1.0);
        add("aligner.w1.weight", vec![d, 9216], 0.01, 0.001);
        add("aligner.w1.bias", vec![d], 0.01, 0.0);
        add("aligner.w2.weight", vec![d, d], 0.01, -0.001);
        add("aligner.w2.bias", vec![d], 0.01, 0.0);
        add("image_start", vec![d], 0.08, 0.1);
        add("image_newline", vec![d], 0.08, -0.1);
        add("image_end", vec![d], 0.08, 0.2);

        let shard = root.join("vision.safetensors");
        {
            let mut header = serde_json::Map::new();
            let mut offset = 0u64;
            for (name, shape, _, _) in &specs {
                let elems: u64 = shape.iter().map(|&x| x as u64).product();
                let end = offset + elems * 2;
                header.insert(
                    name.clone(),
                    serde_json::json!({ "dtype": "BF16", "shape": shape, "data_offsets": [offset, end] }),
                );
                offset = end;
            }
            let mut hbytes = serde_json::Value::Object(header).to_string().into_bytes();
            while hbytes.len() % 8 != 0 {
                hbytes.push(b' ');
            }
            let mut out = std::io::BufWriter::with_capacity(1 << 20, fs::File::create(&shard).unwrap());
            out.write_all(&(hbytes.len() as u64).to_le_bytes()).unwrap();
            out.write_all(&hbytes).unwrap();
            for (idx, (_, shape, scale, bias)) in specs.iter().enumerate() {
                let elems: usize = shape.iter().product();
                let period = elems.min(4096);
                let mut pat = Vec::with_capacity(period * 2);
                let mut seed = 7001u32 + idx as u32;
                for _ in 0..period {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let u = ((seed >> 8) & 0xFFFF) as f32 / 32768.0 - 1.0;
                    pat.extend_from_slice(&f32_to_bf16(*bias + u * *scale).to_le_bytes());
                }
                let mut left = elems;
                while left > 0 {
                    let take = left.min(period);
                    out.write_all(&pat[..take * 2]).unwrap();
                    left -= take;
                }
            }
            out.flush().unwrap();
        }
        // Register vision tensors in model.safetensors.index.json so DeepSeek41Manifest::vision_bytes accounts for them.
        let index_path = root.join("model.safetensors.index.json");
        let mut index: serde_json::Value = serde_json::from_slice(&fs::read(&index_path).unwrap()).unwrap();
        let map = index["weight_map"].as_object_mut().unwrap();
        for (name, _, _, _) in &specs {
            map.insert(name.clone(), serde_json::json!("vision.safetensors"));
        }
        fs::write(&index_path, index.to_string()).unwrap();

        let manifest = crate::deepseek41_loader::DeepSeek41Manifest::inspect(root, false).unwrap();
        assert_eq!(manifest.config.image_token_id(), image_token_id);
        assert!(manifest.vision_bytes() > 0);

        let vis_spec = VisionSpec::load(root).unwrap();
        assert_eq!(vis_spec.flavor(), crate::vision::VisionFlavor::DeepSeek41);
        let vision = VisionEncoder::from_spec(&vis_spec).unwrap();

        // 84x84 RGB image -> 6x6 patches, 3x3 downsample -> 2x2 grid -> 2*(2+1)+2 = 8 rows.
        let (img_w, img_h) = (84usize, 84usize);
        let mut img_rgb = vec![0u8; img_w * img_h * 3];
        for y in 0..img_h {
            for x in 0..img_w {
                let off = (y * img_w + x) * 3;
                img_rgb[off] = ((x * 5 + y * 3) & 0xFF) as u8;
                img_rgb[off + 1] = ((x * 7 ^ y * 11) & 0xFF) as u8;
                img_rgb[off + 2] = ((x + y * 13) & 0xFF) as u8;
            }
        }
        let img_input = DecodedImageInput {
            width: img_w,
            height: img_h,
            rgb: Arc::from(img_rgb),
            sha256: [0x5Au8; 32],
            grid_thw: [1, 6, 6],
            rows: 8,
            is_video: false,
        };
        let img_emb = Arc::new(
            vision
                .encode_prepared(&vis_spec.preprocess_resized(&img_input).unwrap())
                .unwrap(),
        );
        assert_eq!(img_emb.rows(), 8);
        DeepSeekVisionFixture { fixture, image_token_id, vision, img_input, img_emb }
    }

    #[test]
    fn lazy_vision_matches_eager_after_idle_and_pressure_eviction() {
        use crate::text_engine::{Device, MediaAttachment, ModelDevice, SessionOpen};

        let DeepSeekVisionFixture { fixture, image_token_id, vision, img_input, .. } =
            deepseek41_vision_fixture();
        let model = TextModel::load_deepseek41(&fixture.0, 4, None).unwrap();
        let spec = Arc::new(vision.spec().clone());
        let mut eager = ModelDevice::with_vision(&model, Some(vision));
        let mut lazy = ModelDevice::with_lazy_vision(&model, Some(spec));
        let image = Arc::new(img_input);
        let open = |input: Arc<crate::vision::DecodedImageInput>| SessionOpen {
            prompt: [vec![9], vec![image_token_id; input.rows], vec![10]].concat(),
            context: Some(256),
            mode: PrecisionMode::Exact,
            plan: Plan::EXACT,
            mtp: false,
            dflash2: false,
            stop_ids: Vec::new(),
            snapshots: None,
            media: vec![MediaAttachment { offset: 1, first_row: 0, rows: input.rows, input }],
            qsa_paging: Default::default(),
        };
        let logits = |device: &mut ModelDevice<'_>, slot| {
            let session = device.lane_session_mut(slot);
            let seed = loop {
                if let Some(token) = session.prefill_step_greedy().unwrap() {
                    break token;
                }
            };
            let output = session.decode(seed).unwrap();
            let bits = output.logits.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
            device.close(slot);
            (seed, output.token_id, bits)
        };
        let weight = eager.vision_resident_bytes();
        assert!(weight > 0);
        assert_eq!(lazy.vision_resident_bytes(), 0);
        eager.open(0, open(image.clone())).unwrap();
        let expected = logits(&mut eager, 0);
        for slot in 0..4 {
            lazy.open(slot, open(image.clone())).unwrap();
        }
        assert_eq!(lazy.vision_load_count, 1);
        assert_eq!(lazy.vision_resident_bytes(), weight);
        assert_eq!(lazy.evict_idle_vision(std::time::Duration::ZERO), weight);
        assert_eq!(eager.evict_idle_vision(std::time::Duration::ZERO), 0);
        for slot in 0..4 {
            assert_eq!(logits(&mut lazy, slot), expected);
        }
        lazy.open(0, open(image.clone())).unwrap();
        assert_eq!(lazy.vision_resident_bytes(), 0);
        assert_eq!(logits(&mut lazy, 0), expected);

        let mut other = (*image).clone();
        let mut rgb = other.rgb.to_vec();
        rgb[0] ^= 255;
        other.rgb = Arc::from(rgb);
        other.sha256 = [0xA5; 32];
        let other = Arc::new(other);
        eager.open(0, open(other.clone())).unwrap();
        lazy.open(0, open(other.clone())).unwrap();
        assert_eq!(lazy.vision_load_count, 2);
        assert!(lazy.evict() >= weight);
        assert_eq!(lazy.vision_resident_bytes(), 0);
        assert_eq!(logits(&mut lazy, 0), logits(&mut eager, 0));
        lazy.open(0, open(other)).unwrap();
        assert_eq!(lazy.vision_load_count, 2);
        lazy.close(0);
    }

    #[test]
    fn deepseek41_text_before_an_image_keeps_four_deferred_lanes() {
        let DeepSeekVisionFixture { fixture, image_token_id, img_emb, .. } = deepseek41_vision_fixture();
        let model = TextModel::load_deepseek41(&fixture.0, 4, None).unwrap();
        assert!(model.defers_prefill());
        fn open(model: &TextModel) -> TextSession<'_> {
            let mut session = model.session(2048).unwrap();
            // Exact mode runs one lane per call. The exact plan alone keeps the four lanes together.
            session.set_scheduled_plan(Plan::EXACT).unwrap();
            session
        }
        let prompt = |lane: u32, len: u32| -> Vec<u32> { (0..len).map(|t| 9 + (t * 7 + lane * 31) % 190).collect() };
        let long: Vec<Vec<u32>> = (0..4).map(|lane| prompt(lane, 1200)).collect();
        // The first image starts in the fifth 256-token chunk.
        let mut media = prompt(4, 1536);
        media[1100..1108].fill(image_token_id);
        let start_media = |session: &mut TextSession<'_>| {
            session.start_multimodal_prefill(media.clone(), vec![OwnedVisionSpan {
                embedding: Arc::clone(&img_emb),
                offset: 1100,
                first_row: 0,
                rows: 8,
                grid_thw: img_emb.grid_thw(),
            }]).unwrap();
        };
        let finish = |session: &mut TextSession<'_>, mut token: u32| {
            let mut trace = Vec::new();
            for _ in 0..4 {
                let output = session.decode(token).unwrap();
                trace.push((token, output.logits.iter().map(|value| value.to_bits()).collect::<Vec<_>>()));
                token = output.token_id;
            }
            trace
        };
        let run_alone = |session: &mut TextSession<'_>| {
            let seed = loop {
                if let Some(seed) = session.prefill_step_greedy().unwrap() {
                    break seed;
                }
            };
            finish(session, seed)
        };
        let expected: Vec<_> = long.iter().map(|tokens| {
            let mut session = open(&model);
            session.start_text_prefill(tokens.clone()).unwrap();
            run_alone(&mut session)
        }).collect();
        let expected_media = {
            let mut session = open(&model);
            start_media(&mut session);
            run_alone(&mut session)
        };

        let mut lanes: Vec<_> = long.iter().map(|tokens| {
            let mut session = open(&model);
            session.start_text_prefill(tokens.clone()).unwrap();
            session
        }).collect();
        let step = |lanes: &mut Vec<TextSession<'_>>| -> Vec<Option<u32>> {
            let mut group: Vec<_> = lanes.iter_mut().collect();
            model.prefill_cohort_with_order(&mut group, CohortOrder::Fair).unwrap()
                .into_iter().map(|outcome| outcome.seed).collect()
        };
        assert_eq!(step(&mut lanes), [None; 4]);
        let cohort = lanes[0].prefill_cohort_id().expect("four deferred lanes");
        assert!(lanes.iter().all(|lane| lane.prefill_cohort_id() == Some(cohort)));
        let mut session = open(&model);
        start_media(&mut session);
        // A cohort that lost its deferred work gets a new id on its next step.
        for chunk in 0..3 {
            assert_eq!(session.prefill_step_greedy().unwrap(), None);
            assert_eq!(step(&mut lanes), [None; 4]);
            assert!(lanes.iter().all(|lane| lane.prefill_cohort_id() == Some(cohort)), "text chunk {chunk}");
            assert_eq!(session.prefill_cohort_id(), None, "text chunk {chunk}");
        }
        // The last text chunk, then the image and the rest of the prompt.
        assert!(run_alone(&mut session) == expected_media);
        let seeds = step(&mut lanes);
        for (lane, (session, seed)) in lanes.iter_mut().zip(seeds).enumerate() {
            assert!(finish(session, seed.expect("the last chunk")) == expected[lane], "lane {lane}");
        }
    }

    /// Every step of one to four long lanes stops at every layer it can. Meanwhile another lane
    /// decodes, and a text prompt and an image prompt run from admission to their last token. Each
    /// lane keeps the logits of a lone run, and the long lanes keep their deferred cohort.
    #[test]
    fn deepseek41_prefill_stops_at_layers_for_other_lanes_zero_ulp() {
        use crate::text_engine::{Device, MediaAttachment, ModelDevice, Readout, SessionOpen};

        let DeepSeekVisionFixture { fixture, image_token_id, vision, img_input, .. } = deepseek41_vision_fixture();
        let img_input = Arc::new(img_input);
        let prompt = |lane: u32, len: u32| -> Vec<u32> { (0..len).map(|t| 9 + (t * 7 + lane * 31) % 190).collect() };
        let long: Vec<Vec<u32>> = (0..4).map(|lane| prompt(lane, 700 + 20 * lane)).collect();
        let mut image = prompt(6, 40);
        image[10..18].fill(image_token_id);
        type Trace = Vec<(u32, Vec<u32>)>;
        let step = |device: &mut ModelDevice<'_>, slot: usize, token: u32| -> (u32, Vec<u32>) {
            let output = device.lane_session_mut(slot).decode(token).unwrap();
            (output.token_id, output.logits.iter().map(|value| value.to_bits()).collect())
        };
        let trace = |device: &mut ModelDevice<'_>, slot: usize, seed: u32| -> Trace {
            let mut token = seed;
            (0..3).map(|_| {
                let (next, bits) = step(device, slot, token);
                (std::mem::replace(&mut token, next), bits)
            }).collect()
        };
        let greedy = Readout { spec: SamplingSpec::default(), mask: None };
        let sampled = Readout {
            spec: SamplingSpec { temperature: 0.7, seed: 11, ..SamplingSpec::default() }, mask: None,
        };
        let open = |device: &mut ModelDevice<'_>, slot: usize, prompt: &[u32], plan: Plan, media: bool| {
            device.open(slot, SessionOpen {
                prompt: prompt.to_vec(),
                context: Some(2048),
                plan: if media { Plan::EXACT } else { plan },
                mode: PrecisionMode::Auto,
                mtp: false, dflash2: false,
                stop_ids: Vec::new(),
                snapshots: None,
                media: if media {
                    vec![MediaAttachment { input: img_input.clone(), offset: 10, first_row: 0, rows: 8 }]
                } else {
                    Vec::new()
                },
                qsa_paging: Default::default(),
            }).unwrap();
        };
        let alone = |device: &mut ModelDevice<'_>, slot: usize, prompt: &[u32], plan: Plan, media: bool, readout: &Readout| {
            open(device, slot, prompt, plan, media);
            let seed = loop {
                if let Some(seed) = device.prefill(slot, readout).unwrap() {
                    break seed;
                }
            };
            let trace = trace(device, slot, seed);
            device.close(slot);
            trace
        };

        let model = TextModel::load_deepseek41(&fixture.0, 4, None).unwrap();
        let mut device = ModelDevice::with_vision(&model, Some(vision));
        let (short, live) = (prompt(5, 300), prompt(7, 20));
        for plan in [Plan::EXACT, Plan::C_DS41_PREFILL] {
            let expected_short = alone(&mut device, 0, &short, plan, false, &greedy);
            let expected_image = alone(&mut device, 0, &image, plan, true, &greedy);
            for (width, readout) in [(1, &greedy), (1, &sampled), (2, &greedy), (4, &greedy)] {
                let expected: Vec<_> = long[..width].iter()
                    .map(|prompt| alone(&mut device, 0, prompt, plan, false, readout))
                    .collect();
                // The decoding lane repeats one position per stop, so compare it with a twin.
                open(&mut device, 7, &live, plan, false);
                open(&mut device, 8, &live, plan, false);
                let mut token = device.prefill(7, &greedy).unwrap().unwrap();
                assert_eq!(device.prefill(8, &greedy).unwrap(), Some(token));

                let slots: Vec<usize> = (0..width).collect();
                for (slot, prompt) in long[..width].iter().enumerate() {
                    open(&mut device, slot, prompt, plan, false);
                }
                let mut seeds = vec![None; width];
                let (mut stops, mut cohorts) = (0, Vec::new());
                let readouts = vec![readout.clone(); width];
                while seeds.iter().any(Option::is_none) {
                    let Some(outcomes) = device.prefill_until(&slots, &readouts, &mut |_| true) else {
                        stops += 1;
                        let held: Vec<_> = slots.iter().map(|&slot| device.facts(slot).prefill_remaining).collect();
                        let (next, bits) = step(&mut device, 7, token);
                        assert!(alone(&mut device, 5, &short, plan, false, &greedy) == expected_short);
                        assert!(alone(&mut device, 6, &image, plan, true, &greedy) == expected_image);
                        assert!(step(&mut device, 8, token) == (next, bits));
                        token = next;
                        let after: Vec<_> = slots.iter().map(|&slot| device.facts(slot).prefill_remaining).collect();
                        assert_eq!(held, after);
                        continue;
                    };
                    cohorts.push(slots.iter().map(|&slot| device.facts(slot).prefill_cohort).collect::<Vec<_>>());
                    for (seed, outcome) in seeds.iter_mut().zip(outcomes) {
                        *seed = outcome.unwrap().seed;
                    }
                }
                assert!(stops >= cohorts.len(), "{stops} stops in {} steps", cohorts.len());
                if model.defers_prefill() {
                    assert!(cohorts[0][0].is_some() && cohorts[0].iter().all(|id| *id == cohorts[0][0]));
                    assert_eq!(cohorts[0], cohorts[1], "a stop broke the deferred cohort");
                }
                for (slot, seed) in seeds.into_iter().enumerate() {
                    assert!(trace(&mut device, slot, seed.unwrap()) == expected[slot], "{plan:?} width {width} lane {slot}");
                    device.close(slot);
                }

                // Closing a held lane drops its step, and the slot serves the next prompt.
                open(&mut device, 0, &long[0], plan, false);
                assert!(device.prefill_until(&[0], std::slice::from_ref(readout), &mut |_| true).is_none());
                device.close(0);
                assert!(alone(&mut device, 0, &long[0], plan, false, readout) == expected[0]);
                device.close(7);
                device.close(8);
            }
        }
    }

    /// Run one prefill step of `session` until layer `stop`, or to its end when `stop` is zero.
    /// Returns whether the step finished.
    fn deepseek_step_to_layer(session: &mut TextSession<'_>, pause: &mut PrefillPause, stop: usize) -> bool {
        let mut layers = 0;
        let mut poll = || {
            layers += 1;
            layers == stop
        };
        session.prefill_step_until(&SamplingSpec::default(), None, PrefillUntil { pause, poll: &mut poll })
            .unwrap().is_some()
    }

    fn deepseek_decode_bits(session: &mut TextSession<'_>, token: u32) -> Vec<Vec<u32>> {
        (0..3).map(|step| {
            session.decode(token + step).unwrap().logits.iter().map(|value| value.to_bits()).collect()
        }).collect()
    }

    /// The test checkpoint reads its Engram tables in layers 0 and 1. A step that stops between
    /// them reads only the second table when it resumes. A step that stops after both reads
    /// nothing, and the rows that another session queued for its next chunk stay queued.
    #[test]
    fn deepseek41_resumed_prefill_reads_only_the_engram_tables_it_still_needs() {
        let (fixture, _) = deepseek41_fixture::Fixture::new();
        fixture.write_equivalent_engram(None);
        let mut model = TextModel::load_deepseek41_for_test(&fixture.0, 1, None, Some(false)).unwrap();
        model.ignore_live_host_pressure = true;
        let engram = model.deepseek_engram.as_deref().unwrap();
        let rows = &engram.rows;
        rows.evict_to(0);
        let long = engram.prefill_rows * 3 + 7;
        let open = |salt: u32, len: usize| {
            let mut session = model.session(long + 32).unwrap();
            session.set_plan(Plan::EXACT).unwrap();
            session.start_text_prefill((0..len as u32).map(|t| 9 + (t * 7 + salt * 31) % 190).collect()).unwrap();
            session
        };
        let finish = |session: &mut TextSession<'_>| {
            while !session.is_decode_ready() {
                assert!(deepseek_step_to_layer(session, &mut PrefillPause::default(), 0));
            }
            deepseek_decode_bits(session, 40)
        };
        let expected_visitor = finish(&mut open(2, long));
        let generation = || engram.generation.load(Ordering::Relaxed);
        // A chunk that defers its upper layers can only stop between the tables. A prompt of one
        // chunk runs all four layers.
        for (stop, len) in [(1, long), (1, 100), (2, 100), (3, 100)] {
            let expected = finish(&mut open(1, len));
            for visited in [false, true] {
                let label = format!("stop {stop} length {len} visited {visited}");
                let (mut held, mut visitor) = (open(1, len), open(2, long));
                let mut pause = PrefillPause::default();
                assert!(!deepseek_step_to_layer(&mut held, &mut pause, stop), "{label}");
                if visited {
                    assert!(deepseek_step_to_layer(&mut visitor, &mut PrefillPause::default(), 0));
                }
                rows.wait_for_queued_prefetches();
                let (before, at) = (rows.stats(), generation());
                assert!(deepseek_step_to_layer(&mut held, &mut pause, 0), "{label}");
                rows.wait_for_queued_prefetches();
                let after = rows.stats();
                if stop == 1 {
                    // The second table arrives through a prefetch in either case. Another
                    // session's reads make the step queue it again, under its own generation.
                    assert_eq!(after.prefetches_hit, before.prefetches_hit + 1, "{label}");
                    let launched = u64::from(visited) + u64::from(len == long);
                    assert_eq!(after.prefetches_launched, before.prefetches_launched + launched, "{label}");
                    assert_eq!(generation(), at + u64::from(visited), "{label}");
                } else {
                    assert_eq!(after, before, "{label}");
                    assert_eq!(generation(), at, "{label}");
                    if visited {
                        // The visitor still finds both tables of its next chunk queued.
                        assert!(deepseek_step_to_layer(&mut visitor, &mut PrefillPause::default(), 0));
                        assert_eq!(rows.stats().prefetches_hit, before.prefetches_hit + 2, "{label}");
                    }
                }
                assert!(finish(&mut held) == expected, "{label}");
                assert!(finish(&mut visitor) == expected_visitor, "{label}");
            }
        }
    }

    /// A stopped step resumes only with the sessions of its first call. A rejected call leaves it
    /// usable, and two stopped steps can take turns.
    #[test]
    fn deepseek41_stopped_prefill_checks_its_sessions_and_shares_the_device_zero_ulp() {
        let (fixture, _) = deepseek41_fixture::Fixture::new();
        let load = || TextModel::load_deepseek41_for_test(&fixture.0, 4, None, Some(false)).unwrap();
        let (model, other_model) = (load(), load());
        fn open(model: &TextModel, salt: u32, len: u32) -> TextSession<'_> {
            let mut session = model.session(1024).unwrap();
            session.start_text_prefill((0..len).map(|t| 9 + (t * 7 + salt * 31) % 190).collect()).unwrap();
            session
        }
        let finish = |session: &mut TextSession<'_>| {
            while !session.is_decode_ready() {
                deepseek_step_to_layer(session, &mut PrefillPause::default(), 0);
            }
            deepseek_decode_bits(session, 40)
        };
        let lens = [700, 300];
        let expected = [0, 1].map(|lane| finish(&mut open(&model, lane as u32, lens[lane])));

        let mut held = [0, 1].map(|lane| open(&model, lane as u32, lens[lane]));
        let mut pauses = [PrefillPause::default(), PrefillPause::default()];
        let mut both = 0;
        while held.iter().any(|session| !session.is_decode_ready()) {
            for lane in 0..2 {
                if !held[lane].is_decode_ready() {
                    deepseek_step_to_layer(&mut held[lane], &mut pauses[lane], 1);
                }
            }
            both += usize::from(pauses.iter().all(PrefillPause::is_active));
        }
        assert!(both > 0);
        for (session, expected) in held.iter_mut().zip(&expected) {
            assert!(deepseek_decode_bits(session, 40) == *expected);
        }

        let cohort = |model: &TextModel, sessions: &mut [&mut TextSession<'_>], pause: &mut PrefillPause, stop: bool| {
            let until = PrefillUntil { pause, poll: &mut || stop };
            model.prefill_cohort_until(sessions, CohortOrder::Fair, Some(until)).map(|outcomes| outcomes.is_some())
        };
        let (mut a, mut b) = (open(&model, 0, 700), open(&model, 1, 700));
        let expected = [0, 1].map(|salt| finish(&mut open(&model, salt, 700)));
        let mut pause = PrefillPause::default();
        assert!(!cohort(&model, &mut [&mut a, &mut b], &mut pause, true).unwrap());
        let (mut short, mut foreign) = (open(&model, 0, 20), [0, 1].map(|salt| open(&other_model, salt, 700)));
        let rejected = |outcome: Result<bool, TextError>| {
            assert_eq!(outcome.unwrap_err().to_string(), "a stopped prefill step needs the sessions of its first call");
        };
        rejected(cohort(&model, &mut [&mut b, &mut a], &mut pause, false));
        rejected(cohort(&model, &mut [&mut a], &mut pause, false));
        rejected(cohort(&model, &mut [&mut a, &mut short], &mut pause, false));
        let [first, second] = &mut foreign;
        rejected(cohort(&other_model, &mut [first, second], &mut pause, false));
        let cursor = std::mem::replace(&mut a.pending_prefill.as_mut().unwrap().cursor, 1);
        rejected(cohort(&model, &mut [&mut a, &mut b], &mut pause, false));
        a.pending_prefill.as_mut().unwrap().cursor = cursor;
        let tokens = b.pending_prefill.as_mut().unwrap().tokens.split_off(5);
        rejected(cohort(&model, &mut [&mut a, &mut b], &mut pause, false));
        b.pending_prefill.as_mut().unwrap().tokens.extend(tokens);
        assert!(pause.is_active());
        assert!(cohort(&model, &mut [&mut a, &mut b], &mut pause, false).unwrap());
        assert!(!pause.is_active());
        while !a.is_decode_ready() || !b.is_decode_ready() {
            assert!(cohort(&model, &mut [&mut a, &mut b], &mut pause, false).unwrap());
        }
        assert!(deepseek_decode_bits(&mut a, 40) == expected[0]);
        assert!(deepseek_decode_bits(&mut b, 40) == expected[1]);
    }

    #[test]
    fn deepseek41_multimodal_chunked_prefill_matches_oneshot_zero_ulp() {
        use crate::text_engine::{Device, MediaAttachment, ModelDevice, Readout, SessionOpen};

        let DeepSeekVisionFixture { fixture, image_token_id, vision, img_input, img_emb } = deepseek41_vision_fixture();
        let model = TextModel::load_deepseek41(&fixture.0, 1, None).unwrap();
        assert!(!model.uses_mrope());

        // 26-token prompt: 10 prefix text + 8 image_token_id (10..18) + 8 trailing text.
        let mut prompt: Vec<u32> = (1..=26u32).map(|t| (t * 7) % 200 + 10).collect();
        for tok in &mut prompt[10..18] {
            *tok = image_token_id;
        }

        // Verify bias_vl + Engram image masking actually take effect on image_token_id:
        // substituting the same embeddings over a non-image token ID produces different logits.
        let mut alt_prompt = prompt.clone();
        for tok in &mut alt_prompt[10..18] {
            *tok = image_token_id + 1;
        }
        let ref_span = [VisionSpan { embedding: &img_emb, offset: 10 }];
        let mut s_img = model.session(256).unwrap();
        s_img.set_precision_mode(PrecisionMode::Exact);
        s_img.set_scheduled_plan(Plan::EXACT).unwrap();
        let ref_first = s_img.prefill_with_vision(&prompt, &ref_span).unwrap().token_id;
        assert_eq!(s_img.next_position, 26);

        let mut s_alt = model.session(256).unwrap();
        s_alt.set_precision_mode(PrecisionMode::Exact);
        s_alt.set_scheduled_plan(Plan::EXACT).unwrap();
        let _ = s_alt.prefill_with_vision(&alt_prompt, &ref_span).unwrap().token_id;
        let _ = s_img.decode_greedy_capture(ref_first, 0).unwrap();
        let _ = s_alt.decode_greedy_capture(ref_first, 1).unwrap();
        let diff_stats = TextSession::compare_captured(&mut s_img, &mut s_alt, Some(ref_first)).unwrap();
        assert!(
            diff_stats.kl_full > 0.0 || diff_stats.exact_margin.to_bits() != diff_stats.cand_margin.to_bits(),
            "gate.bias_vl and Engram image masking must affect multimodal logits"
        );

        // Snapshot export on a multimodal DeepSeek session must be rejected.
        let snap_err = s_img.export_snapshot(s_img.consumed(), &[], true, |_| true);
        assert!(snap_err.is_err(), "multimodal DeepSeek session must reject snapshot export");

        // Device path: ModelDevice::with_vision -> 4-chunk Full(8) prefill across image seams -> 2 decode steps.
        let mut device = ModelDevice::with_vision(&model, Some(vision));
        device
            .open(
                0,
                SessionOpen {
                    prompt: prompt.clone(),
                    context: Some(256),
                    plan: Plan::EXACT,
                    mode: PrecisionMode::Exact,
                    mtp: false, dflash2: false,
                    stop_ids: Vec::new(),
                    snapshots: None,
                    media: vec![MediaAttachment {
                        input: Arc::new(img_input),
                        offset: 10,
                        first_row: 0,
                        rows: 8,
                    }],
                    qsa_paging: Default::default(),
                },
            )
            .unwrap();
        device
            .lane_session_mut(0)
            .pending_prefill
            .as_mut()
            .unwrap()
            .schedule = PrefillChunks::Full(8);
        let greedy = Readout { spec: SamplingSpec::default(), mask: None };
        assert_eq!(device.prefill(0, &greedy).unwrap(), None); // 0..8 text
        assert!(device.facts(0).has_media);
        assert_eq!(device.prefill(0, &greedy).unwrap(), None); // 8..16 cross-image seam
        assert_eq!(device.prefill(0, &greedy).unwrap(), None); // 16..24 image tail + text
        assert!(device.prefill_cohort(&[0], std::slice::from_ref(&greedy))[0].is_err());
        let dev_first = device.prefill(0, &greedy).unwrap().expect("Chunk 4 finishes prefill");
        assert_eq!(dev_first, ref_first);
        let facts = device.facts(0);
        assert_eq!(device.lane_session(0).consumed, 26);
        assert_eq!(device.lane_session(0).next_position, 26);
        assert!(!facts.copy_ready);

        // Fresh oneshot reference + 2 Device::decode steps match token-for-token.
        let mut ref_session = model.session(256).unwrap();
        ref_session.set_precision_mode(PrecisionMode::Exact);
        ref_session.set_scheduled_plan(Plan::EXACT).unwrap();
        assert_eq!(ref_session.prefill_with_vision(&prompt, &ref_span).unwrap().token_id, ref_first);
        let mut tok = ref_first;
        for step in 0..2 {
            let ref_next = ref_session.decode(tok).unwrap().token_id;
            let dev_next = device.decode(&[(0, tok)])[0].as_ref().copied().unwrap();
            assert_eq!(dev_next, ref_next, "DeepSeek-V4.1 Device::decode step {step} mismatch");
            tok = ref_next;
        }
        assert_eq!(device.lane_session(0).next_position, 28);

        // Logit-level 0-ULP verification via compare_captured across chunked vs oneshot + 2 decode steps.
        let mut ref2 = model.session(256).unwrap();
        ref2.set_precision_mode(PrecisionMode::Exact);
        ref2.set_scheduled_plan(Plan::EXACT).unwrap();
        assert_eq!(ref2.prefill_with_vision(&prompt, &ref_span).unwrap().token_id, ref_first);

        let mut chk = model.session(256).unwrap();
        chk.set_precision_mode(PrecisionMode::Exact);
        chk.set_scheduled_plan(Plan::EXACT).unwrap();
        chk.start_multimodal_prefill(
            prompt,
            vec![OwnedVisionSpan {
                embedding: Arc::clone(&img_emb),
                offset: 10,
                first_row: 0,
                rows: 8,
                grid_thw: img_emb.grid_thw(),
            }],
        )
        .unwrap();
        chk.pending_prefill.as_mut().unwrap().schedule = PrefillChunks::Full(8);
        let mut got_first = None;
        while got_first.is_none() {
            got_first = chk.prefill_step_sampled(&SamplingSpec::default(), None).unwrap();
        }
        assert_eq!(got_first, Some(ref_first));
        assert_eq!(chk.next_position, 26);

        let mut ctok = ref_first;
        for step in 0..2 {
            let r = ref2.decode_greedy_capture(ctok, 0).unwrap();
            let d_tok = chk.decode_greedy_capture(ctok, 1).unwrap();
            assert_eq!(d_tok, r, "DeepSeek-V4.1 chunked decode step {step} token mismatch");
            let stats = TextSession::compare_captured(&mut ref2, &mut chk, Some(r)).unwrap();
            assert_eq!(stats.finite, 1);
            assert_eq!(stats.kl_full, 0.0, "DeepSeek-V4.1 decode step {step} KL must be 0.0 (0-ULP)");
            assert_eq!(stats.exact_margin.to_bits(), stats.cand_margin.to_bits());
            assert_eq!(stats.nll_exact.to_bits(), stats.nll_cand.to_bits());
            ctok = r;
        }
    }

    #[test]
    fn probe_dflash2_target_accepts_inkling2_with_unrolled_tap_limit() {
        let dir = std::env::temp_dir().join(format!(
            "vf-probe-inkling2-dflash2-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let cfg = r#"{
            "model_type": "inkling2_loop",
            "architectures": ["Inkling2LoopForConditionalGeneration"],
            "eos_token_id": 200006,
            "text_config": {
                "model_type": "inkling2_loop_text",
                "torch_dtype": "bfloat16",
                "hidden_size": 2304,
                "num_hidden_layers": 24,
                "model_max_length": 1048576,
                "vocab_size": 201024,
                "unpadded_vocab_size": 200058,
                "num_attention_heads": 24,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "q_bias": false,
                "o_bias": false,
                "d_rel": 16,
                "rel_extent": 1024,
                "rms_norm_eps": 1e-6,
                "qk_l2_clip_threshold": 22.627416997969522,
                "rel_l2_clip_threshold": 8.0,
                "use_value_norm_no_gamma": true,
                "log_scaling_n_floor": 8192,
                "log_scaling_alpha": 0.1,
                "local_layer_ids": [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22],
                "sconv_kernel_size": 4,
                "final_logit_softcapping": 30.0,
                "swa_head_dim": 128,
                "swa_num_attention_heads": 24,
                "swa_num_key_value_heads": 8,
                "sliding_window_size": 1024,
                "n_layers_per_attn_res_block": 6,
                "attn_res_normalize_values": true,
                "n_routed_experts": 128,
                "num_experts_per_tok": 8,
                "n_shared_experts": 0,
                "intermediate_size": 1152,
                "mlp_gate_softcap": 4.0,
                "mlp_up_softcap": 25.0,
                "route_scale": 8.0,
                "use_gate_bias": true,
                "tie_word_embeddings": false,
                "gate_activation": "sigmoid",
                "norm_after_topk": true,
                "inference_moe_w13_interleaved": true,
                "loop_config": {
                    "core_start": 6,
                    "core_end": 18,
                    "num_passes": 3,
                    "gate_rank": 64,
                    "is_varloop": false
                }
            }
        }"#;
        std::fs::write(dir.join("config.json"), cfg).unwrap();

        let (kind, target) = TextModel::probe_dflash2_target(&dir).unwrap();
        assert_eq!(kind, ModelKind::Inkling2);
        assert_eq!(target.hidden_size, 2304);
        assert_eq!(target.vocab_size, 201_024);
        assert_eq!(target.num_hidden_layers, 24);
        assert_eq!(target.hc_streams, 1);
        assert_eq!(target.tap_layer_limit, Some(49));
        assert_eq!(target.unpadded_vocab_size, Some(200_058));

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
        let draft_cfg = crate::dflash2::DFlash2Config::from_json(&draft_json).unwrap();
        assert_eq!(
            crate::dflash2::check_target_compatibility(&draft_cfg, &target),
            Ok(crate::dflash2::TapAdapter::InklingUnrolled)
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn inkling2_external_dflash2_ffi_session_reset_and_copy_switch() {
        const CHILD: &str = "VESPERFORGE_TEST_INKLING2_DFLASH2_FFI";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "text::tests::inkling2_external_dflash2_ffi_session_reset_and_copy_switch",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .output()
                .unwrap();
            assert_child_passed(
                &output,
                "text::tests::inkling2_external_dflash2_ffi_session_reset_and_copy_switch",
            );
            return;
        }
        let dir = std::env::temp_dir().join(format!(
            "vf-inkling2-dflash2-ffi-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let draft_json = r#"{
            "architectures": ["DFlash2DraftModel"],
            "num_hidden_layers": 2,
            "block_size": 4,
            "hidden_size": 128,
            "intermediate_size": 128,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "sliding_window": 16,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 16,
            "selector_top_k": 8,
            "vocab_size": 256,
            "valid_vocab_size": 240,
            "mask_token_id": 238,
            "rope_theta": 10000.0,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 1024,
            "is_causal": false,
            "final_logit_softcapping": 30.0,
            "selector_softcap_mode": "after_correction",
            "target_layer_ids": [1, 3, 5, 6]
        }"#;
        std::fs::write(dir.join("config.json"), draft_json).unwrap();
        std::fs::write(dir.join("LICENSE"), "Apache License\nVersion 2.0\n").unwrap();
        let draft_cfg = crate::dflash2::DFlash2Config::from_json(
            &serde_json::from_str(draft_json).unwrap(),
        )
        .unwrap();

        // Write a minimal valid BF16 safetensors file matching the 6 + 15 * L topology.
        {
            let mut entries = serde_json::Map::new();
            let mut data = Vec::<u8>::new();
            let mut add = |name: String, shape: Vec<usize>| {
                let elems: usize = shape.iter().product();
                let bytes = elems * 2;
                let start = data.len();
                let end = start + bytes;
                // Deterministic small non-zero BF16 values (0x3c80 ~ 0.015625).
                for i in 0..elems {
                    let bits: u16 = if (i % 7) == 0 { 0x3c80 } else { 0xbc00 };
                    data.extend_from_slice(&bits.to_le_bytes());
                }
                entries.insert(
                    name,
                    serde_json::json!({
                        "dtype": "BF16",
                        "shape": shape,
                        "data_offsets": [start, end],
                    }),
                );
            };
            let d = draft_cfg.hidden_size;
            let i_dim = draft_cfg.intermediate_size;
            add("fc.weight".into(), vec![d, draft_cfg.tap_in_dim()]);
            add("hidden_norm.weight".into(), vec![d]);
            add("norm.weight".into(), vec![d]);
            add("candidate_selector.hidden_projection.weight".into(), vec![draft_cfg.selector_rank, d]);
            add("candidate_selector.predecessor_codebook".into(), vec![draft_cfg.vocab_size, draft_cfg.selector_rank]);
            add("candidate_selector.successor_codebook".into(), vec![draft_cfg.vocab_size, draft_cfg.selector_rank]);
            for l in 0..draft_cfg.num_hidden_layers {
                let p = format!("layers.{l}.");
                add(format!("{p}input_layernorm.weight"), vec![d]);
                add(format!("{p}attention_conv.base_kernel"), vec![2, draft_cfg.conv_kernel_size, d]);
                add(format!("{p}attention_conv.kernel_projection.weight"), vec![draft_cfg.conv_proj_dim(), d]);
                add(format!("{p}self_attn.q_proj.weight"), vec![draft_cfg.q_dim(), d]);
                add(format!("{p}self_attn.k_proj.weight"), vec![draft_cfg.kv_dim(), d]);
                add(format!("{p}self_attn.v_proj.weight"), vec![draft_cfg.kv_dim(), d]);
                add(format!("{p}self_attn.o_proj.weight"), vec![d, draft_cfg.q_dim()]);
                add(format!("{p}self_attn.q_norm.weight"), vec![draft_cfg.head_dim]);
                add(format!("{p}self_attn.k_norm.weight"), vec![draft_cfg.head_dim]);
                add(format!("{p}post_attention_layernorm.weight"), vec![d]);
                add(format!("{p}mlp_conv.base_kernel"), vec![2, draft_cfg.conv_kernel_size, d]);
                add(format!("{p}mlp_conv.kernel_projection.weight"), vec![draft_cfg.conv_proj_dim(), d]);
                add(format!("{p}mlp.gate_proj.weight"), vec![i_dim, d]);
                add(format!("{p}mlp.up_proj.weight"), vec![i_dim, d]);
                add(format!("{p}mlp.down_proj.weight"), vec![d, i_dim]);
            }
            let header = serde_json::to_vec(&serde_json::Value::Object(entries)).unwrap();
            let mut blob = Vec::with_capacity(8 + header.len() + data.len());
            blob.extend_from_slice(&(header.len() as u64).to_le_bytes());
            blob.extend_from_slice(&header);
            blob.extend_from_slice(&data);
            std::fs::write(dir.join("model.safetensors"), &blob).unwrap();
        }

        let target = crate::dflash2::TargetArchSpec {
            model_type: "inkling2_loop".into(),
            hidden_size: 128,
            vocab_size: 256,
            num_hidden_layers: 4,
            max_position_embeddings: 1024,
            hc_streams: 1,
            tap_layer_limit: Some(7),
            unpadded_vocab_size: Some(240),
        };
        let manifest = crate::dflash2::load_and_validate_manifest(&dir, false).unwrap();

        // Mutual exclusion with built-in DSpark.
        let mut with_dspark = TextModel::synthetic_inkling2_for_test(true);
        assert!(with_dspark
            .load_dflash2(manifest.clone(), crate::dflash2::DraftQuant::Bf16, &target)
            .is_err());

        // Plain Inkling-2 target accepts external DFlash2.
        let mut model = TextModel::synthetic_inkling2_for_test(false);
        model
            .load_dflash2(manifest, crate::dflash2::DraftQuant::Bf16, &target)
            .unwrap();

        let prompt: Vec<u32> = (1..=20u32).map(|i| (i * 5 + 3) % 220).collect();
        let greedy = SamplingSpec::default();

        // Plain no-draft baseline.
        let mut plain = model.session(128).unwrap();
        let mut expected = vec![plain.prefill(&prompt).unwrap().token_id];
        for _ in 1..10 {
            expected.push(plain.decode(*expected.last().unwrap()).unwrap().token_id);
        }

        // 1. Default copy enabled: post-prefill dflash2_propose defers (returns false).
        unsafe { std::env::remove_var("VESPERFORGE_COPY_DRAFT") };
        let mut sess = model.session(128).unwrap();
        sess.enable_dflash2().unwrap();
        let first = sess.prefill(&prompt).unwrap().token_id;
        assert!(!sess.dflash2_propose(first, &greedy).unwrap());
        // Positive temperature on Inkling-2 DFlash2 rejects before clearing ready so the session continues.
        let sampled = SamplingSpec { temperature: 0.7, ..SamplingSpec::default() };
        assert!(sess.dflash2_verify_step(first, 4, &sampled).is_err());
        let mut got_copy_on = vec![first];
        while got_copy_on.len() < expected.len() {
            let rem = expected.len() - got_copy_on.len();
            let step = sess
                .dflash2_verify_step(*got_copy_on.last().unwrap(), rem, &greedy)
                .unwrap();
            got_copy_on.extend_from_slice(step.committed());
        }
        assert_eq!(got_copy_on, expected);
        assert!(sess.dflash2_stats().verify_steps > 0);

        // 2. Real Session::reset with VESPERFORGE_COPY_DRAFT=0 drops history_copy and pre-proposes.
        unsafe { std::env::set_var("VESPERFORGE_COPY_DRAFT", "0") };
        sess.reset_prefill().unwrap();
        let first_off = sess.prefill(&prompt).unwrap().token_id;
        assert!(sess.dflash2_propose(first_off, &greedy).unwrap());
        let mut got_copy_off = vec![first_off];
        while got_copy_off.len() < expected.len() {
            let rem = expected.len() - got_copy_off.len();
            let step = sess
                .dflash2_verify_step(*got_copy_off.last().unwrap(), rem, &greedy)
                .unwrap();
            got_copy_off.extend_from_slice(step.committed());
        }
        assert_eq!(got_copy_off, expected);
        let stats_off_1 = sess.dflash2_stats();
        assert!(stats_off_1.verify_steps > 0);
        assert!(sess.history_copy_stats().is_none_or(|s| s.steps == 0));

        // 3. Second real Session::reset reproduces identical tokens and stats with zero leakage.
        sess.reset_prefill().unwrap();
        let first_off_2 = sess.prefill(&prompt).unwrap().token_id;
        assert!(sess.dflash2_propose(first_off_2, &greedy).unwrap());
        let mut got_copy_off_2 = vec![first_off_2];
        while got_copy_off_2.len() < expected.len() {
            let rem = expected.len() - got_copy_off_2.len();
            let step = sess
                .dflash2_verify_step(*got_copy_off_2.last().unwrap(), rem, &greedy)
                .unwrap();
            got_copy_off_2.extend_from_slice(step.committed());
        }
        assert_eq!(got_copy_off_2, expected);
        assert_eq!(sess.dflash2_stats().verify_steps, stats_off_1.verify_steps);
        assert_eq!(sess.dflash2_stats().draft_tokens, stats_off_1.draft_tokens);
        assert_eq!(sess.dflash2_stats().accepted, stats_off_1.accepted);

        unsafe { std::env::remove_var("VESPERFORGE_COPY_DRAFT") };
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dflash2_sampling_validation_allows_greedy_constrained_only() {
        let json_contract = crate::protocol::OutputContract::JsonSchema {
            name: "result".into(),
            canonical_schema_json: r#"{"type":"object"}"#.into(),
            strict: true,
        };
        let greedy_constrained = SamplingSpec {
            temperature: 0.0,
            contract: json_contract.clone(),
            ..SamplingSpec::default()
        };
        assert!(validate_dflash2_sampling(&greedy_constrained, true).is_ok());
        assert!(validate_dflash2_sampling(&greedy_constrained, false).is_err());

        let sampled_constrained = SamplingSpec {
            temperature: 0.7,
            contract: json_contract,
            ..SamplingSpec::default()
        };
        assert!(validate_dflash2_sampling(&sampled_constrained, true).is_err());
        assert!(validate_dflash2_sampling(&sampled_constrained, false).is_err());

        let penalized = SamplingSpec {
            temperature: 0.0,
            presence_penalty: 0.5,
            ..SamplingSpec::default()
        };
        assert!(validate_dflash2_sampling(&penalized, true).is_err());
    }

    #[test]
    fn qsa_serve_required_pool_pages_enforces_floor_while_auto_keeps_slots_override() {
        // CLI/Batch Auto path keeps explicit VESPERFORGE_QSA_PAGED_SLOTS overrides unchanged.
        assert_eq!(qsa_live_prefill_pages(10, 4096, Some(64), None), 64);
        assert_eq!(
            qsa_snapshot_slots_demand(256, 4096, 10, Some(64), None, true, 4096),
            64
        );

        // vf-serve Required path enforces MTP 2-row selection union + chunk dirty pages floor.
        let min_4k = QSA_SERVE_SELECTION_RESERVE_PAGES + 4096_usize.div_ceil(QSA_PAGE_ROWS);
        assert_eq!(qsa_serve_required_pool_pages_with(10, 4096, Some(1), None), min_4k);
        assert_eq!(qsa_serve_required_pool_pages_with(10, 4096, Some(64), Some(1 << 30)), min_4k);
        assert_eq!(qsa_serve_required_pool_pages_with(10, 4096, Some(1500), None), 1500);
        let min_8k = QSA_SERVE_SELECTION_RESERVE_PAGES + 8192_usize.div_ceil(QSA_PAGE_ROWS);
        assert!(qsa_serve_required_pool_pages_with(10, 8192, None, Some(1 << 30)) >= min_8k);
    }

    #[test]
    fn qsa_required_pool_fits_catches_partial_promotion_accumulation_without_killing_normal_lag() {
        // Pool holds 1025 selection reserve + 128 next-chunk pages + 128 pages (16 blocks) of async slack.
        let pool_pages = QSA_SERVE_SELECTION_RESERVE_PAGES + 128 + 128;

        // Normal async lag (e.g. 4 blocks = 32 pages behind at 4K boundary) stays safely within pool_pages.
        assert!(qsa_required_pool_fits(4096, 12, 4096, pool_pages));
        // Even 16 blocks = 128 pages behind at 4K boundary still fits exactly.
        assert!(qsa_required_pool_fits(4096, 0, 4096, pool_pages));

        // Partial promotion: each 4K (16-block) chunk only promotes 1 block (promote_qsa_cold returns Ok(true)),
        // so by 8K (32 blocks) only 2 blocks are promoted and 30 unpromoted blocks (240 pages) exceed slack.
        assert!(!qsa_required_pool_fits(8192, 2, 4096, pool_pages));
    }

    #[test]
    fn fair_cohort_planned_lane_rows_catches_overflow_that_single_chunk_size_would_miss() {
        use std::ffi::OsStr;

        // With PREFILL_CHUNK=1024-full and COHORT_SEG=4096, lone chunk is 1024 rows (32 pages),
        // while Fair cohort schedules 4096 rows (128 pages) for the lane in one call.
        let chunk = flash_prefill_chunk_for_cores(
            ModelKind::FlashNext,
            Some(OsStr::new("1024-full")),
            Some(64 << 30),
            2,
            20,
        );
        let (rounds, rows, max_segment) = flash_cohort_limits(
            chunk,
            None,
            Some(OsStr::new("4096")),
        );
        let make_pending = || TextPrefill {
            schedule: PrefillChunks::Full(1024),
            tokens: vec![1; 16_384],
            positions: vec![[0, 0, 0]; 16_384],
            next_position: 16_384,
            cursor: 0,
            stop: None,
            vision_spans: Vec::new(),
            multimodal: false,
        };
        let p0 = make_pending();
        let p1 = make_pending();
        let layout = fair_cohort_layout(ModelKind::FlashNext, &[&p0, &p1], rounds, rows, max_segment, true);
        let mut added = [0usize; 2];
        for (lane, range) in layout {
            added[lane] = added[lane].saturating_add(range.len());
        }
        assert_eq!(added[0], 4096, "Fair cohort must schedule 4096 rows for lane 0");

        // Pool sized with SLOTS=64 floor for 1024-row chunk (1025 + 32 = 1057 pages):
        // checking against lone 1024 rows would falsely pass, while checking against planned 4096
        // rows deterministically catches the overflow before native append.
        let pool_pages = qsa_serve_required_pool_pages_with(12, 1024, Some(64), None);
        assert_eq!(pool_pages, QSA_SERVE_SELECTION_RESERVE_PAGES + 32);
        assert!(qsa_required_pool_fits(0, 0, 1024, pool_pages));
        assert!(!qsa_required_pool_fits(0, 0, added[0], pool_pages));
    }

    #[test]
    fn qwen27_streamed_embed_matches_resident_zero_ulp_evicts_and_supports_mtp() {
        use std::io::Write;
        use std::os::fd::AsRawFd;

        struct TempDir(PathBuf);
        impl Drop for TempDir {
            fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
        }
        fn f32_to_bf16(v: f32) -> u16 { (v.to_bits() >> 16) as u16 }
        fn write_bf16_pat(out: &mut dyn Write, elems: usize, scale: f32, mut seed: u32) {
            let period = elems.min(4096);
            let mut pat = Vec::with_capacity(period * 2);
            for _ in 0..period {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let u = ((seed >> 8) & 0xFFFF) as f32 / 32768.0 - 1.0;
                pat.extend_from_slice(&f32_to_bf16(u * scale).to_le_bytes());
            }
            let mut left = elems;
            while left > 0 {
                let take = left.min(period);
                out.write_all(&pat[..take * 2]).unwrap();
                left -= take;
            }
        }
        fn write_u32_pat(out: &mut dyn Write, elems: usize, mut seed: u32) {
            let period = elems.min(4096);
            let mut pat = Vec::with_capacity(period * 4);
            for _ in 0..period {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                pat.extend_from_slice(&seed.to_le_bytes());
            }
            let mut left = elems;
            while left > 0 {
                let take = left.min(period);
                out.write_all(&pat[..take * 4]).unwrap();
                left -= take;
            }
        }

        let dir = std::env::temp_dir().join(format!("vf-qwen27-stream-embed-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let _guard = TempDir(dir.clone());

        let vocab = 248_320usize;
        let width = 5120usize;
        let mlp_inter = 17_408usize;
        let embed_bytes = (vocab * width * 2) as u64;

        enum Fill { Bf16(f32), U32 }
        let mut specs: Vec<(String, &str, Vec<usize>, u64)> = Vec::new();
        let mut fills: Vec<Fill> = Vec::new();
        {
            let mut push_bf16 = |name: &str, shape: Vec<usize>, scale: f32| {
                let elems: usize = shape.iter().product();
                specs.push((name.to_owned(), "BF16", shape, (elems * 2) as u64));
                fills.push(Fill::Bf16(scale));
            };
            push_bf16("language_model.model.embed_tokens.weight", vec![vocab, width], 0.02);
            push_bf16("language_model.model.norm.weight", vec![width], 1.0);
            push_bf16("language_model.model.layers.0.input_layernorm.weight", vec![width], 1.0);
            push_bf16("language_model.model.layers.0.post_attention_layernorm.weight", vec![width], 1.0);
            push_bf16("language_model.model.layers.0.self_attn.q_norm.weight", vec![256], 1.0);
            push_bf16("language_model.model.layers.0.self_attn.k_norm.weight", vec![256], 1.0);
            push_bf16("language_model.mtp.pre_fc_norm_embedding.weight", vec![width], 1.0);
            push_bf16("language_model.mtp.pre_fc_norm_hidden.weight", vec![width], 1.0);
            push_bf16("language_model.mtp.norm.weight", vec![width], 1.0);
            push_bf16("language_model.mtp.layers.0.input_layernorm.weight", vec![width], 1.0);
            push_bf16("language_model.mtp.layers.0.post_attention_layernorm.weight", vec![width], 1.0);
            push_bf16("language_model.mtp.layers.0.self_attn.q_norm.weight", vec![256], 1.0);
            push_bf16("language_model.mtp.layers.0.self_attn.k_norm.weight", vec![256], 1.0);
        }
        {
            let mut push_q4 = |prefix: &str, out_dim: usize, in_dim: usize| {
                let (ws, ss) = (vec![out_dim, in_dim / 8], vec![out_dim, in_dim / 64]);
                let (we, se): (usize, usize) = (ws.iter().product(), ss.iter().product());
                specs.push((format!("{prefix}.weight"), "U32", ws, (we * 4) as u64));
                fills.push(Fill::U32);
                specs.push((format!("{prefix}.scales"), "BF16", ss.clone(), (se * 2) as u64));
                fills.push(Fill::Bf16(0.004));
                specs.push((format!("{prefix}.biases"), "BF16", ss, (se * 2) as u64));
                fills.push(Fill::Bf16(0.002));
            };
            push_q4("language_model.model.layers.0.self_attn.q_proj", 24 * 256 * 2, width);
            push_q4("language_model.model.layers.0.self_attn.k_proj", 4 * 256, width);
            push_q4("language_model.model.layers.0.self_attn.v_proj", 4 * 256, width);
            push_q4("language_model.model.layers.0.self_attn.o_proj", width, 24 * 256);
            push_q4("language_model.model.layers.0.mlp.gate_proj", mlp_inter, width);
            push_q4("language_model.model.layers.0.mlp.up_proj", mlp_inter, width);
            push_q4("language_model.model.layers.0.mlp.down_proj", width, mlp_inter);
            push_q4("language_model.mtp.fc", width, width * 2);
            push_q4("language_model.mtp.layers.0.self_attn.q_proj", 24 * 256 * 2, width);
            push_q4("language_model.mtp.layers.0.self_attn.k_proj", 4 * 256, width);
            push_q4("language_model.mtp.layers.0.self_attn.v_proj", 4 * 256, width);
            push_q4("language_model.mtp.layers.0.self_attn.o_proj", width, 24 * 256);
            push_q4("language_model.mtp.layers.0.mlp.gate_proj", mlp_inter, width);
            push_q4("language_model.mtp.layers.0.mlp.up_proj", mlp_inter, width);
            push_q4("language_model.mtp.layers.0.mlp.down_proj", width, mlp_inter);
            push_q4("language_model.lm_head", vocab, width);
        }

        let shard = dir.join("model.safetensors");
        {
            let mut hdr = serde_json::Map::new();
            let mut off = 0u64;
            for (name, dtype, shape, nbytes) in &specs {
                hdr.insert(name.clone(), serde_json::json!({
                    "dtype": dtype, "shape": shape, "data_offsets": [off, off + nbytes]
                }));
                off += nbytes;
            }
            let mut hb = serde_json::Value::Object(hdr).to_string().into_bytes();
            hb.resize(hb.len().next_multiple_of(8), b' ');
            let mut out = std::io::BufWriter::with_capacity(1 << 20, fs::File::create(&shard).unwrap());
            out.write_all(&(hb.len() as u64).to_le_bytes()).unwrap();
            out.write_all(&hb).unwrap();
            for (idx, (_, _, shape, _)) in specs.iter().enumerate() {
                let elems: usize = shape.iter().product();
                match fills[idx] {
                    Fill::Bf16(scale) => write_bf16_pat(&mut out, elems, scale, 4100 + idx as u32),
                    Fill::U32 => write_u32_pat(&mut out, elems, 4100 + idx as u32),
                }
            }
            out.flush().unwrap();
        }

        let mut quant = Quantization { defaults: Some(QuantSpec::affine(64, 4)), ..Quantization::default() };
        quant.overrides.insert(TEXT_EMBED_PREFIX.into(), None);

        let build_model = |mode: StreamMode, at_load: bool| -> TextModel {
            let plan = [0u8; 1];
            let mut native = std::ptr::null_mut();
            native_call(|err, cap| unsafe {
                vf_text_model_new(plan.as_ptr(), plan.len(), 0, 0, false, 64, 4, 0, false, true, &mut native, err, cap)
            }).unwrap();
            native_call(|err, cap| unsafe { vf_text_mtp_request(native, err, cap) }).unwrap();
            let mut model = TextModel {
                native: NonNull::new(native).unwrap(),
                routing: KernelRouting::from_env(),
                vocab_size: vocab, max_context: 4096, spatial_merge_size: 2,
                kind: ModelKind::Qwen27,
                ple_tables: None, ple_table_meta: None, glm_embedding: None, text_embedding: None,
                deepseek_engram: None, stream_mode: mode,
                low_watermark_bytes: engram_stream::DEFAULT_LOW_WATERMARK_MIB << 20,
                ignore_live_host_pressure: true, has_standby_tables: false,
                resident_tables_evicted: Arc::new(AtomicBool::new(false)),
                loaded_weight_bytes: fs::metadata(&shard).unwrap().len(),
                streamed_table_bytes: 0, evicted_table_bytes: AtomicU64::new(0),
                last_memory_probe_ns: AtomicU64::new(0), last_kv_probe_bucket: AtomicU64::new(0),
                glm_prefill_width: None, streams: 1, mtp: true, policy_cap_bytes: None,
                source_weight_fingerprint: None, _allocator_lease: None, source: None,
                effective_weight_fingerprint: [0; 32], has_bos_sink_guard: false, defers_prefill: false,
            };
            let pinned = PinnedShard::open(&shard).unwrap();
            let loaded = glm_embed::load_text_embed_single(
                TEXT_EMBED_PREFIX, vocab, width, false, &quant, &pinned, 32 << 20,
            ).unwrap().unwrap();
            let spec = TextEmbedSpec { prefix: TEXT_EMBED_PREFIX, vocab_size: vocab, hidden_size: width, tie_word_embeddings: false };
            let strip = model.bind_text_embed(Some(spec), Some(loaded), at_load).unwrap().unwrap_or_default();
            model.resident_tables_evicted.store(at_load || !model.has_standby_tables, Ordering::Release);
            let file = fs::File::open(&shard).unwrap();
            let shard_c = cstring(shard.as_os_str().as_bytes()).unwrap();
            let mut handle = std::ptr::null_mut();
            native_call(|err, cap| unsafe { vf_text_shard_load_open(file.as_raw_fd(), shard_c.as_ptr(), &mut handle, err, cap) }).unwrap();
            let names_c: Vec<_> = specs.iter()
                .filter(|(n, ..)| !strip.iter().any(|s| s == n))
                .map(|(n, ..)| cstring(n.as_bytes()).unwrap())
                .collect();
            let ptrs: Vec<*const c_char> = names_c.iter().map(|s| s.as_ptr()).collect();
            let mut loaded_b = 0u64;
            native_call(|err, cap| unsafe {
                vf_text_shard_load_step(native, handle, ptrs.as_ptr(), ptrs.as_ptr(), ptrs.len(), &mut loaded_b, err, cap)
            }).unwrap();
            unsafe { vf_text_shard_load_free(handle) };
            native_call(|err, cap| unsafe { vf_text_model_check(native, err, cap) }).unwrap();
            model
        };

        let assert_zero_ulp = |a: &[f32], b: &[f32], label: &str| {
            assert_eq!(a.len(), b.len(), "{label}: length mismatch");
            let mut max_diff = 0.0f32;
            for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
                max_diff = max_diff.max((x - y).abs());
                assert_eq!(x.to_bits(), y.to_bits(), "{label}: mismatch at {i} ({x} vs {y})");
            }
            assert_eq!(max_diff, 0.0, "{label}: max_abs_diff={max_diff}");
        };

        let prompt = [1u32, 42, 1024, 42, 7];

        // 1. Never (resident, no standby registered).
        let resident = build_model(StreamMode::Never, false);
        assert!(!resident.has_standby_tables);
        assert!(resident.text_embedding.is_none());
        assert_eq!(resident.resident_table_bytes(), 0);
        let mut s_res = resident.session(64).unwrap();
        s_res.set_precision_mode(PrecisionMode::Exact);
        s_res.set_scheduled_plan(Plan::EXACT).unwrap();
        let tok0_res = s_res.prefill_capture(&prompt, 0).unwrap();
        let logits0_res = s_res.take_captured_logits(0).unwrap();
        let mut dec_toks_res = vec![tok0_res];
        let mut dec_logits_res = vec![logits0_res];
        for _ in 0..4 {
            let next = s_res.decode_greedy_capture(*dec_toks_res.last().unwrap(), 0).unwrap();
            dec_toks_res.push(next);
            dec_logits_res.push(s_res.take_captured_logits(0).unwrap());
        }
        // MTP draft + verify on resident.
        let mut s_mtp_res = resident.session(64).unwrap();
        s_mtp_res.set_precision_mode(PrecisionMode::Exact);
        s_mtp_res.set_scheduled_plan(Plan::EXACT).unwrap();
        s_mtp_res.enable_mtp().unwrap();
        let t_mtp_res = s_mtp_res.prefill(&prompt).unwrap().token_id;
        let d_mtp_res = s_mtp_res.mtp_draft(t_mtp_res).unwrap();
        let v_mtp_res = s_mtp_res.mtp_verify(t_mtp_res, d_mtp_res, 2).unwrap();
        drop(s_res);
        drop(s_mtp_res);
        drop(resident);

        // 2. Always (streamed at load): 0-ULP prefill + decode + MTP + host_cache_memory.
        let streamed = build_model(StreamMode::Always, true);
        assert!(streamed.text_embedding.is_some());
        assert_eq!(streamed.resident_table_bytes(), 0);
        assert_eq!(streamed.host_cache_memory().map(|(lim, _)| lim), Some(32 << 20));
        let mut s_str = streamed.session(64).unwrap();
        s_str.set_precision_mode(PrecisionMode::Exact);
        s_str.set_scheduled_plan(Plan::EXACT).unwrap();
        let tok0_str = s_str.prefill_capture(&prompt, 0).unwrap();
        assert_eq!(tok0_str, dec_toks_res[0]);
        assert_zero_ulp(&dec_logits_res[0], &s_str.take_captured_logits(0).unwrap(), "always prefill");
        for step in 0..4 {
            let next = s_str.decode_greedy_capture(dec_toks_res[step], 0).unwrap();
            assert_eq!(next, dec_toks_res[step + 1]);
            assert_zero_ulp(&dec_logits_res[step + 1], &s_str.take_captured_logits(0).unwrap(), &format!("always step {step}"));
        }
        let mut s_mtp_str = streamed.session(64).unwrap();
        s_mtp_str.set_precision_mode(PrecisionMode::Exact);
        s_mtp_str.set_scheduled_plan(Plan::EXACT).unwrap();
        s_mtp_str.enable_mtp().unwrap();
        let t_mtp_str = s_mtp_str.prefill(&prompt).unwrap().token_id;
        assert_eq!(t_mtp_str, t_mtp_res);
        let d_mtp_str = s_mtp_str.mtp_draft(t_mtp_str).unwrap();
        assert_eq!(d_mtp_str, d_mtp_res);
        let v_mtp_str = s_mtp_str.mtp_verify(t_mtp_str, d_mtp_str, 2).unwrap();
        assert_eq!(v_mtp_str.count, v_mtp_res.count);
        assert_eq!(&v_mtp_str.tokens[..v_mtp_str.count], &v_mtp_res.tokens[..v_mtp_res.count]);
        assert_eq!(v_mtp_str.draft, v_mtp_res.draft);
        drop(s_str);
        drop(s_mtp_str);
        drop(streamed);

        // 3. Auto: 2 decode steps resident -> evict_resident_tables_bytes() -> 2 decode steps streamed, 0-ULP.
        let auto = build_model(StreamMode::Auto, false);
        assert!(auto.has_standby_tables);
        assert_eq!(auto.resident_table_bytes(), embed_bytes);
        assert_eq!(auto.host_cache_memory(), Some((0, 0)));
        let mut s_auto = auto.session(64).unwrap();
        s_auto.set_precision_mode(PrecisionMode::Exact);
        s_auto.set_scheduled_plan(Plan::EXACT).unwrap();
        assert_eq!(s_auto.prefill_capture(&prompt, 0).unwrap(), dec_toks_res[0]);
        assert_zero_ulp(&dec_logits_res[0], &s_auto.take_captured_logits(0).unwrap(), "auto prefill");
        for step in 0..2 {
            let next = s_auto.decode_greedy_capture(dec_toks_res[step], 0).unwrap();
            assert_eq!(next, dec_toks_res[step + 1]);
            assert_zero_ulp(&dec_logits_res[step + 1], &s_auto.take_captured_logits(0).unwrap(), &format!("auto pre-evict {step}"));
        }
        assert_eq!(auto.evict_resident_tables_bytes().unwrap(), embed_bytes);
        assert_eq!(auto.resident_table_bytes(), 0);
        assert_eq!(auto.host_cache_memory().map(|(lim, _)| lim), Some(32 << 20));
        assert_eq!(auto.evict_resident_tables_bytes().unwrap(), 0);
        assert_eq!(auto.host_cache_memory().map(|(lim, _)| lim), Some(32 << 20));
        for step in 2..4 {
            let next = s_auto.decode_greedy_capture(dec_toks_res[step], 0).unwrap();
            assert_eq!(next, dec_toks_res[step + 1]);
            assert_zero_ulp(&dec_logits_res[step + 1], &s_auto.take_captured_logits(0).unwrap(), &format!("auto post-evict {step}"));
        }
        let (lim_after, alloc_after) = auto.host_cache_memory().unwrap();
        assert_eq!(lim_after, 32 << 20);
        assert!(alloc_after > 0 && alloc_after <= lim_after);
    }

    #[test]
    fn dual_table_ple_and_embed_tamper_fails_closed_and_budget_matches() {
        use std::io::Write;
        // 1. Dual-table (PLE + embed_tokens) tamper verification: modifying either shard fails closed.
        for tamper_embed in [false, true] {
            let checkpoint = TableCheckpoint::new(if tamper_embed { "dual-tamper-emb" } else { "dual-tamper-ple" });
            let mut model = ple_stream_model(&checkpoint, checkpoint.pin(), true);
            let emb_path = checkpoint.root.join("embed.safetensors");
            let (vocab, hidden) = (32usize, 128usize);
            let emb_bytes = vocab * hidden * 2;
            let hdr = serde_json::to_vec(&serde_json::json!({
                "language_model.model.embed_tokens.weight": {
                    "dtype": "BF16", "shape": [vocab, hidden], "data_offsets": [0, emb_bytes]
                }
            })).unwrap();
            let mut f = fs::File::create(&emb_path).unwrap();
            f.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
            f.write_all(&hdr).unwrap();
            f.write_all(&vec![0x12u8; emb_bytes]).unwrap();
            drop(f);
            let loaded = glm_embed::load_text_embed_single(
                TEXT_EMBED_PREFIX, vocab, hidden, false, &Quantization::default(),
                &PinnedShard::open(&emb_path).unwrap(), 1 << 20,
            ).unwrap().unwrap();
            let spec = TextEmbedSpec { prefix: TEXT_EMBED_PREFIX, vocab_size: vocab, hidden_size: hidden, tie_word_embeddings: false };
            model.bind_text_embed(Some(spec), Some(loaded), true).unwrap();
            // Dual-table host_cache_memory sums PLE + embed limits (1 MiB + 1 MiB).
            assert_eq!(model.host_cache_memory().map(|(lim, _)| lim), Some(2 << 20));
            let sw = model.streaming_weights();
            assert!(sw.verify().is_ok());

            let target = if tamper_embed { &emb_path } else { &checkpoint.table };
            let mut tf = fs::OpenOptions::new().write(true).open(target).unwrap();
            tf.write_all(&[0xFF]).unwrap();
            drop(tf);
            assert!(sw.verify().is_err(), "tamper_embed={tamper_embed} must fail closed");
        }

        // 2. streamable_table_bytes_with_mode and streamable_table_budget_with_mode for Qwen27.
        let dir = std::env::temp_dir().join(format!("vf-qwen27-budget-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let vocab = 248_320usize;
        let hidden = 5120usize;
        let emb_bytes = (vocab * hidden * 2) as u64;
        let cfg = serde_json::json!({
            "model_type": "qwen3_5",
            "quantization": { "group_size": 64, "bits": 4, "mode": "affine",
                              "language_model.model.embed_tokens": false },
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": hidden, "num_hidden_layers": 64,
                "num_attention_heads": 24, "num_key_value_heads": 4, "head_dim": 256,
                "linear_num_key_heads": 16, "linear_num_value_heads": 48,
                "linear_key_head_dim": 128, "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4, "vocab_size": vocab,
                "max_position_embeddings": 262144, "rms_norm_eps": 1e-6,
                "tie_word_embeddings": false, "intermediate_size": 17408,
                "full_attention_interval": 4, "attn_output_gate": true,
                "output_gate_type": "swish",
                "rope_parameters": {
                    "rope_theta": 10000000.0, "partial_rotary_factor": 0.25,
                    "mrope_interleaved": true, "mrope_section": [11, 11, 10]
                },
                "layer_types": (0..64).map(|i| if (i + 1) % 4 == 0 { "full_attention" } else { "linear_attention" }).collect::<Vec<_>>()
            }
        });
        fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
        let hdr = serde_json::to_vec(&serde_json::json!({
            "language_model.model.embed_tokens.weight": {
                "dtype": "BF16", "shape": [vocab, hidden], "data_offsets": [0, emb_bytes]
            }
        })).unwrap();
        let mut f = fs::File::create(dir.join("model.safetensors")).unwrap();
        f.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&hdr).unwrap();
        f.set_len(8 + hdr.len() as u64 + emb_bytes).unwrap();
        drop(f);

        assert_eq!(streamable_table_bytes_with_mode(&dir, StreamMode::Auto), emb_bytes);
        assert_eq!(streamable_table_bytes_with_mode(&dir, StreamMode::Always), emb_bytes);
        assert_eq!(streamable_table_bytes_with_mode(&dir, StreamMode::Never), 0);
        let gib = 1u64 << 30;
        assert_eq!(streamable_table_budget_with_mode(&dir, StreamMode::Auto, 16 * gib, 12 * gib, 16 * gib), (emb_bytes, 32 << 20));
        assert_eq!(streamable_table_budget_with_mode(&dir, StreamMode::Auto, 32 * gib, 24 * gib, 16 * gib), (emb_bytes, 64 << 20));

        // 3. Unquantized HF checkpoint needing normalization (lm_head.weight instead of language_model.lm_head.weight) -> 0.
        let mut hf_cfg = cfg.clone();
        hf_cfg.as_object_mut().unwrap().remove("quantization");
        fs::write(dir.join("config.json"), hf_cfg.to_string()).unwrap();
        let hf_hdr = serde_json::to_vec(&serde_json::json!({
            "language_model.model.embed_tokens.weight": {
                "dtype": "BF16", "shape": [vocab, hidden], "data_offsets": [0, emb_bytes]
            },
            "lm_head.weight": {
                "dtype": "BF16", "shape": [vocab, hidden], "data_offsets": [emb_bytes, emb_bytes * 2]
            }
        })).unwrap();
        let mut hf_f = fs::File::create(dir.join("model.safetensors")).unwrap();
        hf_f.write_all(&(hf_hdr.len() as u64).to_le_bytes()).unwrap();
        hf_f.write_all(&hf_hdr).unwrap();
        hf_f.set_len(8 + hf_hdr.len() as u64 + emb_bytes * 2).unwrap();
        drop(hf_f);
        assert_eq!(streamable_table_bytes_with_mode(&dir, StreamMode::Auto), 0);
        assert_eq!(streamable_table_budget_with_mode(&dir, StreamMode::Auto, 16 * gib, 12 * gib, 16 * gib), (0, 0));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn non_glm_load_cache_lease_clamps_nests_and_restores_on_exit() {
        use std::sync::Mutex;
        use crate::governor::{LimitBackend, UnloadBarrierSnapshot, WiredLimitArbiter};

        struct MockBackend {
            cache_limit: Arc<Mutex<u64>>,
            wired_limit: Mutex<u64>,
            fail_next_restore: Arc<AtomicBool>,
        }

        impl MockBackend {
            fn new(initial_cache: u64) -> (Self, Arc<Mutex<u64>>, Arc<AtomicBool>) {
                let cache_limit = Arc::new(Mutex::new(initial_cache));
                let fail_next_restore = Arc::new(AtomicBool::new(false));
                (
                    Self {
                        cache_limit: Arc::clone(&cache_limit),
                        wired_limit: Mutex::new(16 << 30),
                        fail_next_restore: Arc::clone(&fail_next_restore),
                    },
                    cache_limit,
                    fail_next_restore,
                )
            }
        }

        impl LimitBackend for MockBackend {
            fn exchange_wired_limit(&self, requested: u64) -> Result<u64, String> {
                let mut cur = self.wired_limit.lock().unwrap();
                let prev = *cur;
                *cur = requested;
                Ok(prev)
            }

            fn exchange_cache_limit(&self, requested: u64) -> Result<u64, String> {
                let mut cur = self.cache_limit.lock().unwrap();
                if requested > *cur && self.fail_next_restore.swap(false, Ordering::AcqRel) {
                    return Err("injected restore cache limit failure".into());
                }
                let prev = *cur;
                *cur = requested;
                Ok(prev)
            }

            fn purge_tls_caches(&self) {}
            fn sync_all_streams(&self) -> Result<(), String> { Ok(()) }
            fn clear_cache(&self) -> Result<(), String> { Ok(()) }
            fn memory_counters(&self) -> Option<UnloadBarrierSnapshot> { None }
        }

        const GIB: u64 = 1 << 30;
        const CEILING: u64 = NON_GLM_LOAD_CACHE_CEILING_BYTES;

        // 1. Normal exit clamps from initial 8 GiB to 512 MiB and restores 8 GiB via finish().
        {
            let (backend, live_cache, _) = MockBackend::new(8 * GIB);
            let arbiter = WiredLimitArbiter::with_backend(backend, None, None);
            let mut lease = non_glm_load_cache_lease(&arbiter, false).unwrap();
            assert!(lease.is_some());
            assert_eq!(arbiter.current_limits().1, Some(CEILING));
            assert_eq!(*live_cache.lock().unwrap(), CEILING);
            finish_load_cache_lease(&mut lease).unwrap();
            assert!(lease.is_none());
            assert_eq!(arbiter.current_limits().1, None);
            assert_eq!(*live_cache.lock().unwrap(), 8 * GIB);
            assert_eq!(arbiter.active_slot_count(), 0);
        }

        // 2. Early error exit restores the original cache limit via RAII.
        {
            let (backend, live_cache, _) = MockBackend::new(8 * GIB);
            let arbiter = WiredLimitArbiter::with_backend(backend, None, None);
            let err: Result<(), TextError> = (|| {
                let _lease = non_glm_load_cache_lease(&arbiter, false)?;
                assert_eq!(*live_cache.lock().unwrap(), CEILING);
                Err(TextError::other("simulated load failure".into()))
            })();
            assert!(err.is_err());
            assert_eq!(arbiter.current_limits().1, None);
            assert_eq!(*live_cache.lock().unwrap(), 8 * GIB);
            assert_eq!(arbiter.active_slot_count(), 0);
        }

        // 3. Explicit smaller mlx_cache_limit_bytes (256 MiB) is never raised.
        {
            let explicit = 256 << 20;
            let (backend, live_cache, _) = MockBackend::new(8 * GIB);
            let arbiter = WiredLimitArbiter::with_backend(backend, None, Some(explicit));
            arbiter.configure(None, Some(explicit)).unwrap();
            assert_eq!(*live_cache.lock().unwrap(), explicit);
            let mut lease = non_glm_load_cache_lease(&arbiter, false).unwrap();
            assert_eq!(arbiter.current_limits().1, Some(explicit));
            assert_eq!(*live_cache.lock().unwrap(), explicit);
            finish_load_cache_lease(&mut lease).unwrap();
            assert_eq!(arbiter.current_limits().1, Some(explicit));
            assert_eq!(*live_cache.lock().unwrap(), explicit);
        }

        // 4. Nested leases: looser outer (1 GiB) tightens to 512 MiB then restores 1 GiB;
        //    tighter outer (256 MiB) stays at 256 MiB.
        {
            let (backend, live_cache, _) = MockBackend::new(8 * GIB);
            let arbiter = WiredLimitArbiter::with_backend(backend, None, None);
            let outer = arbiter.cache_ceiling_lease(GIB).unwrap();
            assert_eq!(*live_cache.lock().unwrap(), GIB);
            let mut inner = non_glm_load_cache_lease(&arbiter, false).unwrap();
            assert_eq!(*live_cache.lock().unwrap(), CEILING);
            finish_load_cache_lease(&mut inner).unwrap();
            assert_eq!(*live_cache.lock().unwrap(), GIB);
            drop(outer);
            assert_eq!(*live_cache.lock().unwrap(), 8 * GIB);

            let tight_outer = arbiter.cache_ceiling_lease(256 << 20).unwrap();
            assert_eq!(*live_cache.lock().unwrap(), 256 << 20);
            let mut inner = non_glm_load_cache_lease(&arbiter, false).unwrap();
            assert_eq!(*live_cache.lock().unwrap(), 256 << 20);
            finish_load_cache_lease(&mut inner).unwrap();
            assert_eq!(*live_cache.lock().unwrap(), 256 << 20);
            drop(tight_outer);
            assert_eq!(*live_cache.lock().unwrap(), 8 * GIB);
        }

        // 5. GLM path returns None and does not acquire a slot.
        {
            let (backend, live_cache, _) = MockBackend::new(8 * GIB);
            let arbiter = WiredLimitArbiter::with_backend(backend, None, None);
            let lease = non_glm_load_cache_lease(&arbiter, true).unwrap();
            assert!(lease.is_none());
            assert_eq!(arbiter.active_slot_count(), 0);
            assert_eq!(*live_cache.lock().unwrap(), 8 * GIB);
        }

        // 6. Cooperative yield releases cache limit before returning Pending, then re-clamps on resume.
        {
            use std::future::Future;
            use std::task::{Context, Poll, Waker};
            let (backend, live_cache, _) = MockBackend::new(8 * GIB);
            let arbiter = WiredLimitArbiter::with_backend(backend, None, None);
            let mut lease = non_glm_load_cache_lease(&arbiter, false).unwrap();
            assert_eq!(*live_cache.lock().unwrap(), CEILING);
            {
                let mut fut = std::pin::pin!(yield_with_load_cache(&arbiter, &mut lease, true));
                let mut cx = Context::from_waker(Waker::noop());
                assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Pending));
                assert_eq!(*live_cache.lock().unwrap(), 8 * GIB);
                assert_eq!(arbiter.active_slot_count(), 0);
                assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Ready(Ok(()))));
                assert_eq!(*live_cache.lock().unwrap(), CEILING);
                assert_eq!(arbiter.active_slot_count(), 1);
            }
            finish_load_cache_lease(&mut lease).unwrap();
            assert_eq!(*live_cache.lock().unwrap(), 8 * GIB);
            assert_eq!(arbiter.active_slot_count(), 0);
        }

        // 7. Injected restore failure propagates from finish() and cooperative yield without yielding,
        //    leaving the lease recoverable on retry and Drop.
        {
            use std::future::Future;
            use std::task::{Context, Poll, Waker};
            let (backend, live_cache, fail_restore) = MockBackend::new(8 * GIB);
            let arbiter = WiredLimitArbiter::with_backend(backend, None, None);
            let mut lease = non_glm_load_cache_lease(&arbiter, false).unwrap();
            assert_eq!(*live_cache.lock().unwrap(), CEILING);

            // Exit finish() propagates restore error and stays retryable.
            fail_restore.store(true, Ordering::Release);
            assert!(finish_load_cache_lease(&mut lease).is_err());
            assert!(lease.is_some());
            assert_eq!(*live_cache.lock().unwrap(), CEILING);
            assert_eq!(arbiter.active_slot_count(), 1);
            finish_load_cache_lease(&mut lease).unwrap();
            assert_eq!(*live_cache.lock().unwrap(), 8 * GIB);
            assert_eq!(arbiter.active_slot_count(), 0);

            // Cooperative yield propagates restore error immediately without returning Pending,
            // and Drop restores the original cache limit.
            let mut lease = non_glm_load_cache_lease(&arbiter, false).unwrap();
            assert_eq!(*live_cache.lock().unwrap(), CEILING);
            fail_restore.store(true, Ordering::Release);
            {
                let mut fut = std::pin::pin!(yield_with_load_cache(&arbiter, &mut lease, true));
                let mut cx = Context::from_waker(Waker::noop());
                assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Ready(Err(_))));
            }
            assert!(lease.is_some());
            assert_eq!(*live_cache.lock().unwrap(), CEILING);
            drop(lease);
            assert_eq!(*live_cache.lock().unwrap(), 8 * GIB);
            assert_eq!(arbiter.active_slot_count(), 0);
        }
    }

    #[test]
    fn dflash2_single_verify_rows_and_step_capacity() {
        assert_eq!(MTP_VERIFY_ROWS, 8);
        assert_eq!(DFLASH2_SINGLE_VERIFY_ROWS, 16);
        assert_eq!(dflash2_single_verify_rows(ModelKind::FlashNext), 16);
        assert_eq!(dflash2_single_verify_rows(ModelKind::Qwen4Moe35B), 16);
        assert_eq!(dflash2_single_verify_rows(ModelKind::Inkling2), 8);
        assert_eq!(dflash2_single_verify_rows(ModelKind::Qwen27), 8);

        let mut tokens = [0u32; DFLASH2_SINGLE_VERIFY_ROWS];
        for (i, slot) in tokens.iter_mut().enumerate() {
            *slot = 100 + i as u32;
        }
        let step = DFlash2Step {
            tokens,
            count: 16,
            next_armed: true,
            stopped: false,
            nonfinite: false,
        };
        assert_eq!(step.committed().len(), 16);
        assert_eq!(step.committed()[0], 100);
        assert_eq!(step.committed()[15], 115);

        let qmv = Plan::C_VERIFY_NAX_QMV;
        for kind in [ModelKind::FlashNext, ModelKind::Qwen4Moe35B] {
            for width in [1usize, 4usize] {
                assert!(validate_dflash2_lane_plan(kind, Plan::EXACT, width, false, false, "Flash DFlash2 verification").is_ok());
                assert!(validate_dflash2_lane_plan(kind, Plan::EXACT, width, false, true, "Flash DFlash2 verification").is_ok());
                assert!(validate_dflash2_lane_plan(kind, qmv, width, false, false, "Flash DFlash2 verification").is_ok());
                assert!(validate_dflash2_lane_plan(kind, qmv, width, true, false, "Flash DFlash2 verification").is_err());
                assert!(validate_dflash2_lane_plan(kind, qmv, width, false, true, "Flash DFlash2 verification").is_err());
                for bad in [
                    Plan::C_VERIFY_NAX_SDPA,
                    Plan::C_QWEN_DFLASH_QMM,
                    Plan::DFLASH2_NAX_VERIFY,
                ] {
                    assert!(validate_dflash2_lane_plan(kind, bad, width, false, false, "Flash DFlash2 verification").is_err());
                }
            }
        }
        assert_eq!(dflash2_batch_plan([qmv; 4].into_iter()), qmv);
        assert_eq!(dflash2_batch_plan([qmv, Plan::EXACT, qmv, qmv].into_iter()), Plan::EXACT);
        for plan in [qmv, Plan::DFLASH2_NAX_VERIFY] {
            for width in [1usize, 4usize] {
                assert!(validate_dflash2_lane_plan(ModelKind::Qwen27, plan, width, false, false, "Qwen27 DFlash2 verification").is_ok());
                assert!(validate_dflash2_lane_plan(ModelKind::Qwen27, plan, width, true, false, "Qwen27 DFlash2 verification").is_err());
                assert!(validate_dflash2_lane_plan(ModelKind::Qwen27, plan, width, false, true, "Qwen27 DFlash2 verification").is_err());
            }
        }
        assert!(validate_dflash2_lane_plan(ModelKind::Inkling2, qmv, 1, false, false, "Inkling2 DFlash2 verification").is_err());
    }

    #[test]
    fn glm_nextn_plan_allows_exact_and_rejects_lossy_decode() {
        let mut model = head_test_model(ModelKind::Glm53);
        model.mtp = true;
        assert_eq!(model.default_session_plan(), Plan::EXACT);

        let mut session = model.session(16).unwrap();
        assert_eq!(session.plan(), Plan::EXACT);
        session.set_scheduled_plan(Plan::EXACT).unwrap();
        assert_eq!(session.plan(), Plan::EXACT);
        assert!(session.check_glm_nextn_plan().is_ok());

        session.ready = true;
        session.set_plan(Plan::C_VERIFY_NAX_QMV).unwrap();
        assert_eq!(
            session.check_glm_nextn_plan().unwrap_err().to_string(),
            "GLM NextN requires an exact precision plan"
        );
        assert_eq!(
            session.enable_mtp().unwrap_err().to_string(),
            "GLM NextN requires an exact precision plan"
        );
        assert_eq!(
            session.mtp_draft(1).unwrap_err().to_string(),
            "GLM NextN requires an exact precision plan"
        );
    }
}
