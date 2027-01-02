//! Zero-GPU deterministic adversarial tests (plus synthetic upscaler fixture)
//! for cross-modal LLM, MOSS, and Upscaler admission, eviction, and bounded
//! `gen -> upscale` handoff.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};
use std::time::Duration;

use base64::{Engine, engine::general_purpose::STANDARD};
use reqwest::{Client, StatusCode};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use vesperforge::{
    governor::{
        DualGateBudget, LimitBackend, UnloadBarrierSnapshot, WiredDemand, WiredLimitArbiter,
        WiredSlotId,
    },
    image_job::{EncodeFormat, ImageFrame, PadMultiple, ProcessorSpec, ResizeFit, UpscaleSpec},
    precision::{Plan, PrecisionMode},
    protocol::{ImageSizeSpec, SemanticEvent as E, StopReason, UpscaleModelKind},
    text_engine::{LaneSpec, Opened, Readout, SessionOpen},
    upscale::{
        arch_of,
        pth::{self, DType},
        synthetic_checkpoint,
    },
};
use vf_serve::{
    App,
    admission::{AdmissionConfig, AdmissionEngine, QueueRequest},
    backend::{
        Asset, Fault, HandoffFrame, HandoffPixels, ImageDevice, ImageEngineBackend, ImageJob,
        ImageRun, ImageStageOutput, LaneBudget, Memory, Model, Prepared, PreparedImage,
        PreparedPipeline, PreparedStage, PreparedUpscaleStage, PreparedText, Result,
        TextEngineBackend, TextRequest, TextRun, TextStep,
    },
    config::{Config, ImageModelConfig},
    coordinator::{Coordinator, LoadStep, ModelLoader, ShardLoader, TextOptions},
    moss_cond_cache::{MossCondCache, MossCondKey},
    native::{CatalogImageEntry, NativeImages},
    registry::{ModelKind, ModelRegistry, ModelSpec, ResidencyMode},
};

mod support;
use support::{CHUNK, Mock};

const GIB: u64 = 1_u64 << 30;
const MIB: usize = 1 << 20;

fn base_spec(id: &str, kind: ModelKind, wired_gib: u64, peak_gib: u64) -> ModelSpec {
    let wired = wired_gib * GIB;
    let peak = peak_gib * GIB;
    ModelSpec {
        id: id.into(),
        kind,
        family: match kind {
            ModelKind::Text => "mock-llm".into(),
            ModelKind::Image => "moss-image".into(),
            ModelKind::Upscale => "upscale".into(),
        },
        path: PathBuf::from(format!("/virtual/{id}")),
        max_position_embeddings: if kind == ModelKind::Text { 1_048_576 } else { 0 },
        weights_digest: format!("digest-{id}-v1"),
        disk_fingerprint: None,
        precision: PrecisionMode::Auto,
        convert_target: "auto".into(),
        quant_cache_dir: None,
        residency_mode: ResidencyMode::Auto,
        preload: false,
        pinned: false,
        idle_ttl_ms: 0,
        switch_aging_ms: 15_000,
        queue_wait_timeout_ms: 60_000,
        load_timeout_ms: 180_000,
        min_residency_override_ms: Some(0),
        estimate_available: true,
        full_wired_bytes: wired,
        full_peak_bytes: peak,
        min_wired_bytes: wired,
        min_peak_bytes: peak,
        load_peak_wired_bytes: wired,
        load_peak_bytes: peak,
        l1_reclaimable_bytes: 0,
        lane_base_bytes: GIB,
        lane_bytes_per_token: 0,
        lane_reserve_tokens: 16,
        default_for: Vec::new(),
        image_profile: None,
    }
}

fn budget_64g(max_active_lanes: usize) -> DualGateBudget {
    DualGateBudget {
        metal_cap_bytes: 64 * GIB,
        policy_cap_bytes: 64 * GIB,
        os_reserve_bytes: 8 * GIB,
        max_active_lanes,
    }
}

fn admission_cfg(budget: DualGateBudget) -> AdmissionConfig {
    AdmissionConfig {
        budget,
        max_queued: 128,
        max_queue_bytes: 64 * MIB,
        max_stall_ms: 60_000,
        native_working_set_bytes: None,
    }
}

#[derive(Default)]
struct RecordingLimitBackend {
    events: Arc<Mutex<Vec<String>>>,
    wired: Mutex<u64>,
    cache: Mutex<u64>,
}

impl RecordingLimitBackend {
    fn new(wired: u64, cache: u64) -> Self {
        Self {
            events: Arc::new(Mutex::new(Vec::new())),
            wired: Mutex::new(wired),
            cache: Mutex::new(cache),
        }
    }
}

impl LimitBackend for RecordingLimitBackend {
    fn exchange_wired_limit(&self, requested: u64) -> std::result::Result<u64, String> {
        let mut wired = self.wired.lock().unwrap_or_else(|e| e.into_inner());
        let prev = *wired;
        *wired = requested;
        self.events
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(format!("wired:{requested}"));
        Ok(prev)
    }

    fn exchange_cache_limit(&self, requested: u64) -> std::result::Result<u64, String> {
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        let prev = *cache;
        *cache = requested;
        self.events
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(format!("cache:{requested}"));
        Ok(prev)
    }

    fn purge_tls_caches(&self) {
        self.events
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push("purge_tls".into());
    }

    fn sync_all_streams(&self) -> std::result::Result<(), String> {
        self.events
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push("sync_all".into());
        Ok(())
    }

    fn clear_cache(&self) -> std::result::Result<(), String> {
        self.events
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push("clear_cache".into());
        Ok(())
    }

    fn memory_counters(&self) -> Option<UnloadBarrierSnapshot> {
        Some(UnloadBarrierSnapshot::default())
    }
}

struct MockTextBackend {
    models: Vec<Model>,
}

impl TextEngineBackend for MockTextBackend {
    fn models(&self) -> Vec<Model> {
        self.models.clone()
    }

    fn prepare(&self, request: TextRequest) -> Result<PreparedText> {
        Ok(PreparedText {
            vision_bytes: 0,
            lane: LaneSpec {
                open: SessionOpen {
                    prompt: vec![1; CHUNK],
                    context: None,
                    stop_ids: Vec::new(),
                    mode: PrecisionMode::Auto,
                    plan: Plan::EXACT,
                    mtp: false, dflash2: false,
                    qsa_paging: Default::default(),
                    snapshots: None, media: Vec::new() },
                readout: Readout {
                    spec: request.sampling,
                    mask: None,
                },
                limit: 1,
            },
            budget: LaneBudget {
                base: GIB,
                per_token: 0,
                step_tokens: 16,
                max_tokens: CHUNK as u64 + 1,
                growth_peak_per_token: 0,
                deepseek41: None,
                qsa_paged: None,
            },
            run: Box::new(MockTextRun {
                id: request.id,
                model_id: request.model.id,
                done: false,
            }),
        })
    }
}

struct MockTextRun {
    id: String,
    model_id: String,
    done: bool,
}

impl TextRun for MockTextRun {
    fn start(&mut self, _: Opened, token: u32) -> Result<TextStep> {
        self.done = true;
        Ok(TextStep::Finished {
            events: vec![
                E::ResponseStarted {
                    response_id: self.id.clone(),
                    input_tokens: CHUNK as u64,
                    cached_tokens: 0,
                },
                E::OutputTextDelta {
                    item_index: 0,
                    text: format!("{}:{token}", self.model_id),
                },
            ],
            terminal: E::Completed {
                output_tokens: 1,
                stop_reason: StopReason::EndTurn,
                replay_segments: Vec::new(),
                tip_block_key: None,
            },
        })
    }

    fn accept(&mut self, _: u32) -> Result<TextStep> {
        unreachable!()
    }

    fn finish_on_memory_pressure(&mut self, fault: Fault) -> Result<TextStep> {
        Err(fault)
    }

    fn interrupt(&mut self) -> E {
        E::Interrupted {
            output_tokens: 0,
            rolled_back_to_turn_start: true,
        }
    }
}

struct MockCrossModalDeviceState {
    arbiter: Arc<WiredLimitArbiter<RecordingLimitBackend>>,
    live_models: Mutex<BTreeSet<String>>,
    l1_evicts: Mutex<Vec<(String, u64)>>,
    l2_drops: Mutex<Vec<String>>,
    moss_cond_entries: Arc<AtomicUsize>,
    upscale_drops: Arc<AtomicUsize>,
    max_concurrent_models: Arc<AtomicUsize>,
}

impl MockCrossModalDeviceState {
    fn new(arbiter: Arc<WiredLimitArbiter<RecordingLimitBackend>>) -> Self {
        Self {
            arbiter,
            live_models: Mutex::new(BTreeSet::new()),
            l1_evicts: Mutex::new(Vec::new()),
            l2_drops: Mutex::new(Vec::new()),
            moss_cond_entries: Arc::new(AtomicUsize::new(0)),
            upscale_drops: Arc::new(AtomicUsize::new(0)),
            max_concurrent_models: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn record_insert(&self, id: &str) {
        let mut live = self.live_models.lock().unwrap();
        live.insert(id.to_owned());
        let len = live.len();
        self.max_concurrent_models.fetch_max(len, Ordering::Relaxed);
    }

    fn record_remove(&self, id: &str) {
        self.live_models.lock().unwrap().remove(id);
        self.l2_drops.lock().unwrap().push(id.to_owned());
    }
}

struct MockMossDevice {
    id: String,
    staged: bool,
    cond_cache: MossCondCache<Arc<Vec<u8>>>,
    cond_disabled: bool,
    slot: Option<WiredSlotId>,
    state: Arc<MockCrossModalDeviceState>,
    cond_file: PathBuf,
    tok_file: PathBuf,
    cond_entry_bytes: usize,
    encode_calls: Arc<AtomicUsize>,
}

impl ImageDevice for MockMossDevice {
    fn evict_l1(&mut self) -> u64 {
        let reclaimed = self.cond_cache.bytes_resident() as u64;
        self.cond_cache.clear();
        self.cond_disabled = true;
        self.state.moss_cond_entries.store(0, Ordering::Relaxed);
        let _ = self.state.arbiter.purge_and_sync();
        self.state
            .l1_evicts
            .lock()
            .unwrap()
            .push((self.id.clone(), reclaimed));
        reclaimed
    }

    fn l1_resident_bytes(&self) -> u64 {
        self.cond_cache.bytes_resident() as u64
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

impl Drop for MockMossDevice {
    fn drop(&mut self) {
        self.cond_cache.clear();
        self.state.moss_cond_entries.store(0, Ordering::Relaxed);
        if let Some(slot) = self.slot.take() {
            let _ = self.state.arbiter.complete_unload_barrier(slot);
        }
        if !self.staged {
            self.state.record_remove(&self.id);
        }
    }
}

struct MockUpscaleDevice {
    id: String,
    slot: Option<WiredSlotId>,
    state: Arc<MockCrossModalDeviceState>,
}

impl ImageDevice for MockUpscaleDevice {
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

impl Drop for MockUpscaleDevice {
    fn drop(&mut self) {
        if let Some(slot) = self.slot.take() {
            let _ = self.state.arbiter.complete_unload_barrier(slot);
        }
        self.state.upscale_drops.fetch_add(1, Ordering::Relaxed);
        self.state.record_remove(&self.id);
    }
}

struct MockArbiterTextDevice {
    id: String,
    inner: Mock,
    slot: Option<WiredSlotId>,
    state: Arc<MockCrossModalDeviceState>,
}

impl Drop for MockArbiterTextDevice {
    fn drop(&mut self) {
        if let Some(slot) = self.slot.take() {
            let _ = self.state.arbiter.complete_unload_barrier(slot);
        }
        self.state.record_remove(&self.id);
    }
}

impl vesperforge::text_engine::Device for MockArbiterTextDevice {
    fn defers_prefill(&self) -> bool {
        self.inner.defers_prefill()
    }
    fn open(&mut self, slot: usize, open: SessionOpen) -> std::result::Result<Opened, vesperforge::text::TextError> {
        self.inner.open(slot, open)
    }
    fn close(&mut self, slot: usize) {
        self.inner.close(slot)
    }
    fn retire(&mut self, slot: usize) -> bool {
        self.inner.retire(slot)
    }
    fn retired_due(&self, slots: &[usize]) -> Option<&'static str> {
        self.inner.retired_due(slots)
    }
    fn release_retired(&mut self, reason: &'static str) {
        self.inner.release_retired(reason)
    }
    fn set_context_limit(&mut self, slot: usize, context_len: usize) -> std::result::Result<(), vesperforge::text::TextError> {
        self.inner.set_context_limit(slot, context_len)
    }
    fn facts(&self, slot: usize) -> vesperforge::text_engine::Facts {
        self.inner.facts(slot)
    }
    fn batch_mtp(&self) -> bool {
        self.inner.batch_mtp()
    }
    fn prefill(&mut self, slot: usize, readout: &Readout) -> std::result::Result<Option<u32>, vesperforge::text::TextError> {
        self.inner.prefill(slot, readout)
    }
    fn prefill_cohort(&mut self, slots: &[usize], readouts: &[Readout]) -> Vec<std::result::Result<vesperforge::text::CohortPrefill, vesperforge::text::TextError>> {
        self.inner.prefill_cohort(slots, readouts)
    }
    fn decode(&mut self, lanes: &[(usize, u32)]) -> Vec<std::result::Result<u32, vesperforge::text::TextError>> {
        self.inner.decode(lanes)
    }
    fn decode_one(&mut self, slot: usize, token: u32, readout: &Readout) -> std::result::Result<u32, vesperforge::text::TextError> {
        self.inner.decode_one(slot, token, readout)
    }
    fn mtp_draft(&mut self, slot: usize, token: u32) -> std::result::Result<u32, vesperforge::text::TextError> {
        self.inner.mtp_draft(slot, token)
    }
    fn mtp_verify(&mut self, lanes: &[(usize, u32, u32, usize)]) -> Vec<std::result::Result<vesperforge::text::MtpStep, vesperforge::text::TextError>> {
        self.inner.mtp_verify(lanes)
    }
    fn mtp_verify_constrained(&mut self, slot: usize, token: u32, draft: u32, max_rows: usize, constraint: &mut vesperforge::grammar::Constraint) -> std::result::Result<vesperforge::text::MtpStep, vesperforge::text::TextError> {
        self.inner.mtp_verify_constrained(slot, token, draft, max_rows, constraint)
    }
    fn dflash2_verify_constrained(&mut self, slot: usize, token: u32, max_rows: usize, readout: &vesperforge::text_engine::Readout, constraint: &mut vesperforge::grammar::Constraint) -> std::result::Result<vesperforge::text::DFlash2Step, vesperforge::text::TextError> {
        self.inner.dflash2_verify_constrained(slot, token, max_rows, readout, constraint)
    }
    fn copy_step(&mut self, slot: usize, token: u32, max_rows: usize) -> std::result::Result<vesperforge::text::CopyStep, vesperforge::text::TextError> {
        self.inner.copy_step(slot, token, max_rows)
    }
    fn capture(&mut self, slot: usize, ragged: bool) -> std::result::Result<Option<[u8; 32]>, vesperforge::text::TextError> {
        self.inner.capture(slot, ragged)
    }
    fn evict(&mut self) -> u64 {
        let freed = self.inner.evict();
        let _ = self.state.arbiter.purge_and_sync();
        self.state
            .l1_evicts
            .lock()
            .unwrap()
            .push((self.id.clone(), freed));
        freed
    }
    fn now(&self) -> Duration {
        self.inner.now()
    }
}

struct CrossModalLoader {
    budget: DualGateBudget,
    state: Arc<MockCrossModalDeviceState>,
    cond_file: PathBuf,
    tok_file: PathBuf,
    cond_entry_bytes: usize,
    moss_encode_calls: Arc<AtomicUsize>,
    moss_load_count: Arc<AtomicUsize>,
}

struct SingleStepCrossModalLoader {
    spec: ModelSpec,
    budget: DualGateBudget,
    state: Arc<MockCrossModalDeviceState>,
    cond_file: PathBuf,
    tok_file: PathBuf,
    cond_entry_bytes: usize,
    moss_encode_calls: Arc<AtomicUsize>,
    moss_load_count: Arc<AtomicUsize>,
}

impl ShardLoader for SingleStepCrossModalLoader {
    fn advance(&mut self) -> Result<LoadStep> {
        match self.spec.kind {
            ModelKind::Text => {
                let slot = self
                    .state
                    .arbiter
                    .acquire_slot(WiredDemand {
                        resident_wired_bytes: self.spec.full_wired_bytes,
                        target_wired_bytes: Some(self.spec.full_wired_bytes),
                        cache_limit_bytes: Some(4 * GIB),
                    })
                    .map_err(|e| Fault::new("device_unavailable", e))?;
                let (mut mock, _) = Mock::with_evict(None, None, self.spec.l1_reclaimable_bytes);
                if self.spec.l1_reclaimable_bytes > 0 {
                    mock.stream_at_load(self.spec.l1_reclaimable_bytes);
                }
                self.state.record_insert(&self.spec.id);
                Ok(LoadStep::Ready {
                    device: Box::new(MockArbiterTextDevice {
                        id: self.spec.id.clone(),
                        inner: mock,
                        slot: Some(slot),
                        state: self.state.clone(),
                    }),
                    resident_wired: self.spec.full_wired_bytes,
                    resident_peak: self.spec.full_peak_bytes,
                })
            }
            ModelKind::Image => {
                self.moss_load_count.fetch_add(1, Ordering::Relaxed);
                let eff = self.spec.effective_residency_mode(&self.budget);
                let staged = eff == ResidencyMode::StagedStreaming;
                if staged {
                    Ok(LoadStep::ReadyImage {
                        device: Box::new(MockMossDevice {
                            id: self.spec.id.clone(),
                            staged: true,
                            cond_cache: MossCondCache::new(4, (4 * GIB) as usize),
                            cond_disabled: true,
                            slot: None,
                            state: self.state.clone(),
                            cond_file: self.cond_file.clone(),
                            tok_file: self.tok_file.clone(),
                            cond_entry_bytes: self.cond_entry_bytes,
                            encode_calls: self.moss_encode_calls.clone(),
                        }),
                        resident_wired: 0,
                        resident_peak: 0,
                    })
                } else {
                    let slot = self
                        .state
                        .arbiter
                        .acquire_slot(WiredDemand {
                            resident_wired_bytes: self.spec.full_wired_bytes,
                            target_wired_bytes: Some(self.spec.full_wired_bytes),
                            cache_limit_bytes: Some(4 * GIB),
                        })
                        .map_err(|e| Fault::new("device_unavailable", e))?;
                    self.state.record_insert(&self.spec.id);
                    Ok(LoadStep::ReadyImage {
                        device: Box::new(MockMossDevice {
                            id: self.spec.id.clone(),
                            staged: false,
                            cond_cache: MossCondCache::new(4, (4 * GIB) as usize),
                            cond_disabled: false,
                            slot: Some(slot),
                            state: self.state.clone(),
                            cond_file: self.cond_file.clone(),
                            tok_file: self.tok_file.clone(),
                            cond_entry_bytes: self.cond_entry_bytes,
                            encode_calls: self.moss_encode_calls.clone(),
                        }),
                        resident_wired: self.spec.full_wired_bytes,
                        resident_peak: self.spec.full_peak_bytes,
                    })
                }
            }
            ModelKind::Upscale => {
                let slot = self
                    .state
                    .arbiter
                    .acquire_slot(WiredDemand {
                        resident_wired_bytes: self.spec.full_wired_bytes,
                        target_wired_bytes: Some(self.spec.full_wired_bytes),
                        cache_limit_bytes: Some(2 * GIB),
                    })
                    .map_err(|e| Fault::new("device_unavailable", e))?;
                self.state.record_insert(&self.spec.id);
                Ok(LoadStep::ReadyImage {
                    device: Box::new(MockUpscaleDevice {
                        id: self.spec.id.clone(),
                        slot: Some(slot),
                        state: self.state.clone(),
                    }),
                    resident_wired: self.spec.full_wired_bytes,
                    resident_peak: self.spec.full_peak_bytes,
                })
            }
        }
    }
}

impl ModelLoader for CrossModalLoader {
    fn start_load(&self, spec: &ModelSpec) -> Result<Box<dyn ShardLoader>> {
        Ok(Box::new(SingleStepCrossModalLoader {
            spec: spec.clone(),
            budget: self.budget,
            state: self.state.clone(),
            cond_file: self.cond_file.clone(),
            tok_file: self.tok_file.clone(),
            cond_entry_bytes: self.cond_entry_bytes,
            moss_encode_calls: self.moss_encode_calls.clone(),
            moss_load_count: self.moss_load_count.clone(),
        }))
    }
}

struct MockImageBackend {
    moss_id: String,
    moss_lane_memory: Memory,
    upscale_id: String,
    upscale_lane_memory: Memory,
    handoff_frame_bytes: usize,
    fail_upscale: Arc<AtomicBool>,
    gen_steps_before_done: u8,
    can_advance_gen: Option<Arc<dyn Fn() -> bool + Send + Sync>>,
    peak_handoff_observed: Arc<AtomicUsize>,
    handoff_pool_ref: Arc<Mutex<Option<Arc<Mutex<vf_serve::admission::HandoffPool>>>>>,
}

struct MockMossRun {
    steps_left: u8,
    handoff_only: bool,
    frame_bytes: usize,
    can_advance: Option<Arc<dyn Fn() -> bool + Send + Sync>>,
    _staged_slot: Option<(WiredSlotId, Arc<WiredLimitArbiter<RecordingLimitBackend>>)>,
}

impl Drop for MockMossRun {
    fn drop(&mut self) {
        if let Some((slot, arbiter)) = self._staged_slot.take() {
            let _ = arbiter.complete_unload_barrier(slot);
        }
    }
}

impl ImageRun for MockMossRun {
    fn advance(&mut self) -> Result<Option<Asset>> {
        match self.advance_stage()? {
            Some(ImageStageOutput::Asset(asset)) => Ok(Some(asset)),
            Some(ImageStageOutput::Handoff(_)) => Err(Fault::new(
                "internal_error",
                "Unexpected handoff stage output",
            )),
            None => Ok(None),
        }
    }

    fn advance_stage(&mut self) -> Result<Option<ImageStageOutput>> {
        if self.can_advance.as_ref().is_some_and(|ready| !ready()) {
            return Ok(None);
        }
        if self.steps_left > 1 {
            self.steps_left -= 1;
            return Ok(None);
        }
        if self.handoff_only {
            Ok(Some(ImageStageOutput::Handoff(HandoffFrame {
                width: 64,
                height: 64,
                channels: 4,
                data: HandoffPixels::U8(vec![0xAB; self.frame_bytes]),
            })))
        } else {
            Ok(Some(ImageStageOutput::Asset(Asset {
                media_type: "image/png",
                bytes: vec![0x89, 0x50, 0x4e, 0x47],
            })))
        }
    }
}

struct MockUpscaleRun {
    fail: bool,
    handoff_pool: Option<Arc<Mutex<vf_serve::admission::HandoffPool>>>,
    peak_observed: Arc<AtomicUsize>,
}

impl ImageRun for MockUpscaleRun {
    fn advance(&mut self) -> Result<Option<Asset>> {
        if let Some(pool) = &self.handoff_pool {
            let used = pool.lock().unwrap().used_bytes();
            self.peak_observed.fetch_max(used, Ordering::Relaxed);
        }
        if self.fail {
            return Err(Fault::new("device_unavailable", "Injected upscale failure"));
        }
        Ok(Some(Asset {
            media_type: "image/png",
            bytes: vec![0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a],
        }))
    }
}

impl ImageEngineBackend for MockImageBackend {
    fn prepare(&self, _: ImageJob) -> Result<Prepared<dyn ImageRun>> {
        Err(Fault::new("unsupported_backend", "Use prepare_on_device"))
    }

    fn prepare_on_device(&self, request: ImageJob) -> Result<PreparedImage> {
        match request {
            ImageJob::Generate {
                model,
                prompt,
                post_processors,
                ..
            } => {
                let has_upscale = post_processors
                    .iter()
                    .any(|p| matches!(p, ProcessorSpec::Upscale(_)));
                let steps = self.gen_steps_before_done;
                let frame_bytes = if prompt.contains("huge") {
                    self.handoff_frame_bytes * 2
                } else {
                    self.handoff_frame_bytes
                };
                let can_advance = self.can_advance_gen.clone();
                let prompt_tokens: Vec<u32> = prompt.bytes().map(u32::from).collect();
                let resolved_model = if model.is_empty() {
                    self.moss_id.clone()
                } else {
                    model
                };
                    let actual_frame_bytes = if prompt.contains("runtime_overflow") {
                        frame_bytes + 4096
                    } else {
                        frame_bytes
                    };
                    let make_gen_stage = |handoff_only: bool| PreparedStage {
                    model_id: resolved_model.clone(),
                    memory: self.moss_lane_memory,
                    load_if_single: None,
                    start: Box::new(move |device| {
                        let Some(moss) = device.as_any_mut().downcast_mut::<MockMossDevice>()
                        else {
                            return Err(Fault::new("device_unavailable", "Not a MOSS device"));
                        };
                        let staged_slot = if moss.staged {
                            let slot = moss
                                .state
                                .arbiter
                                .acquire_slot(WiredDemand {
                                    resident_wired_bytes: 24 * GIB,
                                    target_wired_bytes: Some(24 * GIB),
                                    cache_limit_bytes: Some(4 * GIB),
                                })
                                .map_err(|e| Fault::new("device_unavailable", e))?;
                            Some((slot, moss.state.arbiter.clone()))
                        } else {
                            None
                        };
                        if !moss.cond_disabled {
                            let key = MossCondKey::from_paths(
                                &moss.cond_file,
                                &moss.tok_file,
                                prompt_tokens,
                                vec![0],
                                3.0,
                                1,
                            )
                            .map_err(|_| Fault::new("internal_error", "MockCondKey build failed"))?;
                            let encode_calls = moss.encode_calls.clone();
                            let entry_bytes = moss.cond_entry_bytes;
                            moss.cond_cache
                                .get_or_try_insert_with(key, || -> Result<(Arc<Vec<u8>>, usize)> {
                                    encode_calls.fetch_add(1, Ordering::Relaxed);
                                    Ok((Arc::new(vec![1u8; 32]), entry_bytes))
                                })?;
                            moss.state
                                .moss_cond_entries
                                .store(moss.cond_cache.len(), Ordering::Relaxed);
                        } else {
                            moss.encode_calls.fetch_add(1, Ordering::Relaxed);
                        }
                        Ok(Box::new(MockMossRun {
                            steps_left: steps,
                            handoff_only,
                            frame_bytes: actual_frame_bytes,
                            can_advance,
                            _staged_slot: staged_slot,
                        }))
                    }),
                };
                if !has_upscale {
                    Ok(PreparedImage::Device(make_gen_stage(false)))
                } else {
                    let fail_up = self.fail_upscale.clone();
                    let peak_obs = self.peak_handoff_observed.clone();
                    let pool_ref = self.handoff_pool_ref.lock().unwrap().clone();
                    Ok(PreparedImage::GenThenUpscale(PreparedPipeline {
                        gen_stage: make_gen_stage(true),
                        handoff_bytes: frame_bytes,
                        upscale_stages: vec![PreparedUpscaleStage {
                            model_id: self.upscale_id.clone(),
                            memory: self.upscale_lane_memory,
                            max_following_handoff_bytes: 0,
                            load_if_single: None,
                            start: Box::new(move |device, frame, _is_last| {
                                assert_eq!(frame.byte_len(), frame_bytes);
                                let Some(_) =
                                    device.as_any_mut().downcast_mut::<MockUpscaleDevice>()
                                else {
                                    return Err(Fault::new(
                                        "device_unavailable",
                                        "Not an upscale device",
                                    ));
                                };
                                Ok(Box::new(MockUpscaleRun {
                                    fail: fail_up.load(Ordering::Relaxed),
                                    handoff_pool: pool_ref,
                                    peak_observed: peak_obs,
                                }))
                            }),
                        }],
                    }))
                }
            }
            ImageJob::Upscale { model, .. } => Ok(PreparedImage::Device(PreparedStage {
                model_id: model,
                memory: self.upscale_lane_memory,
                load_if_single: None,
                start: Box::new(|device| {
                    let Some(_) = device.as_any_mut().downcast_mut::<MockUpscaleDevice>() else {
                        return Err(Fault::new("device_unavailable", "Not an upscale device"));
                    };
                    Ok(Box::new(MockUpscaleRun {
                        fail: false,
                        handoff_pool: None,
                        peak_observed: Arc::new(AtomicUsize::new(0)),
                    }))
                }),
            })),
        }
    }
}

/// 1. Cross-modal LLM <-> MOSS L1/L2 mutual eviction under a 64G budget.
/// Verifies 6-step unload barrier, `MossCondCache` L1 eviction with real reclaimed bytes,
/// L2 eviction of idle `ResidentDiT` MOSS, and `/v1/models` + `/vf/v1/models/{id}/{load,unload}` + `/metrics`.
#[tokio::test]
async fn scenario_1_cross_modal_llm_moss_l1_l2_mutual_eviction() {
    let dir = tempfile::tempdir().unwrap();
    let enc = dir.path().join("text_encoder.safetensors");
    let tok = dir.path().join("tokenizer.json");
    fs::write(&enc, b"enc-weights").unwrap();
    fs::write(&tok, b"{}").unwrap();

    let mut llm_spec = base_spec("llm-40g", ModelKind::Text, 40, 40);
    llm_spec.l1_reclaimable_bytes = 2 * GIB;
    llm_spec.min_wired_bytes = 38 * GIB;
    llm_spec.min_peak_bytes = 38 * GIB;
    llm_spec.default_for = vec!["text".into()];

    let mut moss_spec = base_spec("moss-image", ModelKind::Image, 24, 26);
    moss_spec.residency_mode = ResidencyMode::ResidentDit;
    moss_spec.l1_reclaimable_bytes = 0;
    moss_spec.min_wired_bytes = 24 * GIB;
    moss_spec.min_peak_bytes = 26 * GIB;
    moss_spec.lane_base_bytes = 2 * GIB;
    moss_spec.default_for = vec!["image".into()];

    let mut up_spec = base_spec("upscaler-x4", ModelKind::Upscale, 2, 4);
    up_spec.default_for = vec!["upscale".into()];

    let registry = ModelRegistry::new(vec![llm_spec, moss_spec, up_spec]).unwrap();
    let shared_registry = Arc::new(registry.clone());
    let budget = budget_64g(4);

    let backend = RecordingLimitBackend::new(8 * GIB, 8 * GIB);
    let barrier_events = backend.events.clone();
    let arbiter = Arc::new(WiredLimitArbiter::with_backend(
        backend,
        Some(budget.metal_cap_bytes),
        Some(4 * GIB),
    ));
    let state = Arc::new(MockCrossModalDeviceState::new(arbiter.clone()));
    let encode_calls = Arc::new(AtomicUsize::new(0));
    let moss_loads = Arc::new(AtomicUsize::new(0));
    let loader = Arc::new(CrossModalLoader {
        budget,
        state: state.clone(),
        cond_file: enc,
        tok_file: tok,
        cond_entry_bytes: GIB as usize,
        moss_encode_calls: encode_calls.clone(),
        moss_load_count: moss_loads.clone(),
    });
    let device = Coordinator::with_multi_model(
        admission_cfg(budget),
        Duration::from_millis(25),
        || 128 * GIB,
        TextOptions {
            stall_limit: Duration::from_secs(5),
        },
        registry,
        loader,
    )
    .unwrap()
    .with_memory_pressure_sampler(|| 0);

    let text_backend = Arc::new(MockTextBackend {
        models: vec![Model {
            id: "llm-40g".into(),
            max_position_embeddings: 1_048_576,
        }],
    });
    let image_backend = Arc::new(MockImageBackend {
        moss_id: "moss-image".into(),
        moss_lane_memory: Memory {
            wired: 2 * GIB,
            peak: 2 * GIB,
        },
        upscale_id: "upscaler-x4".into(),
        upscale_lane_memory: Memory {
            wired: GIB,
            peak: 2 * GIB,
        },
        handoff_frame_bytes: 4 * MIB,
        fail_upscale: Arc::new(AtomicBool::new(false)),
        gen_steps_before_done: 1,
        can_advance_gen: None,
        peak_handoff_observed: Arc::new(AtomicUsize::new(0)),
        handoff_pool_ref: Arc::new(Mutex::new(None)),
    });
    let config = Config {
        database: dir.path().join("cross_modal.sqlite"),
        ..Config::default()
    };
    let app = App::with_context_and_registry(
        config,
        None,
        text_backend,
        image_backend,
        device,
        Arc::new(vf_serve::backend::NoContextStore),
        Some(shared_registry),
    )
    .await
    .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let router = app.router();
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    let client = Client::new();

    // Step 1: Load and run LLM (40G resident).
    let r1: Value = client
        .post(format!("{base}/v1/responses"))
        .json(&json!({"model": "llm-40g", "input": "hello"}))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(r1["status"], "completed");
    assert_eq!(arbiter.active_slot_count(), 1);

    // Step 2: MOSS image generation request triggers L1 -> L2 eviction of idle LLM and loads MOSS.
    let img1: Value = client
        .post(format!("{base}/v1/images/generations"))
        .json(&json!({"prompt": "harbor sunset", "size": "256x256"}))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(img1["data"][0]["b64_json"].is_string());
    assert_eq!(encode_calls.load(Ordering::Relaxed), 1);

    // Second identical prompt reuses MossCondCache (encode_calls stays 1).
    let img2: Value = client
        .post(format!("{base}/v1/images/generations"))
        .json(&json!({"prompt": "harbor sunset", "size": "256x256"}))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(img2["data"][0]["b64_json"].is_string());
    assert_eq!(encode_calls.load(Ordering::Relaxed), 1);
    assert_eq!(state.moss_cond_entries.load(Ordering::Relaxed), 1);

    // LLM was L2-evicted through the barrier.
    assert!(
        state
            .l2_drops
            .lock()
            .unwrap()
            .contains(&"llm-40g".to_owned())
    );
    let models_mid: Value = client
        .get(format!("{base}/v1/models"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let moss_mid = models_mid["data"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["id"] == "moss-image")
        .unwrap();
    assert_eq!(moss_mid["state"], "loaded");
    assert_eq!(moss_mid["kind"], "image");
    assert_eq!(moss_mid["resident_wired_bytes"], 25 * GIB);

    // Step 3: LLM request again clears MossCondCache (L1) and L2-evicts idle MOSS, then reloads LLM.
    let r2: Value = client
        .post(format!("{base}/v1/responses"))
        .json(&json!({"model": "llm-40g", "input": "back again"}))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(r2["status"], "completed");

    assert_eq!(state.moss_cond_entries.load(Ordering::Relaxed), 0);
    assert!(
        state
            .l2_drops
            .lock()
            .unwrap()
            .contains(&"moss-image".to_owned()),
        "idle ResidentDiT MOSS must be L2-evicted when LLM reloads"
    );

    // Control plane /load and /unload on Upscaler + /metrics check.
    let mut up_load: Value = client
        .post(format!("{base}/vf/v1/models/upscaler-x4/load"))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(matches!(up_load["state"].as_str(), Some("loading" | "loaded")));
    tokio::time::timeout(Duration::from_secs(5), async {
        while up_load["state"] != "loaded" {
            tokio::time::sleep(Duration::from_millis(10)).await;
            let models: Value = client
                .get(format!("{base}/v1/models"))
                .send()
                .await
                .unwrap()
                .json()
                .await
                .unwrap();
            up_load = models["data"]
                .as_array()
                .unwrap()
                .iter()
                .find(|m| m["id"] == "upscaler-x4")
                .unwrap()
                .clone();
        }
    })
    .await
    .expect("upscaler must finish loading");
    assert_eq!(up_load["state"], "loaded");
    assert_eq!(up_load["kind"], "upscale");
    assert_eq!(up_load["resident_wired_bytes"], 2 * GIB);

    let metrics_text = client
        .get(format!("{base}/metrics"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(metrics_text.contains("vf_model_resident_wired_bytes{model=\"moss-image\""));
    assert!(metrics_text.contains("vf_model_resident_wired_bytes{model=\"upscaler-x4\",state=\"loaded\"}"));
    assert!(metrics_text.contains("vf_model_evictions_total{model=\"moss-image\"} 1"));
    assert!(metrics_text.contains("vf_handoff_used_bytes 0"));
    assert!(metrics_text.contains(&format!("vf_os_available_bytes {}\n", 128 * GIB)), "{metrics_text}");
    for gate in ["wired", "peak", "os"] {
        assert!(metrics_text.contains(&format!("vf_admission_shortfall_bytes{{gate=\"{gate}\"}} ")), "{metrics_text}");
    }
    assert!(metrics_text.contains("vf_admission_shortfall_os_available_bytes "), "{metrics_text}");

    let up_unload: Value = client
        .post(format!("{base}/vf/v1/models/upscaler-x4/unload"))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(up_unload["state"], "cold");
    assert_eq!(up_unload["evict_count"], 1);

    // Shutdown drains and drops all resident models, zeroing WiredLimitArbiter slots.
    app.begin_shutdown();
    server.abort();
    let _ = server.await;
    app.drained().await;
    drop(app);
    assert_eq!(arbiter.active_slot_count(), 0);
    {
        let recorded = barrier_events.lock().unwrap();
        assert!(recorded.iter().any(|e| e == "purge_tls"));
        assert!(recorded.iter().any(|e| e == "sync_all"));
        assert!(recorded.iter().any(|e| e == "clear_cache"));
    }
    assert_eq!(arbiter.current_limits(), (None, Some(4 * GIB)));
    assert!(state.live_models.lock().unwrap().is_empty());

    // Also verify L1-only reclaim on MOSS when live MossCondCache bytes exist and shrink is zero when empty.
    let mut moss_l1_only = base_spec("moss-image", ModelKind::Image, 24, 24);
    moss_l1_only.residency_mode = ResidencyMode::ResidentDit;
    moss_l1_only.l1_reclaimable_bytes = 0;
    moss_l1_only.min_wired_bytes = 24 * GIB;
    moss_l1_only.min_peak_bytes = 24 * GIB;
    let small_llm = base_spec("llm-40g", ModelKind::Text, 40, 40);
    let reg_l1 = ModelRegistry::new(vec![moss_l1_only, small_llm]).unwrap();
    let mut engine_l1 = AdmissionEngine::new(admission_cfg(budget_64g(4)), reg_l1).unwrap();
    let acts = engine_l1.request_manual_load("moss-image", 100, 128 * GIB).unwrap();
    let (g_m, op_m) = acts
        .iter()
        .find_map(|a| match a {
            vf_serve::admission::Action::StartLoad {
                generation, op_id, ..
            } => Some((*generation, *op_id)),
            _ => None,
        })
        .unwrap();
    engine_l1.on_load_complete("moss-image", g_m, op_m, 24 * GIB, 24 * GIB, 200, 200, 128 * GIB);
    engine_l1.sync_l1_cache_bytes("moss-image", 2 * GIB);
    assert_eq!(
        engine_l1.snapshots().iter().find(|s| s.id == "moss-image").unwrap().resident_wired_bytes,
        26 * GIB
    );
    // Asking for 40G LLM with 64G cap needs 26 + 40 - 64 = 2G shortfall -> L1-only evicts MOSS without L2!
    let (_t, acts2) = engine_l1
        .enqueue(
            QueueRequest {
                model_id: "llm-40g".into(),
                lane_memory: Memory { wired: 0, peak: 0 },
                payload_bytes: 16,
                enqueued_at_ms: 300,
            },
            300,
            128 * GIB,
        )
        .unwrap();
    let l1_op = acts2
        .iter()
        .find_map(|a| match a {
            vf_serve::admission::Action::EvictL1 {
                model_id, op_id, ..
            } if model_id == "moss-image" => Some(*op_id),
            _ => None,
        })
        .expect("shortfall equal to MossCondCache must trigger EvictL1 without EvictL2");
    assert!(!acts2.iter().any(|a| matches!(a, vf_serve::admission::Action::EvictL2 { .. })));
    let (ok, follow) = engine_l1.on_l1_complete("moss-image", g_m, l1_op, 2 * GIB, 310, 128 * GIB);
    assert!(ok);
    assert!(follow.iter().any(|a| matches!(a, vf_serve::admission::Action::StartLoad { model_id, .. } if model_id == "llm-40g")));
    let moss_after_l1 = engine_l1
        .snapshots()
        .into_iter()
        .find(|s| s.id == "moss-image")
        .unwrap();
    assert_eq!(moss_after_l1.residency_tier, "l1_degraded");
    assert_eq!(moss_after_l1.resident_wired_bytes, 24 * GIB);
    assert_eq!(moss_after_l1.evict_count, 0);
}

/// 2. Automatic `ResidentDiT` vs `StagedStreaming` selection from `ResidencyMode::Auto`.
/// Abundant 256G budget keeps DiT+VAE resident (`l0_full`), while compact 64G budget selects
/// `StagedStreaming` (`staged`, 0 idle resident bytes, zero eviction of co-resident text).
#[tokio::test]
async fn scenario_2_resident_dit_vs_staged_streaming_auto_selection() {
    let mut moss_auto = base_spec("moss-image", ModelKind::Image, 24, 33);
    moss_auto.residency_mode = ResidencyMode::Auto;
    moss_auto.l1_reclaimable_bytes = 64 * MIB as u64;
    moss_auto.lane_base_bytes = 2 * GIB;
    moss_auto.default_for = vec!["image".into()];

    let abundant = DualGateBudget::for_host_memory(256 * GIB);
    let compact = DualGateBudget::for_host_memory(64 * GIB);
    assert_eq!(
        moss_auto.effective_residency_mode(&abundant),
        ResidencyMode::ResidentDit
    );
    assert_eq!(
        moss_auto.effective_residency_mode(&compact),
        ResidencyMode::StagedStreaming
    );

    // Run real App under compact 64G budget alongside a 20G text model.
    let dir = tempfile::tempdir().unwrap();
    let enc = dir.path().join("enc.safetensors");
    let tok = dir.path().join("tok.json");
    fs::write(&enc, b"enc").unwrap();
    fs::write(&tok, b"{}").unwrap();

    let mut llm = base_spec("llm-20g", ModelKind::Text, 20, 20);
    llm.default_for = vec!["text".into()];

    let reg = ModelRegistry::new(vec![llm, moss_auto.clone()]).unwrap();
    let shared_reg = Arc::new(reg.clone());
    let arbiter = Arc::new(WiredLimitArbiter::with_backend(
        RecordingLimitBackend::new(8 * GIB, 8 * GIB),
        Some(compact.metal_cap_bytes),
        Some(4 * GIB),
    ));
    let state = Arc::new(MockCrossModalDeviceState::new(arbiter.clone()));
    let encode_calls = Arc::new(AtomicUsize::new(0));
    let moss_loads = Arc::new(AtomicUsize::new(0));
    let loader = Arc::new(CrossModalLoader {
        budget: compact,
        state: state.clone(),
        cond_file: enc,
        tok_file: tok,
        cond_entry_bytes: 16 * MIB,
        moss_encode_calls: encode_calls,
        moss_load_count: moss_loads,
    });
    let device = Coordinator::with_multi_model(
        admission_cfg(compact),
        Duration::from_millis(25),
        || 128 * GIB,
        TextOptions {
            stall_limit: Duration::from_secs(5),
        },
        reg,
        loader,
    )
    .unwrap()
    .with_memory_pressure_sampler(|| 0);
    let image_backend = Arc::new(MockImageBackend {
        moss_id: "moss-image".into(),
        moss_lane_memory: moss_auto.image_lane_memory(ResidencyMode::StagedStreaming),
        upscale_id: "none".into(),
        upscale_lane_memory: Memory::default(),
        handoff_frame_bytes: 0,
        fail_upscale: Arc::new(AtomicBool::new(false)),
        gen_steps_before_done: 2,
        can_advance_gen: None,
        peak_handoff_observed: Arc::new(AtomicUsize::new(0)),
        handoff_pool_ref: Arc::new(Mutex::new(None)),
    });
    let text_backend = Arc::new(MockTextBackend {
        models: vec![Model {
            id: "llm-20g".into(),
            max_position_embeddings: 1_048_576,
        }],
    });
    let config = Config {
        database: dir.path().join("staged.sqlite"),
        ..Config::default()
    };
    let app = App::with_context_and_registry(
        config,
        None,
        text_backend,
        image_backend,
        device,
        Arc::new(vf_serve::backend::NoContextStore),
        Some(shared_reg),
    )
    .await
    .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let router = app.router();
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    let client = Client::new();

    // Load 20G LLM, then run StagedStreaming MOSS (24G wired / 33G peak).
    // Note 20G + 33G = 53G <= 56G policy_cap and 20G + 24G = 44G <= 52G metal_cap!
    let r: Value = client
        .post(format!("{base}/v1/responses"))
        .json(&json!({"model": "llm-20g", "input": "warm"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(r["status"], "completed");

    let img: Value = client
        .post(format!("{base}/v1/images/generations"))
        .json(&json!({"prompt": "alpine ridge"}))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(img["data"][0]["b64_json"].is_string());

    let snaps = app.device.model_snapshots();
    let moss_snap = snaps.iter().find(|s| s.id == "moss-image").unwrap();
    assert_eq!(moss_snap.residency_tier, "staged");
    assert_eq!(moss_snap.resident_wired_bytes, 0);
    assert_eq!(moss_snap.resident_peak_bytes, 0);
    // Co-resident 20G LLM stayed loaded with 0 evictions.
    let llm_snap = snaps.iter().find(|s| s.id == "llm-20g").unwrap();
    assert_eq!(llm_snap.state, "loaded");
    assert_eq!(llm_snap.evict_count, 0);

    app.begin_shutdown();
    server.abort();
    let _ = server.await;
    app.drained().await;
    drop(app);
    assert_eq!(arbiter.active_slot_count(), 0);
}

/// 3. Zero-residual verification for `NativeImages` Upscaler + `WiredLimitArbiter`
/// using real synthetic Real-ESRGAN weights on Apple GPU (load -> infer -> unload -> shutdown).
static GLOBAL_MLX_TEST_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[tokio::test]
async fn scenario_3_native_upscaler_lifecycle_and_zero_residual_barrier() {
    let _mlx_guard = GLOBAL_MLX_TEST_LOCK.lock().await;
    let dir = tempfile::tempdir().unwrap();
    let weights_path = dir.path().join("realesr-general-x4v3.safetensors");
    let ckpt =
        synthetic_checkpoint(arch_of(UpscaleModelKind::RealEsrganGeneralX4V3), 19, DType::F16);
    fs::write(
        &weights_path,
        pth::write_safetensors(&ckpt, &Default::default()),
    )
    .unwrap();

    let toml_cfg = format!(
        r#"
        database = "{}"

        [defaults]
        min_residency_ms = 0

        [models."upscaler"]
        path = "{}"
        kind = "upscale"
        default_for = ["upscale"]
        "#,
        dir.path().join("native_up.sqlite").display(),
        weights_path.display(),
    );
    let config = Config::parse_toml(&toml_cfg).unwrap();
    let budget = budget_64g(4);
    let registry = ModelRegistry::from_config(&config).unwrap();
    let shared_registry = Arc::new(registry.clone());

    let mut upscale_catalog = BTreeMap::new();
    let up_spec = registry.get("upscaler").unwrap();
    upscale_catalog.insert(
        "upscaler".into(),
        (
            weights_path,
            up_spec.image_lane_memory(ResidencyMode::ResidentDit),
        ),
    );
    let native_images = Arc::new(
        NativeImages::from_catalog(BTreeMap::new(), upscale_catalog, None, None).unwrap(),
    );
    let device = Coordinator::with_multi_model(
        admission_cfg(budget),
        Duration::from_millis(50),
        || 64 * GIB,
        TextOptions {
            stall_limit: Duration::from_secs(5),
        },
        registry,
        native_images.clone(),
    )
    .unwrap()
    .with_memory_pressure_sampler(|| 0);
    let app = App::with_context_and_registry(
        config,
        None,
        Arc::new(vf_serve::native::NoText),
        native_images,
        device,
        Arc::new(vf_serve::backend::NoContextStore),
        Some(shared_registry),
    )
    .await
    .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let router = app.router();
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    let client = Client::new();

    // Run real GPU upscale -> loads Upscaler into vf-device ownership table.
    let mut px = Vec::with_capacity(16 * 16 * 3);
    for y in 0..16u8 {
        for x in 0..16u8 {
            px.extend_from_slice(&[x * 16, y * 16, x ^ y]);
        }
    }
    let png = ImageFrame::from_rgb8(16, 16, px)
        .unwrap()
        .encode(EncodeFormat::Png, 1.0)
        .unwrap();
    let resp: Value = client
        .post(format!("{base}/vf/v1/images/upscale"))
        .json(&json!({
            "model": "upscaler",
            "input": format!("data:image/png;base64,{}", STANDARD.encode(&png)),
            "scale": 4,
            "tile_size": 16,
        }))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    let out_bytes = STANDARD
        .decode(resp["data"][0]["b64_json"].as_str().unwrap())
        .unwrap();
    let out_frame = ImageFrame::decode(&out_bytes).unwrap();
    assert_eq!((out_frame.width(), out_frame.height()), (64, 64));

    let arbiter = WiredLimitArbiter::global();
    assert!(arbiter.active_slot_count() >= 1);
    let models_loaded: Value = client
        .get(format!("{base}/v1/models"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let up_loaded = models_loaded["data"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["id"] == "upscaler")
        .unwrap();
    assert_eq!(up_loaded["resident_peak_bytes"], up_loaded["resident_wired_bytes"]);

    // Explicit unload drops Upscaler via 6-step barrier and restores Cold state.
    let unloaded: Value = client
        .post(format!("{base}/vf/v1/models/upscaler/unload"))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(unloaded["state"], "cold");
    assert_eq!(unloaded["evict_count"], 1);
    assert_eq!(arbiter.active_slot_count(), 0);
    assert_eq!(arbiter.current_limits(), (None, None));

    // Reload and run once more, then shut down Coordinator and verify 0 slots remain.
    let resp2: Value = client
        .post(format!("{base}/vf/v1/images/upscale"))
        .json(&json!({
            "model": "upscaler",
            "input": format!("data:image/png;base64,{}", STANDARD.encode(&png)),
            "scale": 4,
            "tile_size": 16,
        }))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(resp2["data"][0]["b64_json"].is_string());

    app.begin_shutdown();
    server.abort();
    let _ = server.await;
    app.drained().await;
    drop(app);
    assert_eq!(arbiter.active_slot_count(), 0);
    assert_eq!(arbiter.current_limits(), (None, None));
}

/// 4. Concurrent `gen -> upscale` bounded by `handoff_max_bytes` with zero deadlock,
/// mutual exclusion between MOSS and Upscaler under 64G cap, cancellation release,
/// failure release, and oversized payload rejection.
#[tokio::test]
async fn scenario_4_concurrent_gen_to_upscale_handoff_no_deadlock() {
    let dir = tempfile::tempdir().unwrap();
    let enc = dir.path().join("enc.safetensors");
    let tok = dir.path().join("tok.json");
    fs::write(&enc, b"enc").unwrap();
    fs::write(&tok, b"{}").unwrap();

    // MOSS = 40G and Upscaler = 30G cannot co-reside in 64G, forcing L2 eviction between Stage 1 and Stage 2.
    let mut moss_spec = base_spec("moss-image", ModelKind::Image, 40, 40);
    moss_spec.residency_mode = ResidencyMode::ResidentDit;
    moss_spec.lane_base_bytes = 2 * GIB;
    moss_spec.default_for = vec!["image".into()];

    let mut up_spec = base_spec("upscaler-x4", ModelKind::Upscale, 30, 30);
    up_spec.lane_base_bytes = 2 * GIB;
    up_spec.default_for = vec!["upscale".into()];

    let budget = budget_64g(4);
    let registry = ModelRegistry::new(vec![moss_spec, up_spec]).unwrap();
    let shared_registry = Arc::new(registry.clone());
    let arbiter = Arc::new(WiredLimitArbiter::with_backend(
        RecordingLimitBackend::new(8 * GIB, 8 * GIB),
        Some(budget.metal_cap_bytes),
        Some(4 * GIB),
    ));
    let state = Arc::new(MockCrossModalDeviceState::new(arbiter.clone()));
    let encode_calls = Arc::new(AtomicUsize::new(0));
    let moss_loads = Arc::new(AtomicUsize::new(0));
    let loader = Arc::new(CrossModalLoader {
        budget,
        state: state.clone(),
        cond_file: enc,
        tok_file: tok,
        cond_entry_bytes: 0,
        moss_encode_calls: encode_calls,
        moss_load_count: moss_loads,
    });
    let device = Coordinator::with_multi_model(
        admission_cfg(budget),
        Duration::from_millis(20),
        || 128 * GIB,
        TextOptions {
            stall_limit: Duration::from_secs(5),
        },
        registry,
        loader,
    )
    .unwrap()
    .with_memory_pressure_sampler(|| 0);

    let fail_upscale = Arc::new(AtomicBool::new(false));
    let peak_handoff_observed = Arc::new(AtomicUsize::new(0));
    let handoff_pool_ref = Arc::new(Mutex::new(None));
    let image_backend = Arc::new(MockImageBackend {
        moss_id: "moss-image".into(),
        moss_lane_memory: Memory {
            wired: 2 * GIB,
            peak: 2 * GIB,
        },
        upscale_id: "upscaler-x4".into(),
        upscale_lane_memory: Memory {
            wired: 2 * GIB,
            peak: 4 * GIB,
        },
        handoff_frame_bytes: 16 * MIB,
        fail_upscale: fail_upscale.clone(),
        gen_steps_before_done: 3,
        can_advance_gen: None,
        peak_handoff_observed: peak_handoff_observed.clone(),
        handoff_pool_ref: handoff_pool_ref.clone(),
    });
    // Cap handoff pool at 24 MiB so at most one 16 MiB frame fits at once while 4 jobs compete!
    let config = Config {
        database: dir.path().join("handoff.sqlite"),
        handoff_max_bytes: 24 * MIB,
        ..Config::default()
    };
    let app = App::with_context_and_registry(
        config,
        None,
        Arc::new(MockTextBackend { models: vec![] }),
        image_backend,
        device,
        Arc::new(vf_serve::backend::NoContextStore),
        Some(shared_reg_clone(&shared_registry)),
    )
    .await
    .unwrap();
    *handoff_pool_ref.lock().unwrap() = Some(app.handoff.clone());

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let router = app.router();
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    let client = Client::new();

    let gen_upscale_body = || {
        json!({
            "prompt": "neon bridge",
            "size": "256x256",
            "post_processors": [{
                "type": "upscale",
                "model": "real_esrgan_x4_plus",
                "weights": "upscaler-x4",
                "tile_size": 64
            }]
        })
    };

    // 1. Fire 4 concurrent gen -> upscale requests under 24 MiB handoff cap (16 MiB each).
    let mut handles = Vec::new();
    for _ in 0..4 {
        let c = client.clone();
        let url = format!("{base}/v1/images/generations");
        let body = gen_upscale_body();
        handles.push(tokio::spawn(async move {
            c.post(url).json(&body).send().await.unwrap()
        }));
    }
    let results = tokio::time::timeout(Duration::from_secs(10), async {
        let mut out = Vec::new();
        for h in handles {
            out.push(h.await.unwrap());
        }
        out
    })
    .await
    .expect("concurrent gen -> upscale must complete without deadlocking");
    for resp in results {
        assert_eq!(resp.status(), StatusCode::OK);
    }
    assert!(peak_handoff_observed.load(Ordering::Relaxed) <= 24 * MIB);
    assert_eq!(
        state.max_concurrent_models.load(Ordering::Relaxed),
        1,
        "MOSS and Upscaler must never co-reside under 64G budget"
    );
    assert_eq!(app.handoff.lock().unwrap().used_bytes(), 0);

    // 2. Stage 2 failure must return 100% of HandoffPool bytes.
    fail_upscale.store(true, Ordering::Relaxed);
    let fail_resp = client
        .post(format!("{base}/v1/images/generations"))
        .json(&gen_upscale_body())
        .send()
        .await
        .unwrap();
    assert_eq!(fail_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(app.handoff.lock().unwrap().used_bytes(), 0);
    fail_upscale.store(false, Ordering::Relaxed);

    // 3. Cancellation of async /vf/v1/image-jobs mid-flight releases HandoffPool to 0.
    let mut job_ids = Vec::new();
    for _ in 0..3 {
        let created = client
            .post(format!("{base}/vf/v1/image-jobs"))
            .json(&gen_upscale_body())
            .send()
            .await
            .unwrap();
        assert_eq!(created.status(), StatusCode::ACCEPTED);
        let body: Value = created.json().await.unwrap();
        job_ids.push(body["id"].as_str().unwrap().to_owned());
    }
    let cancelled = client
        .delete(format!("{base}/vf/v1/image-jobs/{}", job_ids[1]))
        .send()
        .await
        .unwrap();
    assert_eq!(cancelled.status(), StatusCode::OK);

    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            let mut all_terminal = true;
            for id in &job_ids {
                let row: Value = client
                    .get(format!("{base}/vf/v1/image-jobs/{id}"))
                    .send()
                    .await
                    .unwrap()
                    .json()
                    .await
                    .unwrap();
                if !matches!(
                    row["status"].as_str(),
                    Some("completed" | "cancelled" | "failed")
                ) {
                    all_terminal = false;
                }
            }
            if all_terminal && app.handoff.lock().unwrap().used_bytes() == 0 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("all jobs including cancelled one must drain and return handoff bytes to 0");
    assert_eq!(app.handoff.lock().unwrap().used_bytes(), 0);

    // 4. Verify request_too_large when handoff frame alone exceeds handoff_max_bytes.
    let huge_resp = client
        .post(format!("{base}/v1/images/generations"))
        .json(&json!({
            "prompt": "huge oversized frame",
            "size": "256x256",
            "post_processors": [{
                "type": "upscale",
                "model": "real_esrgan_x4_plus",
                "weights": "upscaler-x4",
                "tile_size": 64
            }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(huge_resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
    let huge_body: Value = huge_resp.json().await.unwrap();
    assert_eq!(huge_body["error"]["code"], "request_too_large");

    app.begin_shutdown();
    server.abort();
    let _ = server.await;
    app.drained().await;
    drop(app);
    assert_eq!(arbiter.active_slot_count(), 0);

    // Test Stage 2 aging inheritance in AdmissionEngine directly.
    let m1 = base_spec("moss-image", ModelKind::Image, 40, 40);
    let m2 = base_spec("upscaler-x4", ModelKind::Upscale, 30, 30);
    let reg_age = ModelRegistry::new(vec![m1, m2]).unwrap();
    let mut eng = AdmissionEngine::new(admission_cfg(budget_64g(4)), reg_age).unwrap();
    let (_t_up, acts) = eng
        .enqueue_with_aging(
            QueueRequest {
                model_id: "upscaler-x4".into(),
                lane_memory: Memory {
                    wired: 2 * GIB,
                    peak: 4 * GIB,
                },
                payload_bytes: 0,
                enqueued_at_ms: 20_000,
            },
            1_000,
            20_000,
            128 * GIB,
        )
        .unwrap();
    assert!(acts.iter().any(|a| matches!(
        a,
        vf_serve::admission::Action::StartLoad { model_id, .. } if model_id == "upscaler-x4"
    )));
    // Wait timeout uses enqueued_at_ms (20_000), not aging_at_ms (1_000), so ticking at 70_000 does not time out.
    let tick_70k = eng.tick(70_000, 128 * GIB, 0);
    assert!(!tick_70k.iter().any(|a| matches!(
        a,
        vf_serve::admission::Action::Reject { code: "queue_timeout", .. }
    )));
}

fn shared_reg_clone(reg: &Arc<ModelRegistry>) -> Arc<ModelRegistry> {
    reg.clone()
}

fn write_min_tokenizer(path: &std::path::Path) {
    fs::write(
        path,
        serde_json::to_vec(&json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": { "hello": 0 },
                "unk_token": "hello"
            }
        }))
        .unwrap(),
    )
    .unwrap();
}

/// StagedStreaming MOSS under an active busy LLM must trigger directed draining
/// after aging, stay latched while awaiting headroom, and preempt bystander LLM waiters.
#[test]
fn scenario_5_staged_moss_anti_starvation_under_busy_64g_llm() {
    let llm = base_spec("llm-48g", ModelKind::Text, 48, 48);
    let mut moss = base_spec("moss-image", ModelKind::Image, 24, 33);
    moss.residency_mode = ResidencyMode::StagedStreaming;
    let reg = ModelRegistry::new(vec![llm, moss]).unwrap();
    let mut eng = AdmissionEngine::new(admission_cfg(budget_64g(4)), reg).unwrap();

    // Load both LLM (48G resident) and StagedStreaming MOSS (0 resident, staged).
    let acts = eng.request_manual_load("llm-48g", 100, 128 * GIB).unwrap();
    let (g_l, op_l) = acts
        .iter()
        .find_map(|a| match a {
            vf_serve::admission::Action::StartLoad {
                generation, op_id, ..
            } => Some((*generation, *op_id)),
            _ => None,
        })
        .unwrap();
    eng.on_load_complete("llm-48g", g_l, op_l, 48 * GIB, 48 * GIB, 200, 200, 128 * GIB);
    let acts_m = eng.request_manual_load("moss-image", 210, 128 * GIB).unwrap();
    let (g_m, op_m) = acts_m
        .iter()
        .find_map(|a| match a {
            vf_serve::admission::Action::StartLoad {
                generation, op_id, ..
            } => Some((*generation, *op_id)),
            _ => None,
        })
        .unwrap();
    eng.on_load_complete("moss-image", g_m, op_m, 24 * GIB, 33 * GIB, 220, 220, 128 * GIB);

    // Put an active lane on llm-48g so it is busy (cannot L2-evict while idle check fails).
    let (_t_l1, acts_l1) = eng
        .enqueue(
            QueueRequest {
                model_id: "llm-48g".into(),
                lane_memory: Memory {
                    wired: 4 * GIB,
                    peak: 4 * GIB,
                },
                payload_bytes: 16,
                enqueued_at_ms: 300,
            },
            300,
            128 * GIB,
        )
        .unwrap();
    let grant_l1 = acts_l1
        .iter()
        .find_map(|a| match a {
            vf_serve::admission::Action::Admit(g) => Some(g.grant_id),
            _ => None,
        })
        .unwrap();
    eng.activate_grant(grant_l1, 310, 310);

    // Enqueue StagedStreaming MOSS request requiring 24G wired / 33G peak in lane_memory.
    let (_t_m, acts_q) = eng
        .enqueue(
            QueueRequest {
                model_id: "moss-image".into(),
                lane_memory: Memory {
                    wired: 24 * GIB,
                    peak: 33 * GIB,
                },
                payload_bytes: 16,
                enqueued_at_ms: 1_000,
            },
            1_000,
            128 * GIB,
        )
        .unwrap();
    assert!(!acts_q
        .iter()
        .any(|a| matches!(a, vf_serve::admission::Action::Admit(_))));

    // Before aging expires, LLM continues accepting fresh lanes without draining.
    let tick_pre = eng.tick(15_999, 128 * GIB, 0);
    assert!(!tick_pre
        .iter()
        .any(|a| matches!(a, vf_serve::admission::Action::TightenStallLimit { .. })));

    // Once aging >= switch_aging_ms (15s), admit_ready_queues enters directed draining on llm-48g.
    let tick_aged = eng.tick(16_000, 128 * GIB, 0);
    assert!(tick_aged.iter().any(|a| matches!(
        a,
        vf_serve::admission::Action::TightenStallLimit { model_id, .. } if model_id == "llm-48g"
    )));

    // Bystander LLM request waits and must not unlatch the drain or hijack headroom.
    let (_t_l2, acts_l2) = eng
        .enqueue(
            QueueRequest {
                model_id: "llm-48g".into(),
                lane_memory: Memory {
                    wired: 4 * GIB,
                    peak: 4 * GIB,
                },
                payload_bytes: 16,
                enqueued_at_ms: 16_500,
            },
            16_500,
            128 * GIB,
        )
        .unwrap();
    assert!(!acts_l2
        .iter()
        .any(|a| matches!(a, vf_serve::admission::Action::Admit(_))));
    let tick_keep = eng.tick(17_000, 128 * GIB, 0);
    assert!(!tick_keep
        .iter()
        .any(|a| matches!(a, vf_serve::admission::Action::RestoreStallLimit { .. })));

    // Releasing active LLM lane triggers L2 eviction targeting MOSS, then admits MOSS first.
    let rel_acts = eng.release_grant(grant_l1, 17_500, 17_500, 128 * GIB);
    let (ev_gen, ev_op) = rel_acts
        .iter()
        .find_map(|a| match a {
            vf_serve::admission::Action::EvictL2 {
                model_id,
                generation,
                op_id,
                target_model,
            } if model_id == "llm-48g" && target_model.as_deref() == Some("moss-image") => {
                Some((*generation, *op_id))
            }
            _ => None,
        })
        .expect("releasing busy LLM must emit EvictL2 targeting starved StagedStreaming MOSS");
    let (ev_ok, post_evict) = eng.on_evict_complete("llm-48g", ev_gen, ev_op, 18_000, 128 * GIB);
    assert!(ev_ok);
    assert!(post_evict.iter().any(|a| matches!(
        a,
        vf_serve::admission::Action::Admit(g) if g.model_id == "moss-image"
    )));
}

/// Verify `ModelKind::Image` reports `l1_reclaimable_bytes == 0`, includes
/// `text_encoder` bytes in peak estimation, never triggers phantom L1 eviction on empty
/// `MossCondCache`, and rejects oversized `StagedStreaming` models on `POST /load`.
#[tokio::test]
async fn scenario_6_image_l1_zero_fallback_and_oversized_staged_load_rejects() {
    let dir = tempfile::tempdir().unwrap();
    let img_dir = dir.path().join("moss");
    fs::create_dir_all(img_dir.join("transformer")).unwrap();
    fs::create_dir_all(img_dir.join("vae")).unwrap();
    fs::create_dir_all(img_dir.join("text_encoder")).unwrap();
    fs::write(img_dir.join("transformer/model.safetensors"), vec![0u8; 64 << 20]).unwrap();
    fs::write(img_dir.join("vae/model.safetensors"), vec![0u8; 32 << 20]).unwrap();
    fs::write(img_dir.join("text_encoder/model.safetensors"), vec![0u8; 16 << 20]).unwrap();
    write_min_tokenizer(&img_dir.join("tokenizer.json"));

    let toml_cfg = format!(
        r#"
        database = "{}"

        [models."moss-local"]
        path = "{}"
        kind = "image"
        "#,
        dir.path().join("l1.sqlite").display(),
        img_dir.display(),
    );
    let cfg = Config::parse_toml(&toml_cfg).unwrap();
    let reg = ModelRegistry::from_config(&cfg).unwrap();
    let spec = reg.get("moss-local").unwrap();
    assert_eq!(spec.l1_reclaimable_bytes, 0);
    assert_eq!(spec.min_wired_bytes, spec.full_wired_bytes);
    assert_eq!(spec.min_peak_bytes, spec.full_peak_bytes);
    assert!(
        spec.full_peak_bytes >= spec.full_wired_bytes + (16 << 20) + (64 << 20),
        "MOSS full_peak_bytes must account for text_encoder and headroom"
    );
    let staged_lane = spec.image_lane_memory(ResidencyMode::StagedStreaming);
    assert!(staged_lane.peak >= spec.full_wired_bytes.max(16 << 20));

    // Empty MossCondCache (live_l1_bytes == 0) must not emit phantom EvictL1, goes straight to EvictL2.
    let mut mock_moss = base_spec("moss-empty", ModelKind::Image, 24, 33);
    mock_moss.residency_mode = ResidencyMode::ResidentDit;
    mock_moss.l1_reclaimable_bytes = 0;
    let mock_llm = base_spec("llm-48g", ModelKind::Text, 48, 48);
    let reg2 = ModelRegistry::new(vec![mock_moss, mock_llm]).unwrap();
    let mut eng = AdmissionEngine::new(admission_cfg(budget_64g(4)), reg2).unwrap();
    let acts = eng.request_manual_load("moss-empty", 100, 128 * GIB).unwrap();
    let (g, op) = acts
        .iter()
        .find_map(|a| match a {
            vf_serve::admission::Action::StartLoad {
                generation, op_id, ..
            } => Some((*generation, *op_id)),
            _ => None,
        })
        .unwrap();
    eng.on_load_complete("moss-empty", g, op, 24 * GIB, 33 * GIB, 200, 200, 128 * GIB);
    let (_t, req_acts) = eng
        .enqueue(
            QueueRequest {
                model_id: "llm-48g".into(),
                lane_memory: Memory::default(),
                payload_bytes: 0,
                enqueued_at_ms: 300,
            },
            300,
            128 * GIB,
        )
        .unwrap();
    assert!(!req_acts
        .iter()
        .any(|a| matches!(a, vf_serve::admission::Action::EvictL1 { .. })));
    assert!(req_acts.iter().any(|a| matches!(
        a,
        vf_serve::admission::Action::EvictL2 { model_id, .. } if model_id == "moss-empty"
    )));

    // Oversized StagedStreaming MOSS must fail POST /vf/v1/models/{id}/load instead of reporting loaded.
    let mut big_staged = base_spec("moss-too-big", ModelKind::Image, 70, 80);
    big_staged.residency_mode = ResidencyMode::StagedStreaming;
    let mut pin_llm = base_spec("llm-pin", ModelKind::Text, 40, 40);
    pin_llm.pinned = true;
    let mut fit_staged = base_spec("moss-pinned-conflict", ModelKind::Image, 28, 30);
    fit_staged.residency_mode = ResidencyMode::StagedStreaming;

    let reg_big = ModelRegistry::new(vec![big_staged, pin_llm, fit_staged]).unwrap();
    let shared_reg = Arc::new(reg_big.clone());
    let arbiter = Arc::new(WiredLimitArbiter::with_backend(
        RecordingLimitBackend::new(8 * GIB, 8 * GIB),
        Some(budget_64g(4).metal_cap_bytes),
        None,
    ));
    let state = Arc::new(MockCrossModalDeviceState::new(arbiter.clone()));
    let enc = dir.path().join("enc.safetensors");
    let tok = dir.path().join("tok.json");
    fs::write(&enc, b"e").unwrap();
    write_min_tokenizer(&tok);
    let loader = Arc::new(CrossModalLoader {
        budget: budget_64g(4),
        state,
        cond_file: enc,
        tok_file: tok,
        cond_entry_bytes: 1024,
        moss_encode_calls: Arc::new(AtomicUsize::new(0)),
        moss_load_count: Arc::new(AtomicUsize::new(0)),
    });
    let device = Coordinator::with_multi_model(
        admission_cfg(budget_64g(4)),
        Duration::from_millis(25),
        || 128 * GIB,
        TextOptions {
            stall_limit: Duration::from_secs(5),
        },
        reg_big,
        loader,
    )
    .unwrap()
    .with_memory_pressure_sampler(|| 0);
    let app = App::with_context_and_registry(
        Config {
            database: dir.path().join("big.sqlite"),
            ..Config::default()
        },
        None,
        Arc::new(MockTextBackend { models: vec![] }),
        Arc::new(vf_serve::native::NoImages),
        device,
        Arc::new(vf_serve::backend::NoContextStore),
        Some(shared_reg),
    )
    .await
    .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let router = app.router();
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    let client = Client::new();

    for bad_id in ["moss-too-big", "moss-pinned-conflict"] {
        let resp = client
            .post(format!("{base}/vf/v1/models/{bad_id}/load"))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let body: Value = resp.json().await.unwrap();
        assert_eq!(body["error"]["code"], "model_too_large");
    }
    let models_json: Value = client
        .get(format!("{base}/v1/models"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    for bad_id in ["moss-too-big", "moss-pinned-conflict"] {
        let entry = models_json["data"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["id"] == bad_id)
            .unwrap();
    assert_eq!(entry["state"], "failed_permanent");
    }

    // Verify `available_l1_headroom` and `MossCondCache::set_max_bytes_and_trim` enforce budget caps.
    let mut cache: MossCondCache<u32> = MossCondCache::new(4, 1024);
    let k1 = MossCondKey::from_paths(
        &img_dir.join("text_encoder/model.safetensors"),
        &img_dir.join("tokenizer.json"),
        vec![1],
        vec![0],
        3.0,
        1,
    )
    .unwrap();
    let k2 = MossCondKey::from_paths(
        &img_dir.join("text_encoder/model.safetensors"),
        &img_dir.join("tokenizer.json"),
        vec![2],
        vec![0],
        3.0,
        1,
    )
    .unwrap();
    assert!(cache.insert(k1, 1, 256));
    assert!(cache.insert(k2, 2, 256));
    assert_eq!(cache.bytes_resident(), 512);
    let trimmed = cache.set_max_bytes_and_trim(300);
    assert_eq!(trimmed, 256);
    assert_eq!(cache.bytes_resident(), 256);

    app.begin_shutdown();
    server.abort();
    let _ = server.await;
    app.drained().await;
    drop(app);
}

/// Verify `/vf/v1/image-jobs` synchronously rejects `queue_full`,
/// `model_too_large`, `request_too_large_for_model`, and `pinned_budget_exceeded` before DB
/// persistence or returning 202, and verify conservative static & runtime `HandoffPool` bounds.
#[tokio::test]
async fn scenario_7_async_image_jobs_sync_rejection_and_handoff_bounds() {
    let dir = tempfile::tempdir().unwrap();
    let enc = dir.path().join("enc.safetensors");
    let tok = dir.path().join("tok.json");
    fs::write(&enc, b"e").unwrap();
    write_min_tokenizer(&tok);

    // Build real NativeImages catalog to test conservative multi-stage handoff sizing.
    let tfm = dir.path().join("tfm.safetensors");
    let vae = dir.path().join("vae.safetensors");
    fs::write(&tfm, b"t").unwrap();
    fs::write(&vae, b"v").unwrap();
    let up2_path = dir.path().join("up2x.safetensors");
    let up4_path = dir.path().join("up4x.safetensors");
    fs::write(&up2_path, b"2x").unwrap();
    fs::write(&up4_path, b"4x").unwrap();
    let mut img_map = BTreeMap::new();
    img_map.insert(
        "moss-native".to_owned(),
        CatalogImageEntry {
            config: ImageModelConfig {
                id: "moss-native".into(),
                transformer: tfm,
                text_encoder: enc.clone(),
                vae,
                tokenizer: tok.clone(),
                lora_dir: None,
                lane_wired_bytes: 24 * GIB,
                lane_peak_bytes: 33 * GIB,
            },
            precision: PrecisionMode::Auto,
            residency: ResidencyMode::ResidentDit,
            lane_memory: Memory {
                wired: 2 * GIB,
                peak: 4 * GIB,
            },
        },
    );
    let mut up_map = BTreeMap::new();
    up_map.insert(
        "up-2x".into(),
        (
            up2_path,
            Memory {
                wired: GIB,
                peak: 2 * GIB,
            },
        ),
    );
    up_map.insert(
        "up-4x".into(),
        (
            up4_path,
            Memory {
                wired: GIB,
                peak: 2 * GIB,
            },
        ),
    );
    let native_images = NativeImages::from_catalog(img_map, up_map, None, None).unwrap();
    let PreparedImage::GenThenUpscale(multi_pipe) = native_images
        .prepare_on_device(ImageJob::Generate {
            model: "moss-native".into(),
            prompt: "mountain sunrise".into(),
            negative_prompt: None,
            size: ImageSizeSpec::Exact {
                width: 256,
                height: 256,
            },
            base: None,
            mask: None,
            controls: Vec::new(),
            references: Vec::new(),
            strength: None,
            loras: Vec::new(),
            post_processors: vec![
                ProcessorSpec::ResizeFit(ResizeFit {
                    max_width: 512,
                    max_height: 512,
                    upscale: true,
                }),
                ProcessorSpec::Upscale(UpscaleSpec {
                    model: Some(UpscaleModelKind::RealCugan2x),
                    weights: PathBuf::from("up-2x"),
                    tile_size: 64,
                    halo: None,
                    whole: false,
                    fp32: false,
                }),
                ProcessorSpec::PadMultiple(PadMultiple { multiple: 64 }),
                ProcessorSpec::Upscale(UpscaleSpec {
                    model: Some(UpscaleModelKind::RealEsrganX4Plus),
                    weights: PathBuf::from("up-4x"),
                    tile_size: 64,
                    halo: None,
                    whole: false,
                    fp32: false,
                }),
            ],
            seed: None,
            options: Default::default(),
        })
        .unwrap()
    else {
        panic!("expected multi-stage GenThenUpscale pipeline");
    };
    // 256 -> ResizeFit(512x512) -> up-2x(1024x1024) * 4ch RGBA * 4B f32 = 16 MiB > stage-1 256*256*3*4 = 768 KiB!
    assert_eq!(multi_pipe.handoff_bytes, 1024 * 1024 * 4 * 4);
    assert_eq!(
        multi_pipe.upscale_stages[0].max_following_handoff_bytes,
        1024 * 1024 * 4 * 4
    );
    assert_eq!(multi_pipe.upscale_stages[1].max_following_handoff_bytes, 0);

    // Sync rejection on POST /vf/v1/image-jobs (max_queued = 1, 64G budget).
    let mut llm_pin = base_spec("llm-pin", ModelKind::Text, 24, 24);
    llm_pin.pinned = true;
    let mut moss_ok = base_spec("moss-ok", ModelKind::Image, 20, 20);
    moss_ok.residency_mode = ResidencyMode::ResidentDit;
    moss_ok.default_for = vec!["image".into()];
    let mut moss_huge = base_spec("moss-huge", ModelKind::Image, 70, 70);
    moss_huge.residency_mode = ResidencyMode::ResidentDit;
    let mut moss_tight = base_spec("moss-tight-lane", ModelKind::Image, 62, 62);
    moss_tight.residency_mode = ResidencyMode::ResidentDit;
    let mut up_fit = base_spec("upscaler-x4", ModelKind::Upscale, 4, 4);
    up_fit.default_for = vec!["upscale".into()];
    let mut moss_pin_block = base_spec("moss-pin-block", ModelKind::Image, 42, 42);
    moss_pin_block.residency_mode = ResidencyMode::ResidentDit;

    let registry = ModelRegistry::new(vec![
        llm_pin,
        moss_ok,
        moss_huge,
        moss_tight,
        up_fit,
        moss_pin_block,
    ])
    .unwrap();
    let shared_registry = Arc::new(registry.clone());
    let budget = budget_64g(1);
    let arbiter = Arc::new(WiredLimitArbiter::with_backend(
        RecordingLimitBackend::new(8 * GIB, 8 * GIB),
        Some(budget.metal_cap_bytes),
        None,
    ));
    let state = Arc::new(MockCrossModalDeviceState::new(arbiter));
    let loader = Arc::new(CrossModalLoader {
        budget,
        state,
        cond_file: enc,
        tok_file: tok,
        cond_entry_bytes: 1024,
        moss_encode_calls: Arc::new(AtomicUsize::new(0)),
        moss_load_count: Arc::new(AtomicUsize::new(0)),
    });
    let first_step = Arc::new(tokio::sync::Notify::new());
    let (release, released) = std::sync::mpsc::channel::<()>();
    let released = Mutex::new(released);
    let image_backend = Arc::new(MockImageBackend {
        moss_id: "moss-ok".into(),
        moss_lane_memory: Memory {
            wired: 4 * GIB,
            peak: 4 * GIB,
        },
        upscale_id: "upscaler-x4".into(),
        upscale_lane_memory: Memory {
            wired: 2 * GIB,
            peak: 2 * GIB,
        },
        handoff_frame_bytes: 8 * MIB,
        fail_upscale: Arc::new(AtomicBool::new(false)),
        gen_steps_before_done: 1,
        can_advance_gen: Some(Arc::new({
            let first_step = first_step.clone();
            move || match released.lock().unwrap().try_recv() {
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    first_step.notify_one();
                    false
                }
                _ => true,
            }
        })),
        peak_handoff_observed: Arc::new(AtomicUsize::new(0)),
        handoff_pool_ref: Arc::new(Mutex::new(None)),
    });
    let cfg_adm = AdmissionConfig {
        budget,
        max_queued: 1,
        max_queue_bytes: 64 * MIB,
        max_stall_ms: 60_000,
        native_working_set_bytes: None,
    };
    let device = Coordinator::with_multi_model(
        cfg_adm,
        Duration::from_millis(25),
        || 128 * GIB,
        TextOptions {
            stall_limit: Duration::from_secs(5),
        },
        registry,
        loader,
    )
    .unwrap()
    .with_memory_pressure_sampler(|| 0);
    let app = App::with_context_and_registry(
        Config {
            database: dir.path().join("sync_reject.sqlite"),
            handoff_max_bytes: 8 * MIB,
            ..Config::default()
        },
        None,
        Arc::new(MockTextBackend { models: vec![] }),
        image_backend,
        device,
        Arc::new(vf_serve::backend::NoContextStore),
        Some(shared_registry),
    )
    .await
    .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let router = app.router();
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    let client = Client::new();

    // 1. Pinned conflict on Device (`moss-pin-block`: 24G pin + 42G + 4G = 70G > 64G -> 503).
    let r_pin = client
        .post(format!("{base}/vf/v1/image-jobs"))
        .json(&json!({"model": "moss-pin-block", "prompt": "p", "size": "256x256"}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_pin.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        r_pin.json::<Value>().await.unwrap()["error"]["code"],
        "pinned_budget_exceeded"
    );

    // 2. Oversized model on Device (`moss-huge`: 70G > 64G -> 422 model_too_large).
    let r_big = client
        .post(format!("{base}/vf/v1/image-jobs"))
        .json(&json!({"model": "moss-huge", "prompt": "p", "size": "256x256"}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_big.status(), StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(
        r_big.json::<Value>().await.unwrap()["error"]["code"],
        "model_too_large"
    );

    // 2b. Request lane exceeding remaining budget above model minimum (`moss-tight-lane`: 62G + 4G > 64G -> 422).
    let r_lane = client
        .post(format!("{base}/vf/v1/image-jobs"))
        .json(&json!({"model": "moss-tight-lane", "prompt": "p", "size": "256x256"}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_lane.status(), StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(
        r_lane.json::<Value>().await.unwrap()["error"]["code"],
        "request_too_large_for_model"
    );

    // 3. Submit job 1 (fills Cold load slot + 1 running), job 2 (fills max_queued=1), then job 3 hits 429 queue_full synchronously!
    let j1 = client
        .post(format!("{base}/vf/v1/image-jobs"))
        .json(&json!({"model": "moss-ok", "prompt": "first", "size": "256x256"}))
        .send()
        .await
        .unwrap();
    assert_eq!(j1.status(), StatusCode::ACCEPTED);
    tokio::time::timeout(Duration::from_secs(5), first_step.notified())
        .await
        .expect("the first image must hold the active lane");
    let j2 = client
        .post(format!("{base}/vf/v1/image-jobs"))
        .json(&json!({"model": "moss-ok", "prompt": "second", "size": "256x256"}))
        .send()
        .await
        .unwrap();
    assert_eq!(j2.status(), StatusCode::ACCEPTED);
    let j3 = client
        .post(format!("{base}/vf/v1/image-jobs"))
        .json(&json!({"model": "moss-ok", "prompt": "third", "size": "256x256"}))
        .send()
        .await
        .unwrap();
    assert_eq!(j3.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        j3.json::<Value>().await.unwrap()["error"]["code"],
        "queue_full"
    );

    drop(release);

    // Wait for j1/j2 to drain before checking runtime handoff overflow.
    for row_id in [
        j1.json::<Value>().await.unwrap()["id"].as_str().unwrap(),
        j2.json::<Value>().await.unwrap()["id"].as_str().unwrap(),
    ] {
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let row: Value = client
                    .get(format!("{base}/vf/v1/image-jobs/{row_id}"))
                    .send()
                    .await
                    .unwrap()
                    .json()
                    .await
                    .unwrap();
                if row["status"] == "completed" {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
    }

    // 4. Runtime handoff frame larger than reserved fails cleanly with 413 without blocking grow.
    let overflow_resp = client
        .post(format!("{base}/v1/images/generations"))
        .json(&json!({
            "model": "moss-ok",
            "prompt": "runtime_overflow check",
            "size": "256x256",
            "post_processors": [{
                "type": "upscale",
                "model": "real_esrgan_x4_plus",
                "weights": "upscaler-x4",
                "tile_size": 64
            }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(overflow_resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(
        overflow_resp.json::<Value>().await.unwrap()["error"]["code"],
        "request_too_large"
    );
    assert_eq!(app.handoff.lock().unwrap().used_bytes(), 0);

    app.begin_shutdown();
    server.abort();
    let _ = server.await;
    app.drained().await;
    drop(app);
}

/// Single-model (`!is_multi_model`) image residency charges `Shared.reserved.resident`
/// without double-charging subsequent requests, and `NativeImages::sync_spec` propagates updates.
#[tokio::test]
async fn scenario_8_single_model_resident_accounting_and_spec_sync() {
    let _mlx_guard = GLOBAL_MLX_TEST_LOCK.lock().await;
    let dir = tempfile::tempdir().unwrap();
    let weights_path = dir.path().join("realesr-general-x4v3.safetensors");
    let ckpt =
        synthetic_checkpoint(arch_of(UpscaleModelKind::RealEsrganGeneralX4V3), 19, DType::F16);
    fs::write(
        &weights_path,
        pth::write_safetensors(&ckpt, &Default::default()),
    )
    .unwrap();

    // Test live_specs updates via `NativeImages::sync_spec`.
    let tfm = dir.path().join("tfm.safetensors");
    let enc = dir.path().join("enc.safetensors");
    let vae = dir.path().join("vae.safetensors");
    let tok = dir.path().join("tokenizer.json");
    fs::write(&tfm, b"t").unwrap();
    fs::write(&enc, b"e").unwrap();
    fs::write(&vae, b"v").unwrap();
    write_min_tokenizer(&tok);

    let mut img_map = BTreeMap::new();
    img_map.insert(
        "moss-dyn".into(),
        CatalogImageEntry {
            config: ImageModelConfig {
                id: "moss-dyn".into(),
                transformer: tfm.clone(),
                text_encoder: enc,
                vae,
                tokenizer: tok,
                lora_dir: None,
                lane_wired_bytes: 24 * GIB,
                lane_peak_bytes: 33 * GIB,
            },
            precision: PrecisionMode::Auto,
            residency: ResidencyMode::ResidentDit,
            lane_memory: Memory {
                wired: 2 * GIB,
                peak: 4 * GIB,
            },
        },
    );
    let dyn_images = NativeImages::from_catalog(img_map, BTreeMap::new(), None, None).unwrap();
    dyn_images.configure_budget(budget_64g(4), std::iter::empty());
    let mut updated_spec = base_spec("moss-dyn", ModelKind::Image, 24, 33);
    updated_spec.residency_mode = ResidencyMode::Auto;
    updated_spec.lane_base_bytes = 2 * GIB;
    // Under 64G budget, ResidencyMode::Auto picks StagedStreaming whose lane_memory == full_wired/peak.
    dyn_images.sync_spec(&updated_spec);
    let PreparedImage::Device(dyn_stage) = dyn_images
        .prepare_on_device(ImageJob::Generate {
            model: "moss-dyn".into(),
            prompt: "hello".into(),
            negative_prompt: None,
            size: ImageSizeSpec::Exact {
                width: 256,
                height: 256,
            },
            base: None,
            mask: None,
            controls: Vec::new(),
            references: Vec::new(),
            strength: None,
            loras: Vec::new(),
            post_processors: Vec::new(),
            seed: None,
            options: Default::default(),
        })
        .unwrap()
    else {
        panic!("expected Device stage");
    };
    assert_eq!(dyn_stage.memory.wired, 24 * GIB);
    assert_eq!(dyn_stage.memory.peak, 33 * GIB);

    // Test single-model resident accounting with real Upscaler + Text baseline.
    let mut upscale_models = BTreeMap::new();
    upscale_models.insert("upscaler".into(), weights_path);
    let single_images = Arc::new(NativeImages::load(None, upscale_models).unwrap());
    let text_res = Memory {
        wired: GIB,
        peak: GIB,
    };
    let device = Coordinator::with_text(
        DualGateBudget {
            metal_cap_bytes: 4 * GIB,
            policy_cap_bytes: 4 * GIB,
            os_reserve_bytes: 0,
            max_active_lanes: 4,
        },
        Duration::from_millis(50),
        || 8 * GIB,
        text_res,
        text_res,
        TextOptions {
            stall_limit: Duration::from_secs(5),
        },
        || Ok(Box::new(Mock::new().0)),
    )
    .unwrap()
    .with_memory_pressure_sampler(|| 0);
    assert_eq!(device.resident_memory().wired, GIB);

    let app = App::with_context(
        Config {
            database: dir.path().join("single.sqlite"),
            ..Config::default()
        },
        None,
        Arc::new(vf_serve::native::NoText),
        single_images,
        device,
        Arc::new(vf_serve::backend::NoContextStore),
    )
    .await
    .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let router = app.router();
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    let client = Client::new();

    let mut px = Vec::with_capacity(16 * 16 * 3);
    for y in 0..16u8 {
        for x in 0..16u8 {
            px.extend_from_slice(&[x * 16, y * 16, x ^ y]);
        }
    }
    let png = ImageFrame::from_rgb8(16, 16, px)
        .unwrap()
        .encode(EncodeFormat::Png, 1.0)
        .unwrap();
    let up_body = json!({
        "model": "upscaler",
        "input": format!("data:image/png;base64,{}", STANDARD.encode(&png)),
        "scale": 4,
        "tile_size": 16,
    });
    for _ in 0..2 {
        let resp: Value = client
            .post(format!("{base}/vf/v1/images/upscale"))
            .json(&up_body)
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(resp["data"][0]["b64_json"].is_string());
    }
    let after_res = app.device.resident_memory();
    assert_eq!(after_res.wired, GIB + (64 << 20));
    assert_eq!(after_res.peak, GIB + (64 << 20));

    let arbiter = WiredLimitArbiter::global();
    assert_eq!(arbiter.active_slot_count(), 1);

    app.begin_shutdown();
    server.abort();
    let _ = server.await;
    app.drained().await;
    drop(app);
    assert_eq!(arbiter.active_slot_count(), 0);
}

/// 9. Same-round `admit_ready_queues` eviction or draining of a downstream model must
/// never also emit `Action::Admit` for that evicted or draining model in the same batch.
#[test]
fn scenario_9_admit_ready_queues_no_same_batch_evict_or_drain_admit() {
    let mut llm = base_spec("b-llm", ModelKind::Text, 48, 48);
    llm.min_residency_override_ms = Some(0);
    let mut moss = base_spec("a-moss", ModelKind::Image, 24, 33);
    moss.residency_mode = ResidencyMode::StagedStreaming;
    moss.switch_aging_ms = 100;

    // Case A: `"a-moss"` triggers `EvictL2("b-llm")` in `admit_ready_queues`, while `"b-llm"`
    // has a queued waiter that fits the unfreed margin, yet must NOT be admitted.
    {
        let reg = ModelRegistry::new(vec![moss.clone(), llm.clone()]).unwrap();
        let mut eng = AdmissionEngine::new(admission_cfg(budget_64g(4)), reg).unwrap();
        let acts_l = eng.request_manual_load("b-llm", 10, 128 * GIB).unwrap();
        let (gl, opl) = acts_l
            .iter()
            .find_map(|a| match a {
                vf_serve::admission::Action::StartLoad {
                    generation, op_id, ..
                } => Some((*generation, *op_id)),
                _ => None,
            })
            .unwrap();
        eng.on_load_complete("b-llm", gl, opl, 48 * GIB, 48 * GIB, 20, 20, 128 * GIB);
        let acts_m = eng.request_manual_load("a-moss", 30, 128 * GIB).unwrap();
        let (gm, opm) = acts_m
            .iter()
            .find_map(|a| match a {
                vf_serve::admission::Action::StartLoad {
                    generation, op_id, ..
                } => Some((*generation, *op_id)),
                _ => None,
            })
            .unwrap();
        eng.on_load_complete("a-moss", gm, opm, 24 * GIB, 33 * GIB, 40, 40, 128 * GIB);

        // Hold `"b-llm"` at 64 GiB capacity while queuing both `"a-moss"` (32G) and `"b-llm"` (4G).
        let (_t1, a1) = eng
            .enqueue(
                QueueRequest {
                    model_id: "b-llm".into(),
                    lane_memory: Memory {
                        wired: 16 * GIB,
                        peak: 16 * GIB,
                    },
                    payload_bytes: 0,
                    enqueued_at_ms: 50,
                },
                50,
                128 * GIB,
            )
            .unwrap();
        let g1 = a1
            .iter()
            .find_map(|a| match a {
                vf_serve::admission::Action::Admit(g) => Some(g.grant_id),
                _ => None,
            })
            .unwrap();
        let _ = eng
            .enqueue(
                QueueRequest {
                    model_id: "a-moss".into(),
                    lane_memory: Memory {
                        wired: 32 * GIB,
                        peak: 32 * GIB,
                    },
                    payload_bytes: 0,
                    enqueued_at_ms: 60,
                },
                60,
                128 * GIB,
            )
            .unwrap();
        let _ = eng
            .enqueue(
                QueueRequest {
                    model_id: "b-llm".into(),
                    lane_memory: Memory {
                        wired: 4 * GIB,
                        peak: 4 * GIB,
                    },
                    payload_bytes: 0,
                    enqueued_at_ms: 70,
                },
                70,
                128 * GIB,
            )
            .unwrap();

        let rel = eng.release_grant(g1, 80, 80, 128 * GIB);
        assert!(
            rel.iter().any(|a| matches!(
                a,
                vf_serve::admission::Action::EvictL2 { model_id, .. } if model_id == "b-llm"
            )),
            "expected EvictL2 on b-llm, got {rel:?}"
        );
        assert!(
            !rel.iter().any(|a| matches!(
                a,
                vf_serve::admission::Action::Admit(g) if g.model_id == "b-llm"
            )),
            "must not emit Admit for b-llm in same batch as EvictL2: {rel:?}"
        );
    }

    // Case B: `"a-moss"` ages and triggers `TightenStallLimit("b-llm")` while `"b-llm"`
    // still has one active grant, so `"b-llm"`'s queued 4G waiter must NOT be admitted.
    {
        let reg = ModelRegistry::new(vec![moss, llm]).unwrap();
        let mut eng = AdmissionEngine::new(admission_cfg(budget_64g(4)), reg).unwrap();
        let acts_l = eng.request_manual_load("b-llm", 10, 128 * GIB).unwrap();
        let (gl, opl) = acts_l
            .iter()
            .find_map(|a| match a {
                vf_serve::admission::Action::StartLoad {
                    generation, op_id, ..
                } => Some((*generation, *op_id)),
                _ => None,
            })
            .unwrap();
        eng.on_load_complete("b-llm", gl, opl, 48 * GIB, 48 * GIB, 20, 20, 128 * GIB);
        let acts_m = eng.request_manual_load("a-moss", 30, 128 * GIB).unwrap();
        let (gm, opm) = acts_m
            .iter()
            .find_map(|a| match a {
                vf_serve::admission::Action::StartLoad {
                    generation, op_id, ..
                } => Some((*generation, *op_id)),
                _ => None,
            })
            .unwrap();
        eng.on_load_complete("a-moss", gm, opm, 24 * GIB, 33 * GIB, 40, 40, 128 * GIB);

        let mut active_grants = Vec::new();
        for ts in [50u64, 55] {
            let (_t, a) = eng
                .enqueue(
                    QueueRequest {
                        model_id: "b-llm".into(),
                        lane_memory: Memory {
                            wired: 8 * GIB,
                            peak: 8 * GIB,
                        },
                        payload_bytes: 0,
                        enqueued_at_ms: ts,
                    },
                    ts,
                    128 * GIB,
                )
                .unwrap();
            active_grants.push(
                a.iter()
                    .find_map(|act| match act {
                        vf_serve::admission::Action::Admit(g) => Some(g.grant_id),
                        _ => None,
                    })
                    .unwrap(),
            );
        }
        let _ = eng
            .enqueue(
                QueueRequest {
                    model_id: "a-moss".into(),
                    lane_memory: Memory {
                        wired: 32 * GIB,
                        peak: 32 * GIB,
                    },
                    payload_bytes: 0,
                    enqueued_at_ms: 100,
                },
                100,
                128 * GIB,
            )
            .unwrap();
        let _ = eng
            .enqueue(
                QueueRequest {
                    model_id: "b-llm".into(),
                    lane_memory: Memory {
                        wired: 4 * GIB,
                        peak: 4 * GIB,
                    },
                    payload_bytes: 0,
                    enqueued_at_ms: 110,
                },
                110,
                128 * GIB,
            )
            .unwrap();

        let rel = eng.release_grant(active_grants[0], 500, 500, 128 * GIB);
        assert!(
            rel.iter().any(|a| matches!(
                a,
                vf_serve::admission::Action::TightenStallLimit { model_id, .. } if model_id == "b-llm"
            )),
            "expected TightenStallLimit on b-llm, got {rel:?}"
        );
        assert!(
            !rel.iter().any(|a| matches!(
                a,
                vf_serve::admission::Action::Admit(g) if g.model_id == "b-llm"
            )),
            "must not emit Admit for b-llm in same batch as TightenStallLimit: {rel:?}"
        );
    }
}

#[tokio::test]
async fn image_phase_a_rejects_unsupported_requests_without_loading_models() {
    let temporary = tempfile::tempdir().unwrap();
    let root = temporary.path();
    for dir in ["text_encoder", "transformer_diffusers", "vae_diffusers", "tokenizer"] {
        fs::create_dir(root.join(dir)).unwrap();
    }
    fs::write(root.join("tokenizer/tokenizer.json"), r#"{
        "version":"1.0","model":{"type":"WordLevel","vocab":{"[UNK]":0,"test":1},"unk_token":"[UNK]"}
    }"#).unwrap();
    let moss = root.join("moss");
    fs::create_dir_all(&moss).unwrap();
    let weights = moss.join("fixture.safetensors");
    fs::write(&weights, "weights").unwrap();
    let tokenizer = root.join("tokenizer/tokenizer.json");
    let config = Config::parse_toml(&format!(
        "database = {:?}\n[models.h3]\nkind = \"h3-image\"\npath = {root:?}\n\
        [models.moss]\nkind = \"moss-image\"\npath = {moss:?}\ntransformer = {weights:?}\n\
        text_encoder = {weights:?}\nvae = {weights:?}\ntokenizer = {tokenizer:?}",
        root.join("jobs.sqlite"),
    )).unwrap();
    let registry = ModelRegistry::from_config(&config).unwrap();
    let budget = budget_64g(2);
    let mut images = NativeImages::load(None, BTreeMap::new()).unwrap();
    images.add_staged_model(&registry.get("h3").unwrap(), &config.models["h3"], &budget).unwrap();
    images.add_moss_model(&registry.get("moss").unwrap(), &config.models["moss"], &budget).unwrap();
    images.configure_budget(budget, registry.specs().map(Arc::as_ref));
    let images = Arc::new(images);
    let device = Coordinator::with_multi_model(
        admission_cfg(budget),
        Duration::from_millis(25),
        || 128 * GIB,
        TextOptions { stall_limit: Duration::from_secs(5) },
        registry.clone(),
        images.clone(),
    ).unwrap().with_memory_pressure_sampler(|| 0);
    let app = App::with_context_and_registry(
        config, None, Arc::new(vf_serve::native::NoText), images, device,
        Arc::new(vf_serve::backend::NoContextStore), Some(Arc::new(registry)),
    ).await.unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let router = app.router();
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    let client = Client::new();
    for (model, route, options, message) in [
        ("h3", "/v1/images/generations", json!({"size":"48x32"}), "multiple of 32"),
        ("h3", "/vf/v1/image-jobs", json!({"steps":7}), "exactly 6 steps"),
        ("h3", "/v1/images/generations", json!({"steps":0}), "exactly 6 steps"),
        ("h3", "/v1/images/generations", json!({"loras":[{"path":"adapter.safetensors","scale":1}]}), "LoRA"),
        ("h3", "/v1/images/edits", json!({"image":"asset_test"}), "editing"),
        ("h3", "/v1/images/generations", json!({"sampler":"euler"}), "fixed PDD"),
        ("h3", "/v1/images/generations", json!({"output":"/output.png"}), "file output"),
        ("h3", "/v1/images/generations", json!({"noise":"fixture.npy"}), "noise files"),
        ("h3", "/vf/v1/image-jobs", json!({"noise_path":"fixture.npy"}), "noise files"),
        ("moss", "/v1/images/generations", json!({"steps":0}), "exactly 50 steps"),
        ("moss", "/v1/images/generations", json!({"cfg":-10}), "CFG 3.0"),
        ("moss", "/v1/images/generations", json!({"sampler":"bogus"}), "flow_euler sampler"),
        ("moss", "/v1/images/generations", json!({"precision":"fast","steps":50}), "fast requires exactly 30 steps"),
        ("moss", "/vf/v1/image-jobs", json!({"precision":"veryfast","steps":30}), "veryfast requires exactly 15 steps"),
        ("moss", "/v1/images/generations", json!({"precision":"veryfast","sampler":"flow_euler"}), "unipc sampler"),
        ("moss", "/v1/images/generations", json!({"precision":"exact","steps":15}), "exact requires exactly 50 steps"),
        ("moss", "/v1/images/generations", json!({"precision":"lossy"}), "exact, auto, fast or veryfast"),
        ("h3", "/v1/images/generations", json!({"precision":"veryfast"}), "does not support precision veryfast"),
        ("h3", "/vf/v1/image-jobs", json!({"precision":"fast"}), "does not support precision fast"),
    ] {
        let size = if model == "moss" { "256x256" } else { "32x32" };
        let mut body = json!({"model":model,"size":size,"prompt":"test"});
        body.as_object_mut().unwrap().extend(options.as_object().unwrap().clone());
        let response = client.post(format!("{base}{route}")).json(&body).send().await.unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{body}");
        let error: Value = response.json().await.unwrap();
        assert_eq!(error["error"]["code"], "invalid_request", "{error}");
        assert!(error["error"]["message"].as_str().unwrap().contains(message), "{error}");
    }
    assert!(app.device.model_snapshots().iter().all(|model| model.load_count == 0));
    assert_eq!(app.device.active_lanes(), 0);
    app.begin_shutdown();
    server.abort();
    let _ = server.await;
    app.drained().await;
}
