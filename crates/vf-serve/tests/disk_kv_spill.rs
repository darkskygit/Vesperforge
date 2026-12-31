//! Deterministic offline integration tests for disk KV spill and resume of paused
//! long prefill sessions under memory pressure.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
};
use std::time::Duration;

use reqwest::{Client, StatusCode};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::Notify;
use vesperforge::{
    context_store::{ContextStore, MemoryStore},
    governor::DualGateBudget,
    precision::{Plan, PrecisionMode},
    protocol::{SemanticEvent as E, StopReason},
    session_cache::{BlockChain, CacheScope, Domain, SessionCache},
    text::{CohortPrefill, CopyStep, DFlash2Step, MtpStep, SNAPSHOT_BLOCK, SnapshotRecord, TextError},
    text_engine::{
        Device, Facts, LaneSpec, Opened, Readout, SessionOpen, SuspendedDeviceState,
    },
};
use vf_serve::{
    App,
    admission::AdmissionConfig,
    backend::{
        Fault, LaneBudget, Model, PreparedText, Result, TextEngineBackend, TextRequest,
        TextRun, TextStep,
    },
    config::Config,
    coordinator::{Coordinator, LoadStep, ModelLoader, ShardLoader, TextOptions},
    native::NoImages,
    registry::{ModelKind, ModelRegistry, ModelSpec, ResidencyMode},
};

const GIB: u64 = 1_u64 << 30;
const MIB: usize = 1 << 20;

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "vf-disk-kv-spill-{label}-{}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[derive(Default)]
struct Signal {
    reached: AtomicBool,
    notify: Notify,
}

impl Signal {
    fn notify(&self) {
        self.reached.store(true, Ordering::Release);
        self.notify.notify_waiters();
    }

    async fn wait_timeout(&self, timeout: Duration) -> bool {
        if self.reached.load(Ordering::Acquire) {
            return true;
        }
        let notified = self.notify.notified();
        if self.reached.load(Ordering::Acquire) {
            return true;
        }
        tokio::time::timeout(timeout, notified).await.is_ok()
            || self.reached.load(Ordering::Acquire)
    }
}

struct BoundarySignal {
    permits: tokio::sync::Semaphore,
}

impl Default for BoundarySignal {
    fn default() -> Self {
        Self {
            permits: tokio::sync::Semaphore::new(0),
        }
    }
}

impl BoundarySignal {
    fn add_one(&self) {
        self.permits.add_permits(1);
    }

    async fn wait_many(&self, count: u32, timeout: Duration) -> bool {
        match tokio::time::timeout(timeout, self.permits.acquire_many(count)).await {
            Ok(Ok(permit)) => {
                permit.forget();
                true
            }
            _ => false,
        }
    }

    async fn wait_timeout(&self, timeout: Duration) -> bool {
        self.wait_many(1, timeout).await
    }
}

#[derive(Clone)]
struct SpillProbe {
    boundary_reached: Arc<BoundarySignal>,
    suspended_signal: Arc<Signal>,
    resumed_signal: Arc<Signal>,
    b_started: Arc<Signal>,
    c_started: Arc<Signal>,
    a_interrupted: Arc<Signal>,
    hold_tag_a_at_boundary: Arc<AtomicBool>,
    hold_tag_b: Arc<AtomicBool>,
    fail_disk_write: Arc<AtomicBool>,
    corrupt_on_resume: Arc<AtomicBool>,
    suspend_attempts: Arc<AtomicUsize>,
    suspend_successes: Arc<AtomicUsize>,
    verify_passed: Arc<AtomicUsize>,
    disk_loads: Arc<AtomicUsize>,
    restored_tokens: Arc<AtomicUsize>,
    payload_bit_exact: Arc<AtomicBool>,
    order_log: Arc<std::sync::Mutex<Vec<&'static str>>>,
}

impl SpillProbe {
    fn new(hold_a: bool) -> Self {
        Self {
            boundary_reached: Arc::new(BoundarySignal::default()),
            suspended_signal: Arc::new(Signal::default()),
            resumed_signal: Arc::new(Signal::default()),
            b_started: Arc::new(Signal::default()),
            c_started: Arc::new(Signal::default()),
            a_interrupted: Arc::new(Signal::default()),
            hold_tag_a_at_boundary: Arc::new(AtomicBool::new(hold_a)),
            hold_tag_b: Arc::new(AtomicBool::new(false)),
            fail_disk_write: Arc::new(AtomicBool::new(false)),
            corrupt_on_resume: Arc::new(AtomicBool::new(false)),
            suspend_attempts: Arc::new(AtomicUsize::new(0)),
            suspend_successes: Arc::new(AtomicUsize::new(0)),
            verify_passed: Arc::new(AtomicUsize::new(0)),
            disk_loads: Arc::new(AtomicUsize::new(0)),
            restored_tokens: Arc::new(AtomicUsize::new(0)),
            payload_bit_exact: Arc::new(AtomicBool::new(false)),
            order_log: Arc::new(std::sync::Mutex::new(Vec::new())),
        }
    }
}

struct MockLane {
    tag: u32,
    prompt: Vec<u32>,
    cursor: usize,
    produced: u64,
}

impl MockLane {
    fn compute_block_bytes(prompt: &[u32], end: usize) -> Vec<u8> {
        let start = end - SNAPSHOT_BLOCK;
        let mut out = Vec::with_capacity(SNAPSHOT_BLOCK * 4);
        for &tok in &prompt[start..end] {
            out.extend_from_slice(&tok.to_le_bytes());
        }
        out
    }

    fn compute_anchor_bytes(prompt: &[u32], end: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(16);
        out.extend_from_slice(&(end as u64).to_le_bytes());
        let sum: u64 = prompt[..end].iter().map(|&t| t as u64).sum();
        out.extend_from_slice(&sum.to_le_bytes());
        out
    }

    fn next_token(&mut self) -> u32 {
        self.produced += 1;
        let sum: u32 = self.prompt.iter().fold(0u32, |acc, &t| acc.wrapping_add(t));
        self.tag * 10_000 + (sum % 97) * 100 + self.produced as u32
    }
}

struct MockSuspendDevice {
    scope: Option<CacheScope>,
    domain: Domain,
    probe: SpillProbe,
    lanes: BTreeMap<usize, MockLane>,
    pause_boundary: usize,
    clock: Duration,
}

impl Device for MockSuspendDevice {
    fn open(&mut self, slot: usize, open: SessionOpen) -> std::result::Result<Opened, TextError> {
        let tag = open.prompt.first().copied().unwrap_or(0);
        if tag == 2 {
            self.probe.b_started.notify();
            self.probe.order_log.lock().unwrap().push("open-b");
        } else if tag == 3 {
            self.probe.c_started.notify();
            self.probe.order_log.lock().unwrap().push("open-c");
        }
        self.lanes.insert(
            slot,
            MockLane {
                tag,
                prompt: open.prompt,
                cursor: 0,
                produced: 0,
            },
        );
        Ok(Opened::default())
    }

    fn close(&mut self, slot: usize) {
        self.lanes.remove(&slot);
    }

    fn set_context_limit(&mut self, _slot: usize, _context_len: usize) -> std::result::Result<(), TextError> {
        Ok(())
    }

    fn facts(&self, slot: usize) -> Facts {
        let lane = &self.lanes[&slot];
        Facts {
            plan: Plan::EXACT,
            plain_plan: Plan::EXACT,
            guard_nax_width: false,
            mode: PrecisionMode::Exact,
            context_left: 4096,
            prefill_remaining: lane.prompt.len().saturating_sub(lane.cursor),
            mtp_ready: false,
            dflash2_ready: false,
            copy_ready: false,
            capture_due: false,
            prefill_cohort: None,
            has_media: false,
        }
    }

    fn defers_prefill(&self) -> bool {
        false
    }

    fn prefill(&mut self, slot: usize, _readout: &Readout) -> std::result::Result<Option<u32>, TextError> {
        self.clock += Duration::from_millis(1);
        let lane = self.lanes.get_mut(&slot).unwrap();
        if lane.tag == 2 && self.probe.hold_tag_b.load(Ordering::Acquire) {
            return Ok(None);
        }
        if lane.tag == 1
            && lane.cursor == self.pause_boundary
            && self.probe.hold_tag_a_at_boundary.load(Ordering::Acquire)
        {
            return Ok(None);
        }
        lane.cursor = (lane.cursor + SNAPSHOT_BLOCK).min(lane.prompt.len());
        if lane.tag == 1
            && lane.cursor == self.pause_boundary
            && self.probe.hold_tag_a_at_boundary.load(Ordering::Acquire)
        {
            self.probe.boundary_reached.add_one();
        }
        if lane.cursor == lane.prompt.len() {
            Ok(Some(lane.next_token()))
        } else {
            Ok(None)
        }
    }

    fn prefill_cohort(&mut self, slots: &[usize]) -> Vec<std::result::Result<CohortPrefill, TextError>> {
        slots
            .iter()
            .map(|&slot| {
                self.prefill(slot, &Readout { spec: Default::default(), mask: None })
                    .map(|seed| CohortPrefill { chunks: Vec::new(), seed })
            })
            .collect()
    }

    fn decode(&mut self, lanes: &[(usize, u32)]) -> Vec<std::result::Result<u32, TextError>> {
        self.clock += Duration::from_millis(1);
        lanes
            .iter()
            .map(|&(slot, _)| Ok(self.lanes.get_mut(&slot).unwrap().next_token()))
            .collect()
    }

    fn decode_one(&mut self, slot: usize, _token: u32, _readout: &Readout) -> std::result::Result<u32, TextError> {
        self.clock += Duration::from_millis(1);
        Ok(self.lanes.get_mut(&slot).unwrap().next_token())
    }

    fn mtp_draft(&mut self, _slot: usize, _token: u32) -> std::result::Result<u32, TextError> {
        Ok(0)
    }

    fn mtp_verify(&mut self, _lanes: &[(usize, u32, u32, usize)]) -> Vec<std::result::Result<MtpStep, TextError>> {
        Vec::new()
    }

    fn mtp_verify_constrained(
        &mut self,
        _slot: usize,
        _token: u32,
        _draft: u32,
        _max_rows: usize,
        _constraint: &mut vesperforge::grammar::Constraint,
    ) -> std::result::Result<MtpStep, TextError> {
        Err(TextError::from("unused"))
    }

    fn dflash2_verify_constrained(
        &mut self,
        _slot: usize,
        _token: u32,
        _max_rows: usize,
        _readout: &Readout,
        _constraint: &mut vesperforge::grammar::Constraint,
    ) -> std::result::Result<DFlash2Step, TextError> {
        Err(TextError::from("unused"))
    }

    fn copy_step(&mut self, _slot: usize, _token: u32, _max_rows: usize) -> std::result::Result<CopyStep, TextError> {
        Err(TextError::from("unused"))
    }

    fn capture(&mut self, _slot: usize, _ragged: bool) -> std::result::Result<Option<[u8; 32]>, TextError> {
        Ok(None)
    }

    fn can_suspend_slot(&self, slot: usize) -> bool {
        let Some(scope) = self.scope.as_ref() else {
            return false;
        };
        if !scope.can_persist_cold_blocks() {
            return false;
        }
        self.lanes.get(&slot).is_some_and(|lane| {
            lane.cursor > 0
                && lane.cursor < lane.prompt.len()
                && lane.cursor.is_multiple_of(SNAPSHOT_BLOCK)
        })
    }

    fn suspend_slot(
        &mut self,
        slot: usize,
        ragged: bool,
        deadline: std::time::Instant,
    ) -> std::result::Result<Option<SuspendedDeviceState>, TextError> {
        self.probe.suspend_attempts.fetch_add(1, Ordering::AcqRel);
        if std::time::Instant::now() >= deadline || !self.can_suspend_slot(slot) {
            return Ok(None);
        }
        if self.probe.fail_disk_write.load(Ordering::Acquire) {
            // Injected disk capture/verification failure must leave slot untouched.
            return Ok(None);
        }
        let scope = self.scope.as_ref().unwrap().clone();
        let lane = &self.lanes[&slot];
        let prompt = lane.prompt.clone();
        let cursor = lane.cursor;
        let mut chain = BlockChain::default();
        let Some(plan) = scope.store_durable_with_chains_before(
            &self.domain,
            Some(&mut chain),
            None,
            &prompt,
            cursor,
            deadline,
            |ends, sink| {
                ends.iter().all(|&end| {
                    let bytes = MockLane::compute_block_bytes(&prompt, end as usize);
                    sink(SnapshotRecord::Block {
                        end: end as usize,
                        bytes: &bytes,
                        cells: 0,
                    })
                }) && {
                    let anchor = MockLane::compute_anchor_bytes(&prompt, cursor);
                    sink(SnapshotRecord::Anchor {
                        end: cursor,
                        bytes: &anchor,
                    })
                }
            },
        ) else {
            return Ok(None);
        };
        if !scope.verify_durable_plan_before(&plan, deadline) {
            return Ok(None);
        }
        self.probe.verify_passed.fetch_add(1, Ordering::AcqRel);
        self.probe.suspend_successes.fetch_add(1, Ordering::AcqRel);
        self.lanes.remove(&slot);
        // Release the boundary hold so A finishes smoothly once resumed.
        self.probe.hold_tag_a_at_boundary.store(false, Ordering::Release);
        self.probe.suspended_signal.notify();
        Ok(Some(SuspendedDeviceState {
            plan,
            prompt,
            mode: PrecisionMode::Exact,
            scheduled_plan: Plan::EXACT,
            stop_ids: Vec::new(),
            mtp: false,
            dflash2: false,
            scope,
            canonical: self.domain.clone(),
            ragged_domain: self.domain.clone(),
            anchor_at: None,
            from_ragged: ragged,
            live_qsa_paging_disabled: false,
            qsa_paging: Default::default(),
        }))
    }

    fn resume_slot(
        &mut self,
        slot: usize,
        state: SuspendedDeviceState,
        _context: Option<usize>,
    ) -> std::result::Result<Opened, TextError> {
        self.probe.disk_loads.fetch_add(1, Ordering::AcqRel);
        let tag = state.prompt.first().copied().unwrap_or(0);
        if self.probe.corrupt_on_resume.load(Ordering::Acquire) {
            self.lanes.insert(
                slot,
                MockLane {
                    tag,
                    prompt: state.prompt,
                    cursor: 0,
                    produced: 0,
                },
            );
            self.probe.restored_tokens.store(0, Ordering::Release);
            self.probe.order_log.lock().unwrap().push("resume-a");
            self.probe.resumed_signal.notify();
            return Ok(Opened::default());
        }
        let restored = state
            .scope
            .load(&state.plan)
            .ok_or_else(|| TextError::from("missing durable snapshot on resume"))?;
        let expected_anchor = MockLane::compute_anchor_bytes(&state.prompt, restored.end);
        let mut exact = restored.anchor() == expected_anchor.as_slice();
        for idx in 0..restored.block_count() {
            let block_end = (idx + 1) * SNAPSHOT_BLOCK;
            let expected_block = MockLane::compute_block_bytes(&state.prompt, block_end);
            let actual = restored.read_block(idx).expect("readable disk block");
            if (*actual).as_ref() != expected_block.as_slice() {
                exact = false;
            }
        }
        self.probe.payload_bit_exact.store(exact, Ordering::Release);
        self.probe.restored_tokens.store(restored.end, Ordering::Release);
        self.lanes.insert(
            slot,
            MockLane {
                tag,
                prompt: state.prompt,
                cursor: restored.end,
                produced: 0,
            },
        );
        self.probe.order_log.lock().unwrap().push("resume-a");
        self.probe.resumed_signal.notify();
        Ok(Opened {
            cached_tokens: restored.end,
            tip: Some(restored.tip.0),
            ragged: state.from_ragged,
        })
    }

    fn evict(&mut self) -> u64 {
        0
    }

    fn now(&self) -> Duration {
        self.clock
    }
}

struct SpillBackend {
    models: Vec<Model>,
    lane_bytes: u64,
    model_lane_bytes: BTreeMap<String, u64>,
    probe: Option<SpillProbe>,
}

impl TextEngineBackend for SpillBackend {
    fn models(&self) -> Vec<Model> {
        self.models.clone()
    }

    fn prepare(&self, request: TextRequest) -> Result<PreparedText> {
        let input = request.input.as_str().unwrap_or_default().to_owned();
        let lane_bytes = self
            .model_lane_bytes
            .get(&request.model.id)
            .copied()
            .unwrap_or(self.lane_bytes);
        let (tag, prompt_len, limit, lane_scale): (u32, usize, u64, u64) = match input.as_str() {
            "long-a" | "long-a2" => (1, SNAPSHOT_BLOCK * 4, 4, 1),
            "short-c" => (3, SNAPSHOT_BLOCK, 2, 1),
            "big-b" => (2, SNAPSHOT_BLOCK, 2, 2),
            _ => (2, SNAPSHOT_BLOCK, 2, 1),
        };
        let lane_bytes = lane_bytes.saturating_mul(lane_scale);
        let mut prompt = Vec::with_capacity(prompt_len);
        prompt.push(tag);
        for i in 1..prompt_len {
            prompt.push(((tag as usize) * 31 + i) as u32);
        }
        Ok(PreparedText {
            vision_bytes: 0,
            lane: LaneSpec {
                open: SessionOpen {
                    prompt,
                    context: None,
                    stop_ids: Vec::new(),
                    mode: PrecisionMode::Exact,
                    plan: Plan::EXACT,
                    mtp: false,
                    dflash2: false,
                    snapshots: None,
                    media: Vec::new(),
                    qsa_paging: Default::default(),
                },
                readout: Readout {
                    spec: request.sampling,
                    mask: None,
                },
                limit,
            },
            budget: LaneBudget {
                base: lane_bytes,
                per_token: 0,
                step_tokens: 16,
                max_tokens: prompt_len as u64 + limit,
                growth_peak_per_token: 0,
                deepseek41: None,
                qsa_paged: None,
            },
            run: Box::new(SpillRun {
                id: request.id,
                prompt_len: prompt_len as u64,
                limit,
                produced: 0,
                on_interrupt: (tag == 1).then(|| {
                    self.probe
                        .as_ref()
                        .map(|probe| probe.a_interrupted.clone())
                }).flatten(),
            }),
        })
    }
}

struct SpillRun {
    id: String,
    prompt_len: u64,
    limit: u64,
    produced: u64,
    on_interrupt: Option<Arc<Signal>>,
}

impl TextRun for SpillRun {
    fn start(&mut self, opened: Opened, token: u32) -> Result<TextStep> {
        let started = E::ResponseStarted {
            response_id: self.id.clone(),
            input_tokens: self.prompt_len,
            cached_tokens: opened.cached_tokens as u64,
        };
        match self.accept(token)? {
            TextStep::Decode(mut evs) => {
                evs.insert(0, started);
                Ok(TextStep::Decode(evs))
            }
            TextStep::Finished { mut events, terminal } => {
                events.insert(0, started);
                Ok(TextStep::Finished { events, terminal })
            }
        }
    }

    fn accept(&mut self, token: u32) -> Result<TextStep> {
        self.produced += 1;
        let ev = E::OutputTextDelta {
            item_index: 0,
            text: format!("{token},"),
        };
        if self.produced >= self.limit {
            Ok(TextStep::Finished {
                events: vec![ev],
                terminal: E::Completed {
                    output_tokens: self.produced,
                    stop_reason: StopReason::EndTurn,
                    replay_segments: Vec::new(),
                    tip_block_key: None,
                },
            })
        } else {
            Ok(TextStep::Decode(vec![ev]))
        }
    }

    fn finish_on_memory_pressure(&mut self, fault: Fault) -> Result<TextStep> {
        Err(fault)
    }

    fn interrupt(&mut self) -> E {
        if let Some(sig) = &self.on_interrupt {
            sig.notify();
        }
        E::Interrupted {
            output_tokens: self.produced,
            rolled_back_to_turn_start: true,
        }
    }
}

struct SpillLoader {
    scope: Option<CacheScope>,
    probe: SpillProbe,
    pause_boundary: usize,
}

struct OneStepLoader {
    device: Option<Box<dyn Device>>,
    resident: u64,
}

impl ShardLoader for OneStepLoader {
    fn advance(&mut self) -> Result<LoadStep> {
        Ok(LoadStep::Ready {
            device: self.device.take().expect("device once"),
            resident_wired: self.resident,
            resident_peak: self.resident,
        })
    }
}

impl ModelLoader for SpillLoader {
    fn start_load(&self, spec: &ModelSpec) -> Result<Box<dyn ShardLoader>> {
        let device = MockSuspendDevice {
            scope: self.scope.clone(),
            domain: Domain::new([7; 32], b"vf-serve-spill-test".to_vec()),
            probe: self.probe.clone(),
            lanes: BTreeMap::new(),
            pause_boundary: self.pause_boundary,
            clock: Duration::ZERO,
        };
        Ok(Box::new(OneStepLoader {
            device: Some(Box::new(device)),
            resident: spec.full_wired_bytes,
        }))
    }
}

fn spill_model_spec(id: &str, resident_bytes: u64, lane_bytes: u64, queue_timeout_ms: u64) -> ModelSpec {
    ModelSpec {
        id: id.into(),
        kind: ModelKind::Text,
        family: "mock".into(),
        path: PathBuf::from(format!("/virtual/{id}")),
        max_position_embeddings: 1_048_576,
        weights_digest: format!("digest-{id}-v1"),
        disk_fingerprint: None,
        precision: PrecisionMode::Exact,
        convert_target: "exact".into(),
        quant_cache_dir: None,
        residency_mode: ResidencyMode::Auto,
        preload: true,
        pinned: false,
        idle_ttl_ms: 0,
        switch_aging_ms: 15_000,
        queue_wait_timeout_ms: queue_timeout_ms,
        load_timeout_ms: 60_000,
        min_residency_override_ms: None,
        estimate_available: true,
        full_wired_bytes: resident_bytes,
        full_peak_bytes: resident_bytes,
        min_wired_bytes: resident_bytes,
        min_peak_bytes: resident_bytes,
        load_peak_wired_bytes: resident_bytes,
        load_peak_bytes: resident_bytes,
        l1_reclaimable_bytes: 0,
        lane_base_bytes: lane_bytes,
        lane_bytes_per_token: 0,
        lane_reserve_tokens: 16,
        default_for: vec!["text".into()],
        image_profile: None,
    }
}

async fn spawn_spill_server(
    scope: Option<CacheScope>,
    probe: SpillProbe,
    lane_bytes: u64,
    headroom_bytes: u64,
    queue_timeout_ms: u64,
) -> (String, Arc<App>, Arc<AtomicU64>) {
    let model_bytes = 2 * GIB;
    let total_cap = model_bytes + headroom_bytes;
    let budget = DualGateBudget {
        metal_cap_bytes: total_cap,
        policy_cap_bytes: total_cap,
        os_reserve_bytes: 0,
        max_active_lanes: 4,
    };
    let spec = spill_model_spec("model-spill", model_bytes, lane_bytes, queue_timeout_ms);
    let registry = ModelRegistry::new(vec![spec]).unwrap();
    let cfg = AdmissionConfig {
        budget,
        max_queued: 32,
        max_queue_bytes: 16 * MIB,
        max_stall_ms: 60_000,
        native_working_set_bytes: None,
    };
    let clock_ms = Arc::new(AtomicU64::new(0));
    let clock_read = clock_ms.clone();
    let loader = Arc::new(SpillLoader {
        scope,
        probe: probe.clone(),
        pause_boundary: SNAPSHOT_BLOCK * 2,
    });
    let coordinator = Coordinator::with_multi_model_and_clock(
        cfg,
        Duration::from_secs(60),
        move || 64 * GIB,
        TextOptions {
            stall_limit: Duration::from_secs(60),
        },
        registry,
        loader,
        Arc::new(move || clock_read.load(Ordering::Acquire)),
    )
    .unwrap();
    coordinator.set_suspend_min_tokens((SNAPSHOT_BLOCK * 2) as u64);

    let backend = Arc::new(SpillBackend {
        models: vec![Model {
            id: "model-spill".into(),
            max_position_embeddings: 1_048_576,
        }],
        lane_bytes,
        model_lane_bytes: BTreeMap::new(),
        probe: Some(probe),
    });
    let db_dir = TempDir::new("db");
    let config = Config {
        database: db_dir.path().join("serve.sqlite"),
        ..Config::default()
    };
    let app = App::new(config, None, backend, Arc::new(NoImages), coordinator)
        .await
        .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let router = app.router();
    tokio::spawn(async move {
        let _keep_db = db_dir;
        let _ = axum::serve(listener, router).await;
    });
    (format!("http://{addr}"), app, clock_ms)
}

fn response_output_text(body: &Value) -> String {
    body["output"][0]["content"][0]["text"]
        .as_str()
        .unwrap_or_default()
        .to_owned()
}

/// End-to-end deterministic test:
/// A occupies 1.5 GiB and pauses at a 256-aligned prefill boundary (512 tokens).
/// B requests 1.5 GiB under 2 GiB headroom -> triggers pressure spill of A to real disk `.seg`,
/// verifies `verify_durable_plan`, releases A's 1.5 GiB lease, runs B to completion,
/// then automatically re-acquires lease for A, restores bit-exact from `.seg`, and matches
/// unpressured baseline output token-for-token with zero leaked lanes/wired bytes at end.
#[tokio::test]
async fn paused_long_prefill_spills_to_disk_and_resumes_bit_exact() {
    let dir = TempDir::new("bit-exact");
    let lane_bytes = (3 * GIB) / 2; // 1.5 GiB
    let headroom = 2 * GIB;

    // 1. Baseline unpressured run of A alone.
    let baseline_probe = SpillProbe::new(false);
    let (base_url, base_coord, _) = spawn_spill_server(None, baseline_probe, lane_bytes, headroom, 10_000).await;
    let client = Client::new();
    let base_resp: Value = client
        .post(format!("{base_url}/v1/responses"))
        .json(&json!({ "model": "model-spill", "input": "long-a" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(base_resp["status"], "completed");
    let baseline_text = response_output_text(&base_resp);
    assert!(!baseline_text.is_empty());
    assert_eq!(base_coord.device.active_lanes(), 0);
    assert_eq!(base_coord.device.reserved_lane_wired(), 0);
    drop(base_coord);

    // 2. Pressured run with real disk ContextStore in TempDir.
    let store = ContextStore::open(dir.path()).unwrap();
    let cache = Arc::new(SessionCache::new(store).unwrap());
    let scope = CacheScope::durable(cache);
    let probe = SpillProbe::new(true);
    let (url, coord, clock_ms) = spawn_spill_server(Some(scope), probe.clone(), lane_bytes, headroom, 10_000).await;

    let client_a = client.clone();
    let url_a = url.clone();
    let task_a = tokio::spawn(async move {
        client_a
            .post(format!("{url_a}/v1/responses"))
            .json(&json!({ "model": "model-spill", "input": "long-a" }))
            .send()
            .await
            .unwrap()
            .json::<Value>()
            .await
            .unwrap()
    });

    assert!(
        probe.boundary_reached.wait_timeout(Duration::from_secs(5)).await,
        "A must reach the 256-aligned prefill boundary"
    );
    assert_eq!(coord.device.active_lanes(), 1);
    assert_eq!(coord.device.reserved_lane_wired(), lane_bytes);

    // Submit B (needs 1.5 GiB against 0.5 GiB remaining headroom).
    let client_b = client.clone();
    let url_b = url.clone();
    let task_b = tokio::spawn(async move {
        client_b
            .post(format!("{url_b}/v1/responses"))
            .json(&json!({ "model": "model-spill", "input": "short-b" }))
            .send()
            .await
            .unwrap()
            .json::<Value>()
            .await
            .unwrap()
    });

    // Advance virtual clock >= 50ms once B is queued so pressure spill triggers deterministically.
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while !probe.suspended_signal.wait_timeout(Duration::from_millis(5)).await {
        assert!(std::time::Instant::now() < deadline, "timed out waiting for spill");
        clock_ms.fetch_add(60, Ordering::AcqRel);
        let _ = coord.device.tick_admission_for_test(0).await;
    }

    // Verify `.seg` files were actually written on disk and verified.
    let seg_count = std::fs::read_dir(dir.path())
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().is_some_and(|ext| ext == "seg"))
        .count();
    assert!(seg_count >= 1, "expected at least one .seg file in TempDir");
    assert_eq!(probe.suspend_successes.load(Ordering::Acquire), 1);
    assert_eq!(probe.verify_passed.load(Ordering::Acquire), 1);

    let resp_b = task_b.await.unwrap();
    assert_eq!(resp_b["status"], "completed");

    let resp_a = task_a.await.unwrap();
    assert_eq!(resp_a["status"], "completed");
    assert_eq!(probe.disk_loads.load(Ordering::Acquire), 1);
    assert_eq!(probe.restored_tokens.load(Ordering::Acquire), SNAPSHOT_BLOCK * 2);
    assert!(
        probe.payload_bit_exact.load(Ordering::Acquire),
        "restored disk blocks and anchor must match bit-for-bit"
    );
    assert_eq!(
        response_output_text(&resp_a),
        baseline_text,
        "resumed A output must match unpressured baseline token-for-token"
    );

    // Wait briefly via admission tick for final release_grant accounting to settle.
    let _ = coord.device.tick_admission_for_test(0).await;
    assert_eq!(coord.device.active_lanes(), 0);
    assert_eq!(coord.device.reserved_lane_wired(), 0);
}


/// MemoryStore and NoContextStore must never spill, keeping original memory_pressure.
#[tokio::test]
async fn memory_and_no_store_never_spill_and_keep_memory_pressure() {
    let lane_bytes = (3 * GIB) / 2;
    let headroom = 2 * GIB;

    for (label, scope) in [
        ("memory_store", Some(CacheScope::memory(MemoryStore::new(16 * 1024 * 1024)))),
        ("no_store", None),
    ] {
        let probe = SpillProbe::new(true);
        let (url, coord, clock_ms) = spawn_spill_server(scope, probe.clone(), lane_bytes, headroom, 500).await;
        let client = Client::new();

        let c_a = client.clone();
        let u_a = url.clone();
        let task_a = tokio::spawn(async move {
            c_a.post(format!("{u_a}/v1/responses"))
                .json(&json!({ "model": "model-spill", "input": "long-a" }))
                .send()
                .await
                .unwrap()
        });
        assert!(probe.boundary_reached.wait_timeout(Duration::from_secs(5)).await, "{label}: A boundary");

        let c_b = client.clone();
        let u_b = url.clone();
        let mut task_b = tokio::spawn(async move {
            c_b.post(format!("{u_b}/v1/responses"))
                .json(&json!({ "model": "model-spill", "input": "short-b" }))
                .send()
                .await
                .unwrap()
        });

        // Advance virtual clock past 50ms pressure threshold and queue timeout (500ms)
        // until B is rejected without ever spilling A.
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        let resp_b = loop {
            assert!(std::time::Instant::now() < deadline, "{label}: timed out waiting for B rejection");
            tokio::select! {
                res = &mut task_b => break res.unwrap(),
                _ = tokio::task::yield_now() => {
                    clock_ms.fetch_add(100, Ordering::AcqRel);
                    let _ = coord.device.tick_admission_for_test(0).await;
                }
            }
        };
        assert_eq!(resp_b.status(), StatusCode::SERVICE_UNAVAILABLE, "{label}: B must fail under pressure");
        let body_b: Value = resp_b.json().await.unwrap();
        assert!(
            matches!(body_b["error"]["code"].as_str(), Some("queue_timeout" | "memory_pressure")),
            "{label}: unexpected error body {body_b}"
        );
        assert_eq!(probe.suspend_successes.load(Ordering::Acquire), 0);

        // Release A and confirm it completes cleanly.
        probe.hold_tag_a_at_boundary.store(false, Ordering::Release);
        let resp_a: Value = task_a.await.unwrap().json().await.unwrap();
        assert_eq!(resp_a["status"], "completed");
        let _ = coord.device.tick_admission_for_test(0).await;
        assert_eq!(coord.device.active_lanes(), 0);
        assert_eq!(coord.device.reserved_lane_wired(), 0);
    }
}

/// Injected disk write/verification failure must preserve A's slot and lease intact.
#[tokio::test]
async fn disk_write_or_verify_failure_preserves_slot_and_lease() {
    let dir = TempDir::new("write-fail");
    let store = ContextStore::open(dir.path()).unwrap();
    let cache = Arc::new(SessionCache::new(store).unwrap());
    let scope = CacheScope::durable(cache);
    let lane_bytes = (3 * GIB) / 2;
    let headroom = 2 * GIB;

    let probe = SpillProbe::new(true);
    probe.fail_disk_write.store(true, Ordering::Release);
    let (url, coord, clock_ms) = spawn_spill_server(Some(scope), probe.clone(), lane_bytes, headroom, 500).await;
    let client = Client::new();

    let c_a = client.clone();
    let u_a = url.clone();
    let task_a = tokio::spawn(async move {
        c_a.post(format!("{u_a}/v1/responses"))
            .json(&json!({ "model": "model-spill", "input": "long-a" }))
            .send()
            .await
            .unwrap()
            .json::<Value>()
            .await
            .unwrap()
    });
    assert!(probe.boundary_reached.wait_timeout(Duration::from_secs(5)).await);

    let c_b = client.clone();
    let u_b = url.clone();
    let task_b = tokio::spawn(async move {
        c_b.post(format!("{u_b}/v1/responses"))
            .json(&json!({ "model": "model-spill", "input": "short-b" }))
            .send()
            .await
            .unwrap()
    });

    // Advance virtual clock >= 50ms to trigger spill attempt, which fails cleanly.
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while probe.suspend_attempts.load(Ordering::Acquire) == 0 {
        assert!(std::time::Instant::now() < deadline, "timed out waiting for spill attempt");
        clock_ms.fetch_add(60, Ordering::AcqRel);
        let _ = coord.device.tick_admission_for_test(0).await;
        tokio::task::yield_now().await;
    }
    assert_eq!(probe.suspend_successes.load(Ordering::Acquire), 0);
    // Slot and lease for A must remain completely intact.
    assert_eq!(coord.device.active_lanes(), 1);
    assert_eq!(coord.device.reserved_lane_wired(), lane_bytes);

    // Expire B and allow A to finish without ever reading disk.
    clock_ms.fetch_add(1_000, Ordering::AcqRel);
    let _ = coord.device.tick_admission_for_test(0).await;
    let _ = task_b.await.unwrap();

    probe.hold_tag_a_at_boundary.store(false, Ordering::Release);
    let resp_a = task_a.await.unwrap();
    assert_eq!(resp_a["status"], "completed");
    assert_eq!(probe.disk_loads.load(Ordering::Acquire), 0);
    let _ = coord.device.tick_admission_for_test(0).await;
    assert_eq!(coord.device.active_lanes(), 0);
    assert_eq!(coord.device.reserved_lane_wired(), 0);
}


/// Cancelling a request while it is suspended on disk cleans it up without reading disk
/// and leaves active lanes and reserved wired memory at zero.
#[tokio::test]
async fn cancelled_suspended_lane_cleans_up_without_disk_read() {
    let dir = TempDir::new("cancel-suspended");
    let store = ContextStore::open(dir.path()).unwrap();
    let cache = Arc::new(SessionCache::new(store).unwrap());
    let scope = CacheScope::durable(cache);
    let lane_bytes = (3 * GIB) / 2;
    let headroom = 2 * GIB;

    let probe = SpillProbe::new(true);
    probe.hold_tag_b.store(true, Ordering::Release);
    let (url, coord, clock_ms) = spawn_spill_server(Some(scope), probe.clone(), lane_bytes, headroom, 10_000).await;
    let client = Client::new();

    let c_a = client.clone();
    let u_a = url.clone();
    let task_a = tokio::spawn(async move {
        let _ = c_a
            .post(format!("{u_a}/v1/responses"))
            .json(&json!({ "model": "model-spill", "input": "long-a" }))
            .send()
            .await;
    });
    assert!(probe.boundary_reached.wait_timeout(Duration::from_secs(5)).await);

    let c_b = client.clone();
    let u_b = url.clone();
    let task_b = tokio::spawn(async move {
        c_b.post(format!("{u_b}/v1/responses"))
            .json(&json!({ "model": "model-spill", "input": "short-b" }))
            .send()
            .await
            .unwrap()
            .json::<Value>()
            .await
            .unwrap()
    });

    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while !probe.suspended_signal.wait_timeout(Duration::from_millis(5)).await {
        assert!(std::time::Instant::now() < deadline, "timed out waiting for spill before cancel");
        clock_ms.fetch_add(60, Ordering::AcqRel);
        let _ = coord.device.tick_admission_for_test(0).await;
    }
    assert!(
        probe.b_started.wait_timeout(Duration::from_secs(5)).await,
        "B must start while held at barrier so A is cancelled strictly before B completes"
    );

    // Cancel A while B is still held active and wait until the server confirms A was removed
    // before releasing B.
    task_a.abort();
    let _ = task_a.await;
    assert!(
        probe.a_interrupted.wait_timeout(Duration::from_secs(5)).await,
        "server must remove cancelled suspended A before B is released"
    );
    probe.hold_tag_b.store(false, Ordering::Release);

    let resp_b = task_b.await.unwrap();
    assert_eq!(resp_b["status"], "completed");

    // Settle via admission tick and confirm A never read disk and all leases are zero.
    let _ = coord.device.tick_admission_for_test(0).await;
    assert_eq!(
        probe.disk_loads.load(Ordering::Acquire),
        0,
        "cancelled suspended lane must not read from disk"
    );
    assert_eq!(coord.device.active_lanes(), 0);
    assert_eq!(coord.device.reserved_lane_wired(), 0);
}

/// An older suspended lane must resume before a newer queued arrival once headroom frees up,
/// and must not ping-pong while a pressured waiter is still active.
#[tokio::test]
async fn suspended_lane_resumes_before_newer_arrival_without_ping_pong() {
    let dir = TempDir::new("anti-starvation");
    let store = ContextStore::open(dir.path()).unwrap();
    let cache = Arc::new(SessionCache::new(store).unwrap());
    let scope = CacheScope::durable(cache);
    let lane_bytes = (3 * GIB) / 2;
    let headroom = 2 * GIB;

    let probe = SpillProbe::new(true);
    probe.hold_tag_b.store(true, Ordering::Release);
    let (url, coord, clock_ms) =
        spawn_spill_server(Some(scope), probe.clone(), lane_bytes, headroom, 10_000).await;
    let client = Client::new();

    // A enters at virtual t=0 and pauses at the 256-aligned boundary.
    let c_a = client.clone();
    let u_a = url.clone();
    let task_a = tokio::spawn(async move {
        c_a.post(format!("{u_a}/v1/responses"))
            .json(&json!({ "model": "model-spill", "input": "long-a" }))
            .send()
            .await
            .unwrap()
            .json::<Value>()
            .await
            .unwrap()
    });
    assert!(probe.boundary_reached.wait_timeout(Duration::from_secs(5)).await);

    // B enters at virtual t=100 and triggers A's spill, then holds at barrier.
    clock_ms.store(100, Ordering::Release);
    let c_b = client.clone();
    let u_b = url.clone();
    let task_b = tokio::spawn(async move {
        c_b.post(format!("{u_b}/v1/responses"))
            .json(&json!({ "model": "model-spill", "input": "short-b" }))
            .send()
            .await
            .unwrap()
            .json::<Value>()
            .await
            .unwrap()
    });

    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while !probe.suspended_signal.wait_timeout(Duration::from_millis(5)).await {
        assert!(std::time::Instant::now() < deadline, "timed out waiting for A spill");
        clock_ms.fetch_add(60, Ordering::AcqRel);
        let _ = coord.device.tick_admission_for_test(0).await;
    }
    assert!(probe.b_started.wait_timeout(Duration::from_secs(5)).await);

    // C arrives later (t=500 > A's t=0) while B is still holding memory.
    clock_ms.store(500, Ordering::Release);
    let c_c = client.clone();
    let u_c = url.clone();
    let task_c = tokio::spawn(async move {
        c_c.post(format!("{u_c}/v1/responses"))
            .json(&json!({ "model": "model-spill", "input": "short-c" }))
            .send()
            .await
            .unwrap()
            .json::<Value>()
            .await
            .unwrap()
    });

    // Wait until C is actually queued in AdmissionEngine before releasing B.
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while coord.device.model_snapshots()[0].queued_requests == 0 {
        assert!(std::time::Instant::now() < deadline, "timed out waiting for C to queue");
        tokio::task::yield_now().await;
    }
    assert_eq!(
        probe.disk_loads.load(Ordering::Acquire),
        0,
        "A must not ping-pong resume while B holds headroom"
    );

    // Release B so older suspended A resumes before newer arrival C is opened.
    probe.hold_tag_b.store(false, Ordering::Release);
    let resp_b = task_b.await.unwrap();
    let resp_a = task_a.await.unwrap();
    let resp_c = task_c.await.unwrap();
    assert_eq!(resp_b["status"], "completed");
    assert_eq!(resp_a["status"], "completed");
    assert_eq!(resp_c["status"], "completed");

    let log = probe.order_log.lock().unwrap().clone();
    let pos_resume_a = log
        .iter()
        .position(|&entry| entry == "resume-a")
        .expect("A must resume");
    let pos_open_c = log
        .iter()
        .position(|&entry| entry == "open-c")
        .expect("C must open");
    assert!(
        pos_resume_a < pos_open_c,
        "older suspended A must resume before newer arrival C, got order {log:?}"
    );
    let _ = coord.device.tick_admission_for_test(0).await;
    assert_eq!(coord.device.active_lanes(), 0);
    assert_eq!(coord.device.reserved_lane_wired(), 0);
}

/// Same-model `control_unload(drain=false)` rejects while a lane is suspended,
/// `control_unload(drain=true)` drains a suspended lane to completion, and a bounded
/// `resume_timeout` ensures `drain=true` terminates cleanly if memory never frees up.
#[tokio::test]
async fn same_model_manual_unload_and_resume_timeout() {
    let dir = TempDir::new("same-model-drain-timeout");
    let store = ContextStore::open(dir.path()).unwrap();
    let cache = Arc::new(SessionCache::new(store).unwrap());
    let scope = CacheScope::durable(cache);
    let lane_bytes = (3 * GIB) / 2;
    let headroom = 2 * GIB;

    let probe = SpillProbe::new(true);
    probe.hold_tag_b.store(true, Ordering::Release);
    let (url, coord, clock_ms) =
        spawn_spill_server(Some(scope.clone()), probe.clone(), lane_bytes, headroom, 10_000).await;
    let client = Client::new();

    let c_a = client.clone();
    let u_a = url.clone();
    let task_a = tokio::spawn(async move {
        c_a.post(format!("{u_a}/v1/responses"))
            .json(&json!({ "model": "model-spill", "input": "long-a" }))
            .send()
            .await
            .unwrap()
            .json::<Value>()
            .await
            .unwrap()
    });
    assert!(probe.boundary_reached.wait_timeout(Duration::from_secs(5)).await);

    let c_b = client.clone();
    let u_b = url.clone();
    let task_b = tokio::spawn(async move {
        c_b.post(format!("{u_b}/v1/responses"))
            .json(&json!({ "model": "model-spill", "input": "short-b" }))
            .send()
            .await
            .unwrap()
            .json::<Value>()
            .await
            .unwrap()
    });
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while !probe.suspended_signal.wait_timeout(Duration::from_millis(5)).await {
        assert!(std::time::Instant::now() < deadline, "timed out waiting for A to spill");
        clock_ms.fetch_add(60, Ordering::AcqRel);
        let _ = coord.device.tick_admission_for_test(0).await;
    }
    assert!(probe.b_started.wait_timeout(Duration::from_secs(5)).await);

    // Non-drain unload must reject while A is suspended.
    let err = coord
        .device
        .control_unload("model-spill".into(), false)
        .await
        .expect_err("drain=false unload must reject while a suspended lane exists");
    assert_eq!(err.code, "model_busy");

    // Set a short resume timeout while B stays held so A times out with memory_pressure and
    // drain=true still settles cleanly without hanging forever.
    coord.device.set_resume_timeout(Duration::from_millis(60));
    let _ = coord
        .device
        .control_unload("model-spill".into(), true)
        .await
        .unwrap();

    let resp_a = tokio::time::timeout(Duration::from_secs(5), task_a)
        .await
        .expect("suspended A must time out within resume_timeout")
        .unwrap();
    assert_eq!(resp_a["status"], "failed");
    assert_eq!(resp_a["error"]["code"], "memory_pressure");

    probe.hold_tag_b.store(false, Ordering::Release);
    let resp_b = task_b.await.unwrap();
    assert_eq!(resp_b["status"], "completed");

    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    loop {
        let _ = coord.device.tick_admission_for_test(0).await;
        let state = coord
            .device
            .model_snapshots()
            .into_iter()
            .find(|s| s.id == "model-spill")
            .unwrap()
            .state;
        if state == "cold" {
            break;
        }
        assert!(std::time::Instant::now() < deadline, "model-spill did not finish unloading");
        tokio::task::yield_now().await;
    }
    assert_eq!(coord.device.active_lanes(), 0);
    assert_eq!(coord.device.reserved_lane_wired(), 0);
}

/// Corrupted disk state on resume falls back cleanly from zero and completes bit-exact.
#[tokio::test]
async fn corrupted_disk_block_falls_back_cleanly_on_resume() {
    let dir = TempDir::new("corrupt-resume");
    let store = ContextStore::open(dir.path()).unwrap();
    let cache = Arc::new(SessionCache::new(store).unwrap());
    let scope = CacheScope::durable(cache);
    let lane_bytes = (3 * GIB) / 2;
    let headroom = 2 * GIB;

    let base_probe = SpillProbe::new(false);
    let (base_url, base_coord, _) =
        spawn_spill_server(None, base_probe, lane_bytes, headroom, 10_000).await;
    let client = Client::new();
    let base_resp: Value = client
        .post(format!("{base_url}/v1/responses"))
        .json(&json!({ "model": "model-spill", "input": "long-a" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let baseline_text = response_output_text(&base_resp);
    drop(base_coord);

    let probe = SpillProbe::new(true);
    probe.corrupt_on_resume.store(true, Ordering::Release);
    let (url, coord, clock_ms) =
        spawn_spill_server(Some(scope), probe.clone(), lane_bytes, headroom, 10_000).await;

    let c_a = client.clone();
    let u_a = url.clone();
    let task_a = tokio::spawn(async move {
        c_a.post(format!("{u_a}/v1/responses"))
            .json(&json!({ "model": "model-spill", "input": "long-a" }))
            .send()
            .await
            .unwrap()
            .json::<Value>()
            .await
            .unwrap()
    });
    assert!(probe.boundary_reached.wait_timeout(Duration::from_secs(5)).await);

    let c_b = client.clone();
    let u_b = url.clone();
    let task_b = tokio::spawn(async move {
        c_b.post(format!("{u_b}/v1/responses"))
            .json(&json!({ "model": "model-spill", "input": "short-b" }))
            .send()
            .await
            .unwrap()
            .json::<Value>()
            .await
            .unwrap()
    });
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while !probe.suspended_signal.wait_timeout(Duration::from_millis(5)).await {
        assert!(std::time::Instant::now() < deadline, "timed out waiting for spill");
        clock_ms.fetch_add(60, Ordering::AcqRel);
        let _ = coord.device.tick_admission_for_test(0).await;
    }

    let resp_b = task_b.await.unwrap();
    assert_eq!(resp_b["status"], "completed");
    let resp_a = task_a.await.unwrap();
    assert_eq!(resp_a["status"], "completed");
    assert_eq!(probe.restored_tokens.load(Ordering::Acquire), 0);
    assert_eq!(response_output_text(&resp_a), baseline_text);
    let _ = coord.device.tick_admission_for_test(0).await;
    assert_eq!(coord.device.active_lanes(), 0);
    assert_eq!(coord.device.reserved_lane_wired(), 0);
}

/// Single-model `run_single` spills multiple small paused victims in one `SuspendAndReserve`
/// loop when one victim is insufficient, and rejects new ordinary arrivals while lanes are
/// suspended so resuming lanes are never starved.
#[tokio::test]
async fn single_model_multi_victim_spill_and_anti_starvation() {
    let dir = TempDir::new("single-multi-victim");
    let store = ContextStore::open(dir.path()).unwrap();
    let cache = Arc::new(SessionCache::new(store).unwrap());
    let scope = CacheScope::durable(cache);
    let small_lane = (3 * GIB) / 4; // 0.75 GiB each
    let headroom = 2 * GIB;

    let probe = SpillProbe::new(true);
    probe.hold_tag_b.store(true, Ordering::Release);
    let device = MockSuspendDevice {
        scope: Some(scope),
        domain: Domain::new([7; 32], b"mock-spill".to_vec()),
        probe: probe.clone(),
        lanes: BTreeMap::new(),
        pause_boundary: SNAPSHOT_BLOCK * 2,
        clock: Duration::ZERO,
    };
    let budget = DualGateBudget {
        metal_cap_bytes: headroom,
        policy_cap_bytes: headroom,
        os_reserve_bytes: 0,
        max_active_lanes: 4,
    };
    let coordinator = Coordinator::with_text(
        budget,
        Duration::from_secs(60),
        move || 64 * GIB,
        vf_serve::backend::Memory::default(),
        vf_serve::backend::Memory::default(),
        TextOptions {
            stall_limit: Duration::from_secs(60),
        },
        move || Ok(Box::new(device)),
    )
    .unwrap();
    coordinator.set_suspend_min_tokens((SNAPSHOT_BLOCK * 2) as u64);

    let backend = Arc::new(SpillBackend {
        models: vec![Model {
            id: "model-spill".into(),
            max_position_embeddings: 1_048_576,
        }],
        lane_bytes: small_lane,
        model_lane_bytes: BTreeMap::new(),
        probe: Some(probe.clone()),
    });
    let db_dir = TempDir::new("db-single-multi");
    let config = Config {
        database: db_dir.path().join("serve.sqlite"),
        ..Config::default()
    };
    let app = App::new(config, None, backend, Arc::new(NoImages), coordinator)
        .await
        .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let router = app.router();
    tokio::spawn(async move {
        let _keep_db = db_dir;
        let _ = axum::serve(listener, router).await;
    });
    let url = format!("http://{addr}");
    let client = Client::new();

    // Start A1 (0.75 GiB) and A2 (0.75 GiB) = 1.5 GiB active, leaving 0.5 GiB free.
    let c1 = client.clone();
    let u1 = url.clone();
    let task_a1 = tokio::spawn(async move {
        c1.post(format!("{u1}/v1/responses"))
            .json(&json!({ "model": "model-spill", "input": "long-a" }))
            .send()
            .await
            .unwrap()
            .json::<Value>()
            .await
            .unwrap()
    });
    let c2 = client.clone();
    let u2 = url.clone();
    let task_a2 = tokio::spawn(async move {
        c2.post(format!("{u2}/v1/responses"))
            .json(&json!({ "model": "model-spill", "input": "long-a2" }))
            .send()
            .await
            .unwrap()
            .json::<Value>()
            .await
            .unwrap()
    });

    // Wait deterministically until both A1 and A2 reach the pause boundary.
    assert!(
        probe.boundary_reached.wait_many(2, Duration::from_secs(5)).await,
        "timed out waiting for A1 and A2 boundaries"
    );

    // Submit big-b (1.5 GiB): spilling 1 victim frees only 0.75 GiB (1.25 GiB free < 1.5 GiB),
    // so run_single must loop and spill BOTH A1 and A2 in one SuspendAndReserve call.
    let cb = client.clone();
    let ub = url.clone();
    let task_b = tokio::spawn(async move {
        cb.post(format!("{ub}/v1/responses"))
            .json(&json!({ "model": "model-spill", "input": "big-b" }))
            .send()
            .await
            .unwrap()
            .json::<Value>()
            .await
            .unwrap()
    });
    assert!(probe.b_started.wait_timeout(Duration::from_secs(5)).await);
    assert_eq!(probe.suspend_successes.load(Ordering::Acquire), 2);

    // While A1 and A2 are suspended, a new ordinary arrival C must be rejected with
    // memory_pressure rather than starving suspended lanes.
    let resp_c = client
        .post(format!("{url}/v1/responses"))
        .json(&json!({ "model": "model-spill", "input": "short-c" }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp_c.status(), StatusCode::SERVICE_UNAVAILABLE);

    // Release B so both suspended A1 and A2 resume and complete.
    probe.hold_tag_b.store(false, Ordering::Release);
    let resp_b = task_b.await.unwrap();
    assert_eq!(resp_b["status"], "completed");
    let resp_a1 = task_a1.await.unwrap();
    let resp_a2 = task_a2.await.unwrap();
    assert_eq!(resp_a1["status"], "completed");
    assert_eq!(resp_a2["status"], "completed");
    assert_eq!(probe.disk_loads.load(Ordering::Acquire), 2);
    assert_eq!(app.device.active_lanes(), 0);
    assert_eq!(app.device.reserved_lane_wired(), 0);
}

/// Cross-model spill main path:
/// Model A is preloaded (1 GiB weights) and holds a paused long prefill (2 GiB lane) under a
/// 4 GiB cap (leaving 1 GiB free). Cold Model B (1.5 GiB weights + 1.5 GiB lane) arrives and
/// faces memory shortfall -> spills A's paused prefill to real disk `.seg`, loads and serves B
/// to completion, then idle B unloads and A resumes 0-ULP bit-exact from disk matching the
/// unpressured baseline output token-for-token.
#[tokio::test]
async fn cross_model_spill_frees_memory_for_cold_model_and_resumes_bit_exact() {
    let dir = TempDir::new("cross-model-bit-exact");
    let store = ContextStore::open(dir.path()).unwrap();
    let cache = Arc::new(SessionCache::new(store).unwrap());
    let scope = CacheScope::durable(cache);

    // 1. Capture unpressured baseline output for long-a on model-a.
    let base_probe = SpillProbe::new(false);
    let (base_url, base_coord, _) =
        spawn_spill_server(None, base_probe, 2 * GIB, 4 * GIB, 10_000).await;
    let client = Client::new();
    let base_resp: Value = client
        .post(format!("{base_url}/v1/responses"))
        .json(&json!({ "model": "model-spill", "input": "long-a" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(base_resp["status"], "completed");
    let baseline_text = response_output_text(&base_resp);
    drop(base_coord);

    // 2. Start multi-model server with model-a (preloaded 1 GiB, 2 GiB lane) and
    //    model-b (cold 1.5 GiB, 1.5 GiB lane, default idle_ttl = 0) under 4 GiB cap.
    let probe = SpillProbe::new(true);
    let budget = DualGateBudget {
        metal_cap_bytes: 4 * GIB,
        policy_cap_bytes: 4 * GIB,
        os_reserve_bytes: 0,
        max_active_lanes: 4,
    };
    let mut spec_a = spill_model_spec("model-a", GIB, 2 * GIB, 10_000);
    spec_a.preload = true;
    spec_a.min_residency_override_ms = Some(0);
    let mut spec_b = spill_model_spec("model-b", (3 * GIB) / 2, (3 * GIB) / 2, 10_000);
    spec_b.preload = false;
    spec_b.idle_ttl_ms = 0;
    spec_b.min_residency_override_ms = Some(0);
    spec_b.default_for = Vec::new();

    let registry = ModelRegistry::new(vec![spec_a, spec_b]).unwrap();
    let cfg = AdmissionConfig {
        budget,
        max_queued: 32,
        max_queue_bytes: 16 * MIB,
        max_stall_ms: 60_000,
        native_working_set_bytes: None,
    };
    let clock_ms = Arc::new(AtomicU64::new(0));
    let clock_read = clock_ms.clone();
    let loader = Arc::new(SpillLoader {
        scope: Some(scope),
        probe: probe.clone(),
        pause_boundary: SNAPSHOT_BLOCK * 2,
    });
    let coordinator = Coordinator::with_multi_model_and_clock(
        cfg,
        Duration::from_secs(60),
        move || 64 * GIB,
        TextOptions {
            stall_limit: Duration::from_secs(60),
        },
        registry,
        loader,
        Arc::new(move || clock_read.load(Ordering::Acquire)),
    )
    .unwrap();
    coordinator.set_suspend_min_tokens((SNAPSHOT_BLOCK * 2) as u64);

    let mut model_lane_bytes = BTreeMap::new();
    model_lane_bytes.insert("model-a".into(), 2 * GIB);
    model_lane_bytes.insert("model-b".into(), (3 * GIB) / 2);
    let backend = Arc::new(SpillBackend {
        models: vec![
            Model {
                id: "model-a".into(),
                max_position_embeddings: 1_048_576,
            },
            Model {
                id: "model-b".into(),
                max_position_embeddings: 1_048_576,
            },
        ],
        lane_bytes: 2 * GIB,
        model_lane_bytes,
        probe: Some(probe.clone()),
    });
    let db_dir = TempDir::new("db-cross-model");
    let config = Config {
        database: db_dir.path().join("serve.sqlite"),
        ..Config::default()
    };
    let app = App::new(config, None, backend, Arc::new(NoImages), coordinator)
        .await
        .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let router = app.router();
    tokio::spawn(async move {
        let _keep_db = db_dir;
        let _ = axum::serve(listener, router).await;
    });
    let url = format!("http://{addr}");

    // Start long-a on model-a and hold at 256-aligned boundary.
    let ca = client.clone();
    let ua = url.clone();
    let task_a = tokio::spawn(async move {
        ca.post(format!("{ua}/v1/responses"))
            .json(&json!({ "model": "model-a", "input": "long-a" }))
            .send()
            .await
            .unwrap()
            .json::<Value>()
            .await
            .unwrap()
    });
    assert!(probe.boundary_reached.wait_timeout(Duration::from_secs(5)).await);

    // Send cold model-b request -> blocked until cross-model spill frees A's 2 GiB paused prefill.
    let cb = client.clone();
    let ub = url.clone();
    let task_b = tokio::spawn(async move {
        cb.post(format!("{ub}/v1/responses"))
            .json(&json!({ "model": "model-b", "input": "short-b" }))
            .send()
            .await
            .unwrap()
            .json::<Value>()
            .await
            .unwrap()
    });

    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while !probe.suspended_signal.wait_timeout(Duration::from_millis(5)).await {
        assert!(
            std::time::Instant::now() < deadline,
            "timed out waiting for cross-model spill of A"
        );
        clock_ms.fetch_add(60, Ordering::AcqRel);
        let _ = app.device.tick_admission_for_test(0).await;
    }

    let resp_b = tokio::time::timeout(Duration::from_secs(10), task_b)
        .await
        .expect("cold model-b must complete after cross-model spill")
        .unwrap();
    assert_eq!(resp_b["status"], "completed");

    // With default TTL=0 and no manual unload, schedule() evicts idle model-b automatically
    // so model-a resumes bit-exact from disk.
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while !probe.resumed_signal.wait_timeout(Duration::from_millis(5)).await {
        assert!(
            std::time::Instant::now() < deadline,
            "timed out waiting for A to resume after idle B evicts under TTL=0"
        );
        clock_ms.fetch_add(60, Ordering::AcqRel);
        let _ = app.device.tick_admission_for_test(0).await;
    }

    let resp_a = tokio::time::timeout(Duration::from_secs(10), task_a)
        .await
        .expect("model-a must complete after resuming from disk")
        .unwrap();
    assert_eq!(resp_a["status"], "completed");
    assert!(probe.payload_bit_exact.load(Ordering::Acquire));
    assert_eq!(probe.restored_tokens.load(Ordering::Acquire), SNAPSHOT_BLOCK * 2);
    assert_eq!(response_output_text(&resp_a), baseline_text);
    let _ = app.device.tick_admission_for_test(0).await;
    assert_eq!(app.device.active_lanes(), 0);
    assert_eq!(app.device.reserved_lane_wired(), 0);
}

/// Concurrent `control_unload(drain=true)` on two loaded models holding active/paused lanes
/// settles both models cleanly to `cold` with zero cross-model drain deadlock.
#[tokio::test]
async fn multi_model_concurrent_manual_unload_drain_has_no_deadlock() {
    let dir = TempDir::new("dual-drain");
    let store = ContextStore::open(dir.path()).unwrap();
    let cache = Arc::new(SessionCache::new(store).unwrap());
    let scope = CacheScope::durable(cache);

    let probe = SpillProbe::new(true);
    let budget = DualGateBudget {
        metal_cap_bytes: 6 * GIB,
        policy_cap_bytes: 6 * GIB,
        os_reserve_bytes: 0,
        max_active_lanes: 4,
    };
    let mut spec_a = spill_model_spec("model-a", GIB, GIB, 10_000);
    spec_a.preload = true;
    let mut spec_b = spill_model_spec("model-b", GIB, GIB, 10_000);
    spec_b.preload = true;
    spec_b.default_for = Vec::new();

    let registry = ModelRegistry::new(vec![spec_a, spec_b]).unwrap();
    let cfg = AdmissionConfig {
        budget,
        max_queued: 32,
        max_queue_bytes: 16 * MIB,
        max_stall_ms: 60_000,
        native_working_set_bytes: None,
    };
    let clock_ms = Arc::new(AtomicU64::new(0));
    let clock_read = clock_ms.clone();
    let loader = Arc::new(SpillLoader {
        scope: Some(scope),
        probe: probe.clone(),
        pause_boundary: SNAPSHOT_BLOCK * 2,
    });
    let coordinator = Coordinator::with_multi_model_and_clock(
        cfg,
        Duration::from_secs(60),
        move || 64 * GIB,
        TextOptions {
            stall_limit: Duration::from_secs(60),
        },
        registry,
        loader,
        Arc::new(move || clock_read.load(Ordering::Acquire)),
    )
    .unwrap();
    coordinator.set_suspend_min_tokens((SNAPSHOT_BLOCK * 2) as u64);

    let backend = Arc::new(SpillBackend {
        models: vec![
            Model {
                id: "model-a".into(),
                max_position_embeddings: 1_048_576,
            },
            Model {
                id: "model-b".into(),
                max_position_embeddings: 1_048_576,
            },
        ],
        lane_bytes: GIB,
        model_lane_bytes: BTreeMap::new(),
        probe: Some(probe.clone()),
    });
    let db_dir = TempDir::new("db-dual-drain");
    let config = Config {
        database: db_dir.path().join("serve.sqlite"),
        ..Config::default()
    };
    let app = App::new(config, None, backend, Arc::new(NoImages), coordinator)
        .await
        .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let router = app.router();
    tokio::spawn(async move {
        let _keep_db = db_dir;
        let _ = axum::serve(listener, router).await;
    });
    let url = format!("http://{addr}");
    let client = Client::new();

    // Start one paused prefill on model-a and one on model-b simultaneously.
    let ca = client.clone();
    let ua = url.clone();
    let task_a = tokio::spawn(async move {
        ca.post(format!("{ua}/v1/responses"))
            .json(&json!({ "model": "model-a", "input": "long-a" }))
            .send()
            .await
            .unwrap()
            .json::<Value>()
            .await
            .unwrap()
    });
    let cb = client.clone();
    let ub = url.clone();
    let task_b = tokio::spawn(async move {
        cb.post(format!("{ub}/v1/responses"))
            .json(&json!({ "model": "model-b", "input": "long-a2" }))
            .send()
            .await
            .unwrap()
            .json::<Value>()
            .await
            .unwrap()
    });
    assert!(probe.boundary_reached.wait_many(2, Duration::from_secs(5)).await);

    // Concurrently trigger manual_unload(drain=true) on both models.
    let (res_a, res_b) = tokio::join!(
        app.device.control_unload("model-a".into(), true),
        app.device.control_unload("model-b".into(), true),
    );
    assert!(res_a.is_ok());
    assert!(res_b.is_ok());

    // Release boundary hold so both active lanes finish and drain both models to cold.
    probe.hold_tag_a_at_boundary.store(false, Ordering::Release);
    let (resp_a, resp_b) = tokio::time::timeout(Duration::from_secs(10), async {
        tokio::join!(task_a, task_b)
    })
    .await
    .expect("concurrent manual_unload(drain=true) must not deadlock");
    assert_eq!(resp_a.unwrap()["status"], "completed");
    assert_eq!(resp_b.unwrap()["status"], "completed");

    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    loop {
        let _ = app.device.tick_admission_for_test(0).await;
        let snaps = app.device.model_snapshots();
        if snaps.iter().all(|s| s.state == "cold") {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "both models must finish draining to cold: {snaps:?}"
        );
        tokio::task::yield_now().await;
    }
    assert_eq!(app.device.active_lanes(), 0);
    assert_eq!(app.device.reserved_lane_wired(), 0);
}

/// Three-model 6 GiB cap dual-drain test:
/// A (1 GiB + 2 GiB lane) and C (1 GiB + 2 GiB lane) both pause at 256-aligned boundaries.
/// Cold B (2.5 GiB weights + 0.5 GiB lane, default TTL=0) arrives and spills A/C, completes,
/// and remains resident idle (leaving 1.5 GiB free < 2 GiB). Concurrent `control_unload(drain=true)`
/// on A and C evicts idle B via `schedule()` and drains both A and C cleanly to `cold`.
#[tokio::test]
async fn dual_drain_three_models_evicts_idle_resident_b_and_drains_a_c() {
    let dir = TempDir::new("dual-drain-3model");
    let store = ContextStore::open(dir.path()).unwrap();
    let cache = Arc::new(SessionCache::new(store).unwrap());
    let scope = CacheScope::durable(cache);

    let probe = SpillProbe::new(true);
    probe.hold_tag_b.store(true, Ordering::Release);
    let budget = DualGateBudget {
        metal_cap_bytes: 6 * GIB,
        policy_cap_bytes: 6 * GIB,
        os_reserve_bytes: 0,
        max_active_lanes: 4,
    };
    let mut spec_a = spill_model_spec("model-a", GIB, 2 * GIB, 10_000);
    spec_a.preload = true;
    spec_a.min_residency_override_ms = Some(30_000);
    let mut spec_c = spill_model_spec("model-c", GIB, 2 * GIB, 10_000);
    spec_c.preload = true;
    spec_c.min_residency_override_ms = Some(30_000);
    spec_c.default_for = Vec::new();
    let mut spec_b = spill_model_spec("model-b", (5 * GIB) / 2, GIB / 2, 10_000);
    spec_b.preload = false;
    spec_b.idle_ttl_ms = 0;
    spec_b.min_residency_override_ms = Some(30_000);
    spec_b.default_for = Vec::new();

    let registry = ModelRegistry::new(vec![spec_a, spec_b, spec_c]).unwrap();
    let cfg = AdmissionConfig {
        budget,
        max_queued: 32,
        max_queue_bytes: 16 * MIB,
        max_stall_ms: 60_000,
        native_working_set_bytes: None,
    };
    let clock_ms = Arc::new(AtomicU64::new(0));
    let clock_read = clock_ms.clone();
    let loader = Arc::new(SpillLoader {
        scope: Some(scope),
        probe: probe.clone(),
        pause_boundary: SNAPSHOT_BLOCK * 2,
    });
    let coordinator = Coordinator::with_multi_model_and_clock(
        cfg,
        Duration::from_secs(60),
        move || 64 * GIB,
        TextOptions {
            stall_limit: Duration::from_secs(60),
        },
        registry,
        loader,
        Arc::new(move || clock_read.load(Ordering::Acquire)),
    )
    .unwrap();
    coordinator.set_suspend_min_tokens((SNAPSHOT_BLOCK * 2) as u64);

    let mut model_lane_bytes = BTreeMap::new();
    model_lane_bytes.insert("model-a".into(), 2 * GIB);
    model_lane_bytes.insert("model-c".into(), 2 * GIB);
    model_lane_bytes.insert("model-b".into(), GIB / 2);
    let backend = Arc::new(SpillBackend {
        models: vec![
            Model {
                id: "model-a".into(),
                max_position_embeddings: 1_048_576,
            },
            Model {
                id: "model-b".into(),
                max_position_embeddings: 1_048_576,
            },
            Model {
                id: "model-c".into(),
                max_position_embeddings: 1_048_576,
            },
        ],
        lane_bytes: 2 * GIB,
        model_lane_bytes,
        probe: Some(probe.clone()),
    });
    let db_dir = TempDir::new("db-dual-drain-3model");
    let config = Config {
        database: db_dir.path().join("serve.sqlite"),
        ..Config::default()
    };
    let app = App::new(config, None, backend, Arc::new(NoImages), coordinator)
        .await
        .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let router = app.router();
    tokio::spawn(async move {
        let _keep_db = db_dir;
        let _ = axum::serve(listener, router).await;
    });
    let url = format!("http://{addr}");
    let client = Client::new();

    // A (2 GiB) + C (2 GiB) + weights (2 GiB) = 6 GiB used.
    let ca = client.clone();
    let ua = url.clone();
    let task_a = tokio::spawn(async move {
        ca.post(format!("{ua}/v1/responses"))
            .json(&json!({ "model": "model-a", "input": "long-a" }))
            .send()
            .await
            .unwrap()
            .json::<Value>()
            .await
            .unwrap()
    });
    let cc = client.clone();
    let uc = url.clone();
    let task_c = tokio::spawn(async move {
        cc.post(format!("{uc}/v1/responses"))
            .json(&json!({ "model": "model-c", "input": "long-a2" }))
            .send()
            .await
            .unwrap()
            .json::<Value>()
            .await
            .unwrap()
    });
    assert!(probe.boundary_reached.wait_many(2, Duration::from_secs(5)).await);

    // Cold B (2.5 GiB weights) needs both A and C spilled (spilling 1 frees only 2 GiB < 2.5 GiB).
    let cb = client.clone();
    let ub = url.clone();
    let task_b = tokio::spawn(async move {
        cb.post(format!("{ub}/v1/responses"))
            .json(&json!({ "model": "model-b", "input": "short-b" }))
            .send()
            .await
            .unwrap()
            .json::<Value>()
            .await
            .unwrap()
    });
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while !probe.b_started.wait_timeout(Duration::from_millis(5)).await {
        assert!(
            std::time::Instant::now() < deadline,
            "timed out waiting for B to spill A and C and start"
        );
        clock_ms.fetch_add(60, Ordering::AcqRel);
        let _ = app.device.tick_admission_for_test(0).await;
    }
    assert_eq!(probe.suspend_successes.load(Ordering::Acquire), 2);

    // Release B so B finishes and becomes idle resident (2.5 GiB) with TTL=0 and 30s min_residency.
    probe.hold_tag_b.store(false, Ordering::Release);
    let resp_b = tokio::time::timeout(Duration::from_secs(10), task_b)
        .await
        .expect("B must complete")
        .unwrap();
    assert_eq!(resp_b["status"], "completed");

    // Issue concurrent manual_unload(drain=true) on both A and C while B is idle resident inside 30s.
    let (res_a, res_c) = tokio::join!(
        app.device.control_unload("model-a".into(), true),
        app.device.control_unload("model-c".into(), true),
    );
    assert!(res_a.is_ok());
    assert!(res_c.is_ok());

    let (resp_a, resp_c) = tokio::time::timeout(Duration::from_secs(10), async {
        tokio::join!(task_a, task_c)
    })
    .await
    .expect("A and C must evict idle B, resume, and finish draining without deadlock");
    assert_eq!(resp_a.unwrap()["status"], "completed");
    assert_eq!(resp_c.unwrap()["status"], "completed");

    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    loop {
        let _ = app.device.tick_admission_for_test(0).await;
        let snaps = app.device.model_snapshots();
        if snaps.iter().all(|s| s.state == "cold") {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "A, B, and C must all reach cold: {snaps:?}"
        );
        tokio::task::yield_now().await;
    }
    assert_eq!(app.device.active_lanes(), 0);
    assert_eq!(app.device.reserved_lane_wired(), 0);
}

