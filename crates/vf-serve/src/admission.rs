//! Pure synchronous, zero-Tokio, zero-MLX multi-model admission and lifecycle
//! state machine driven by a monotonic virtual millisecond clock.

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

use vesperforge::governor::DualGateBudget;

use crate::backend::{Fault, FaultStage, Memory, Result};
use crate::registry::{
    CalibrationEntry, MeasurementKind, ModelRegistry, ModelSnapshot, ModelSpec, ResidencyMode,
};

/// Grace period in milliseconds before aborting an orphan load that passed 50%.
pub const ORPHAN_GRACE_MS: u64 = 10_000;
/// Maximum stall timeout allowed while a model is draining for eviction.
pub const DRAINING_STALL_CAP_MS: u64 = 5_000;
/// Default retry backoff after a transient load failure.
pub const TRANSIENT_BACKOFF_MS: u64 = 2_000;
/// Minimum cooldown between L0a device allocator cache releases without a state change.
pub const DEVICE_CACHE_RECLAIM_COOLDOWN_MS: u64 = 1_000;
/// Observation window before fast-failing an unsolvable pure OS memory shortfall.
pub const OS_UNSOLVABLE_SETTLE_MS: u64 = 5_000;
/// Bounded wall-clock yield lease after a cross-model spill starts loading a target model.
pub const CROSS_MODEL_YIELD_LEASE_MS: u64 = 3_000;
/// Minimum interval between consecutive same-model pressure spills while active lanes run.
pub const SAME_MODEL_SPILL_COOLDOWN_MS: u64 = 2_000;
/// Wait time after which a blocked same-model waiter bypasses cooldown to avoid timeout.
pub const SAME_MODEL_SPILL_FORCE_WAIT_MS: u64 = 5_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadedTier {
    Full,
    DegradedL1,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SlotState {
    Cold,
    Loading {
        generation: u64,
        op_id: u64,
        started_at_ms: u64,
        progress_pct: u8,
        orphan_grace_until_ms: Option<u64>,
        reserved_wired: u64,
        reserved_peak: u64,
        from_manual_load: bool,
    },
    Loaded {
        generation: u64,
        tier: LoadedTier,
        draining_for_evict: bool,
        loaded_at_ms: u64,
        measured_load_ms: u64,
        resident_wired: u64,
        resident_peak: u64,
        measurement: MeasurementKind,
    },
    Evicting {
        generation: u64,
        op_id: u64,
        target_model: Option<String>,
        barrier_error: Option<String>,
        retrying: bool,
        releasing_wired: u64,
        releasing_peak: u64,
    },
    FailedTransient {
        failed_at_ms: u64,
        retry_after_ms: u64,
        reason: String,
    },
    FailedPermanent {
        weights_digest: String,
        reason: String,
    },
}

impl SlotState {
    pub fn state_name(&self) -> &'static str {
        match self {
            Self::Cold => "cold",
            Self::Loading { .. } => "loading",
            Self::Loaded {
                draining_for_evict: true,
                ..
            } => "draining",
            Self::Loaded { .. } => "loaded",
            Self::Evicting { barrier_error: Some(_), .. } => "unload_failed",
            Self::Evicting { .. } => "evicting",
            Self::FailedTransient { .. } => "failed_transient",
            Self::FailedPermanent { .. } => "failed_permanent",
        }
    }

    pub fn residency_tier_name(&self) -> &'static str {
        match self {
            Self::Loaded {
                tier: LoadedTier::Full,
                ..
            } => "l0_full",
            Self::Loaded {
                tier: LoadedTier::DegradedL1,
                ..
            } => "l1_degraded",
            Self::Loading { .. } => "loading",
            Self::Evicting { barrier_error: Some(_), .. } => "unload_failed",
            Self::Evicting { .. } => "evicting",
            Self::Cold | Self::FailedTransient { .. } | Self::FailedPermanent { .. } => "cold",
        }
    }
}

#[derive(Clone, Debug)]
pub struct ModelSlot {
    pub spec: Arc<ModelSpec>,
    pub effective_residency: ResidencyMode,
    pub generation: u64,
    pub state: SlotState,
    pub active_lanes: usize,
    pub admitted_inflight: usize,
    /// Original enqueue timestamps of paused lanes currently spilled to disk, keyed by stable suspended id.
    pub suspended_origins: BTreeMap<u64, u64>,
    /// Lane memory required to resume each currently spilled lane, keyed by stable suspended id.
    suspended_memories: BTreeMap<u64, Memory>,
    pub last_used_ms: u64,
    pub last_used_unix_ms: u64,
    pub load_count: u64,
    pub evict_count: u64,
    pub served_since_load: u64,
    pub manual_unload_drain: bool,
    pub manual_load_pending: bool,
    pub pending_l1_op: Option<u64>,
    pub live_l1_bytes: u64,
    pub live_vision_bytes: u64,
    /// What blocked this model's queue for memory in the latest scheduling round, if
    /// memory blocked it.
    pub blocked_shortfall: Option<Shortfall>,
    /// Head ticket that remained unsatisfiable after exhausting same-model spill victims.
    /// Cleared whenever any budget is released or the queue head changes.
    pub last_unsatisfied_spill_ticket: Option<u64>,
    /// Head ticket that remained unsatisfiable after exhausting cross-model spill victims.
    /// Cleared whenever net budget is freed or the queue head changes.
    pub last_unsatisfied_cross_spill_ticket: Option<u64>,
    /// Monotonic timestamp (`now_ms`) of the latest successful same-model pressure spill.
    pub last_same_model_spill_ms: Option<u64>,
}

impl ModelSlot {
    fn new(spec: Arc<ModelSpec>, budget: &DualGateBudget) -> Self {
        let effective_residency = spec.effective_residency_mode(budget);
        Self {
            spec,
            effective_residency,
            generation: 0,
            state: SlotState::Cold,
            active_lanes: 0,
            admitted_inflight: 0,
            suspended_origins: BTreeMap::new(),
            suspended_memories: BTreeMap::new(),
            last_used_ms: 0,
            last_used_unix_ms: 0,
            load_count: 0,
            evict_count: 0,
            served_since_load: 0,
            manual_unload_drain: false,
            manual_load_pending: false,
            pending_l1_op: None,
            live_l1_bytes: 0,
            live_vision_bytes: 0,
            blocked_shortfall: None,
            last_unsatisfied_spill_ticket: None,
            last_unsatisfied_cross_spill_ticket: None,
            last_same_model_spill_ms: None,
        }
    }

    pub fn is_idle(&self) -> bool {
        self.active_lanes == 0 && self.admitted_inflight == 0 && self.suspended_origins.is_empty()
    }

    pub fn suspended_lanes(&self) -> usize {
        self.suspended_origins.len()
    }

    pub fn oldest_suspended_ms(&self) -> Option<u64> {
        self.suspended_origins.values().copied().min()
    }

    /// Oldest suspended lane's `(origin_ms, memory)` waiting to resume on this slot.
    fn oldest_suspended_need(&self) -> Option<(u64, Memory)> {
        self.suspended_origins
            .iter()
            .min_by_key(|&(&id, &origin_ms)| (origin_ms, id))
            .and_then(|(id, &origin_ms)| {
                self.suspended_memories
                    .get(id)
                    .copied()
                    .map(|mem| (origin_ms, mem))
            })
    }

    /// Whether the slot can take over a checkpoint that changed on disk: no device state
    /// depends on the old one, or only an idle staged device that reloads per request.
    pub(crate) fn checkpoint_refreshable(&self) -> bool {
        match self.state {
            SlotState::Cold | SlotState::FailedPermanent { .. } | SlotState::FailedTransient { .. } => true,
            SlotState::Loaded { draining_for_evict: false, .. } => {
                self.effective_residency == ResidencyMode::StagedStreaming && self.is_idle()
            }
            _ => false,
        }
    }

    pub fn reserved_memory(&self) -> Memory {
        match self.state {
            SlotState::Loading {
                reserved_wired,
                reserved_peak,
                ..
            } => Memory {
                wired: reserved_wired,
                peak: reserved_peak,
            },
            SlotState::Loaded {
                resident_wired,
                resident_peak,
                ..
            } => Memory {
                wired: resident_wired,
                peak: resident_peak,
            },
            SlotState::Evicting {
                releasing_wired,
                releasing_peak,
                ..
            } => Memory {
                wired: releasing_wired,
                peak: releasing_peak,
            },
            _ => Memory::default(),
        }
    }
}

/// Adaptive minimum residency floor: `clamp(max(5s, 2 * measured_load_ms), 5s, 30s)`.
pub fn effective_min_residency_ms(spec: &ModelSpec, measured_load_ms: u64) -> u64 {
    if let Some(override_ms) = spec.min_residency_override_ms {
        return override_ms;
    }
    measured_load_ms.saturating_mul(2).clamp(5_000, 30_000)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QueueRequest {
    pub model_id: String,
    pub lane_memory: Memory,
    pub payload_bytes: usize,
    pub enqueued_at_ms: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QueueEntry {
    pub ticket_id: u64,
    pub model_id: String,
    pub lane_memory: Memory,
    vision_bytes: u64,
    pub payload_bytes: usize,
    pub enqueued_at_ms: u64,
    pub aging_at_ms: u64,
    pub queue_wait_timeout_ms: u64,
    pub load_timeout_ms: u64,
}

/// Atomic residency + lane memory grant issued by the single-writer state machine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdmittedGrant {
    pub ticket_id: u64,
    pub grant_id: u64,
    pub model_id: String,
    pub generation: u64,
    pub lane_memory: Memory,
}

/// Side-effect commands emitted by the pure synchronous state machine for the
/// device thread or mock harness to execute.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Action {
    Admit(AdmittedGrant),
    Reject {
        ticket_id: u64,
        code: &'static str,
        message: String,
        retryable: bool,
        retry_after_seconds: Option<u64>,
        stage: FaultStage,
    },
    StartLoad {
        model_id: String,
        generation: u64,
        op_id: u64,
        target_wired: u64,
        target_peak: u64,
    },
    AbortLoad {
        model_id: String,
        generation: u64,
        op_id: u64,
    },
    EvictL1 {
        model_id: String,
        generation: u64,
        op_id: u64,
        preserve_vision: bool,
    },
    EvictL2 {
        model_id: String,
        generation: u64,
        op_id: u64,
        target_model: Option<String>,
    },
    TightenStallLimit {
        model_id: String,
        stall_limit_ms: u64,
    },
    RestoreStallLimit {
        model_id: String,
        stall_limit_ms: u64,
    },
}

#[derive(Clone, Debug)]
pub struct AdmissionConfig {
    pub budget: DualGateBudget,
    pub max_queued: usize,
    pub max_queue_bytes: usize,
    pub max_stall_ms: u64,
    pub native_working_set_bytes: Option<u64>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AdmissionStats {
    pub active_lanes: usize,
    pub queued_requests: usize,
    pub queued_bytes: usize,
    pub reserved_model_wired: u64,
    pub reserved_model_peak: u64,
    pub reserved_lane_wired: u64,
    pub reserved_lane_peak: u64,
    pub stale_acks_dropped: u64,
    pub passive_evictions: u64,
    /// OS available bytes of the latest sample the engine saw.
    pub os_available_bytes: u64,
    /// What memory blocks in the latest scheduling round, if anything.
    pub last_shortfall: Option<Shortfall>,
}

/// Bytes an admission lacked against each gate, with the OS available bytes it saw.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Shortfall {
    pub wired: u64,
    pub peak: u64,
    pub os: u64,
    pub os_available: u64,
}

impl std::fmt::Display for Shortfall {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        const MIB: u64 = 1 << 20;
        write!(
            f,
            "short wired {} MiB, peak {} MiB, os {} MiB with {} MiB available",
            self.wired.div_ceil(MIB),
            self.peak.div_ceil(MIB),
            self.os.div_ceil(MIB),
            self.os_available / MIB
        )
    }
}

/// Host memory the engine frees when only the OS reserve blocks it, cheapest first: the
/// device allocator's idle buffers, then in-memory snapshots.
pub trait HostMemory: Send {
    /// Release the device allocator's idle buffers and return a new sample of the OS
    /// available bytes, or `None` when there is no device cache to release.
    fn release_device_cache(&mut self) -> Option<u64>;
    /// Free in-memory snapshots toward `need` bytes and return `(freed_bytes, live_os_sample)`.
    fn reclaim_snapshots(&mut self, need: u64) -> (u64, Option<u64>);
    /// Free every in-memory snapshot and return `(freed_bytes, live_os_sample)`.
    fn clear_snapshots(&mut self) -> (u64, Option<u64>);
    /// Stop or resume capturing new in-memory snapshots.
    fn pause_snapshots(&mut self, paused: bool);
}

/// The process-wide in-memory snapshot stores, without a device cache.
pub struct Snapshots;

impl HostMemory for Snapshots {
    fn release_device_cache(&mut self) -> Option<u64> {
        None
    }

    fn reclaim_snapshots(&mut self, need: u64) -> (u64, Option<u64>) {
        (vesperforge::context_store::memory::reclaim_all(need), None)
    }

    fn clear_snapshots(&mut self) -> (u64, Option<u64>) {
        (vesperforge::context_store::memory::clear_all(), None)
    }

    fn pause_snapshots(&mut self, paused: bool) {
        vesperforge::context_store::memory::set_paused_all(paused);
    }
}

/// The request envelope check and its inputs. The engine checks with its own state. The
/// coordinator publishes a copy after each change, so a plan can check without the device thread.
#[derive(Clone, Debug)]
pub(crate) struct RequestEnvelopes {
    pub(crate) budget: DualGateBudget,
    native_working_set_bytes: Option<u64>,
    models: BTreeMap<String, ModelEnvelope>,
}

#[derive(Clone, Debug)]
pub(crate) struct ModelEnvelope {
    pub(crate) spec: Arc<ModelSpec>,
    residency: ResidencyMode,
    load: Memory,
    /// Why this checkpoint can never load under the budget.
    rejected: Option<String>,
    refreshable: bool,
}

impl ModelEnvelope {
    pub(crate) fn staged(&self) -> bool {
        self.residency == ResidencyMode::StagedStreaming
    }
}

pub(crate) struct EnvelopeDenied {
    pub(crate) fault: Fault,
    /// The checkpoint can never load under the budget, whatever the request.
    permanent: bool,
}

impl From<Fault> for EnvelopeDenied {
    fn from(fault: Fault) -> Self {
        Self { fault, permanent: false }
    }
}

impl RequestEnvelopes {
    pub(crate) fn get(&self, model_id: &str) -> Option<&ModelEnvelope> {
        self.models.get(model_id)
    }

    /// Take over a checkpoint that changed on disk in this copy only. Returns whether it changed.
    pub(crate) fn refresh_from_disk(&mut self, registry: &ModelRegistry, model_id: &str) -> Result<bool> {
        let Some(model) = self.models.get_mut(model_id).filter(|model| model.refreshable) else {
            return Ok(false);
        };
        let Some(spec) = registry.inspect_checkpoint_change(&model.spec)? else {
            return Ok(false);
        };
        let residency = spec.effective_residency_mode(&self.budget);
        let same_weights = spec.weights_digest == model.spec.weights_digest;
        *model = ModelEnvelope {
            residency,
            // Calibration and a permanent rejection belong to one weights digest.
            load: match residency {
                ResidencyMode::StagedStreaming => Memory::default(),
                _ if same_weights => model.load.max(spec.load_peak_memory()),
                _ => spec.load_peak_memory(),
            },
            rejected: model.rejected.take().filter(|_| same_weights),
            refreshable: true,
            spec: Arc::new(spec),
        };
        Ok(true)
    }

    pub(crate) fn check(&self, model_id: &str, lane_memory: Memory) -> std::result::Result<(), EnvelopeDenied> {
        let Some(model) = self.models.get(model_id) else {
            return Err(Fault::new(
                "model_not_found",
                format!("Model `{model_id}` is not configured"),
            ).into());
        };
        let spec = &model.spec;
        if !spec.estimate_available {
            return Err(Fault::new(
                "estimate_unavailable",
                format!("Memory estimate is unavailable for model `{model_id}`"),
            ).into());
        }
        let too_large = |message| EnvelopeDenied {
            fault: Fault::new("model_too_large", message),
            permanent: true,
        };
        if let Some(reason) = &model.rejected {
            return Err(too_large(reason.clone()));
        }
        let cap_wired = self.budget.metal_cap_bytes;
        let cap_peak = self.budget.policy_cap_bytes;
        let staged = model.staged();
        // 1. Model lower bound or cold load envelope alone exceeds hardware or policy cap:
        //    negative-cache per digest so Cold models never hang until queue_timeout.
        let (min, floor) = if staged {
            let run = spec.image_lane_memory_for_budget_with_working_set(
                ResidencyMode::StagedStreaming,
                Some(&self.budget),
                self.native_working_set_bytes,
            );
            (run, run)
        } else {
            (spec.min_memory(), spec.min_memory().max(model.load))
        };
        if floor.wired > cap_wired || floor.peak > cap_peak {
            return Err(too_large(format!(
                "Model `{model_id}` load footprint exceeds configured memory budget"
            )));
        }
        // Check static pinned floor so an unusable staged model cannot report loadable.
        let mut pinned_wired = 0u64;
        let mut pinned_peak = 0u64;
        let mut pinned_ids = Vec::new();
        for (id, other) in &self.models {
            if id != model_id && other.spec.pinned && !other.staged() {
                pinned_wired = pinned_wired.saturating_add(other.spec.min_wired_bytes);
                pinned_peak = pinned_peak.saturating_add(other.spec.min_peak_bytes);
                pinned_ids.push(id.as_str());
            }
        }
        if staged
            && (pinned_wired.saturating_add(floor.wired) > cap_wired
                || pinned_peak.saturating_add(floor.peak) > cap_peak)
        {
            return Err(too_large(format!(
                "Model `{model_id}` staged footprint cannot fit alongside pinned models: {}",
                pinned_ids.join(", ")
            )));
        }
        // 2. Request lane increment makes `min_model + req_lane > cap`: reject only this request
        //    without poisoning the model slot or evicting any resident model.
        let combined = if staged {
            min.max(lane_memory)
        } else {
            Memory {
                wired: min.wired.saturating_add(lane_memory.wired),
                peak: min.peak.saturating_add(lane_memory.peak),
            }
        };
        if combined.wired > cap_wired || combined.peak > cap_peak {
            return Err(Fault::new(
                "request_too_large_for_model",
                format!(
                    "Request context for `{model_id}` exceeds remaining budget above model minimum"
                ),
            ).into());
        }
        // 3. Pinned models reserve a non-evictable floor.
        if pinned_wired.saturating_add(combined.wired) > cap_wired
            || pinned_peak.saturating_add(combined.peak) > cap_peak
        {
            return Err(Fault::new(
                "pinned_budget_exceeded",
                format!(
                    "Request for `{model_id}` cannot fit alongside pinned models: {}",
                    pinned_ids.join(", ")
                ),
            ).into());
        }
        Ok(())
    }
}

struct ActiveGrant {
    model_id: String,
    generation: u64,
    memory: Memory,
    vision_bytes: u64,
    may_load_vision: bool,
    active_on_device: bool,
    enqueued_at_ms: u64,
}

/// Bounded intermediate frame pool for `gen -> upscale` handoff without holding
/// two models simultaneously on the GPU.
#[derive(Clone, Debug)]
pub struct HandoffPool {
    max_bytes: usize,
    used_bytes: usize,
    frames: BTreeMap<u64, usize>,
}

impl HandoffPool {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            used_bytes: 0,
            frames: BTreeMap::new(),
        }
    }

    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    pub fn reserved_bytes(&self, job_id: u64) -> usize {
        self.frames.get(&job_id).copied().unwrap_or(0)
    }

    pub fn try_acquire(&mut self, job_id: u64, bytes: usize) -> Result<()> {
        if bytes > self.max_bytes {
            return Err(Fault::new(
                "request_too_large",
                "The handoff frame exceeds handoff_max_bytes",
            ));
        }
        if self.used_bytes.saturating_add(bytes) > self.max_bytes {
            return Err(Fault::new(
                "queue_full",
                "The image handoff buffer pool is full",
            ));
        }
        if let Some(prev) = self.frames.insert(job_id, bytes) {
            self.used_bytes = self.used_bytes.saturating_sub(prev);
        }
        self.used_bytes = self.used_bytes.saturating_add(bytes);
        Ok(())
    }

    pub fn release(&mut self, job_id: u64) -> usize {
        if let Some(bytes) = self.frames.remove(&job_id) {
            self.used_bytes = self.used_bytes.saturating_sub(bytes);
            bytes
        } else {
            0
        }
    }

    pub fn shrink(&mut self, job_id: u64, actual_bytes: usize) -> usize {
        let Some(prev) = self.frames.get_mut(&job_id) else {
            return 0;
        };
        if actual_bytes >= *prev {
            return 0;
        }
        let freed = *prev - actual_bytes;
        *prev = actual_bytes;
        self.used_bytes = self.used_bytes.saturating_sub(freed);
        freed
    }
}

/// Single-writer synchronous admission and lifecycle engine.
/// XNU memory pressure level of a critical shortage (`kVMPressureCritical`).
const CRITICAL_PRESSURE: u64 = 4;

#[derive(Clone, Copy, Debug)]
struct OsBudget {
    available: u64,
    committed: u64,
}

impl OsBudget {
    fn new(raw_available: u64) -> Self {
        Self {
            available: raw_available,
            committed: 0,
        }
    }

    fn commit(&mut self, bytes: u64) {
        self.committed = self.committed.saturating_add(bytes);
        self.available = self.available.saturating_sub(bytes);
    }

    fn apply_raw_sample(&mut self, raw_sample: u64) {
        self.available = raw_sample.saturating_sub(self.committed);
    }

    fn add_logical(&mut self, freed: u64) {
        self.available = self.available.saturating_add(freed);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OsUnsolvableWatch {
    head_ticket_id: u64,
    started_at_ms: u64,
    best_os_shortfall: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct CrossModelYield {
    target_model: String,
    until_ms: u64,
}

pub struct AdmissionEngine {
    config: AdmissionConfig,
    registry: ModelRegistry,
    slots: BTreeMap<String, ModelSlot>,
    queues: BTreeMap<String, VecDeque<QueueEntry>>,
    grants: BTreeMap<u64, ActiveGrant>,
    next_ticket_id: u64,
    next_grant_id: u64,
    next_op_id: u64,
    queued_count: usize,
    queued_bytes: usize,
    reserved_lane_wired: u64,
    reserved_lane_peak: u64,
    external_lanes: usize,
    external_wired: u64,
    external_peak: u64,
    directed_target: Option<String>,
    cross_model_yield: Option<CrossModelYield>,
    resume_priority_for: Option<(String, u64)>,
    stale_acks_dropped: u64,
    passive_evictions: u64,
    host: Box<dyn HostMemory>,
    os_available_bytes: u64,
    last_shortfall: Option<Shortfall>,
    last_device_cache_reclaim_ms: Option<u64>,
    snapshots_paused: bool,
    last_pressure_level: u64,
    os_deficit_active: bool,
    os_unsolvable_watch: BTreeMap<String, OsUnsolvableWatch>,
}

impl Drop for AdmissionEngine {
    fn drop(&mut self) {
        if self.snapshots_paused {
            self.snapshots_paused = false;
            self.host.pause_snapshots(false);
        }
    }
}

impl AdmissionEngine {
    pub fn new(config: AdmissionConfig, registry: ModelRegistry) -> Result<Self> {
        registry.validate_static_budgets(&config.budget)?;
        let mut slots = BTreeMap::new();
        for spec in registry.specs() {
            slots.insert(spec.id.clone(), ModelSlot::new(spec.clone(), &config.budget));
        }
        Ok(Self {
            config,
            registry,
            slots,
            queues: BTreeMap::new(),
            grants: BTreeMap::new(),
            next_ticket_id: 0,
            next_grant_id: 0,
            next_op_id: 0,
            queued_count: 0,
            queued_bytes: 0,
            reserved_lane_wired: 0,
            reserved_lane_peak: 0,
            external_lanes: 0,
            external_wired: 0,
            external_peak: 0,
            directed_target: None,
            cross_model_yield: None,
            resume_priority_for: None,
            stale_acks_dropped: 0,
            passive_evictions: 0,
            host: Box::new(Snapshots),
            os_available_bytes: 0,
            last_shortfall: None,
            last_device_cache_reclaim_ms: None,
            snapshots_paused: false,
            last_pressure_level: 0,
            os_deficit_active: false,
            os_unsolvable_watch: BTreeMap::new(),
        })
    }

    /// Free host memory through `host` instead of the snapshot stores alone.
    pub fn set_host_memory(&mut self, host: Box<dyn HostMemory>) {
        if self.snapshots_paused {
            self.snapshots_paused = false;
            self.host.pause_snapshots(false);
        }
        self.host = host;
        self.last_device_cache_reclaim_ms = None;
    }

    pub fn registry(&self) -> &ModelRegistry {
        &self.registry
    }

    pub fn registry_mut(&mut self) -> &mut ModelRegistry {
        &mut self.registry
    }

    pub fn budget(&self) -> DualGateBudget {
        self.config.budget
    }

    /// Synchronize concurrent non-multi-model work leases (image / upscale) so
    /// admission enforces `max_active_lanes` and memory caps bidirectionally.
    pub fn set_external_usage(&mut self, lanes: usize, wired: u64, peak: u64) {
        if lanes < self.external_lanes {
            self.last_device_cache_reclaim_ms = None;
        }
        self.external_lanes = lanes;
        self.external_wired = wired;
        self.external_peak = peak;
    }

    /// Account for streamable table bytes evicted inline by a resident `TextBatch`.
    pub fn record_internal_l1_eviction(&mut self, model_id: &str, freed_bytes: u64) {
        self.record_internal_l1_eviction_with_host_cache(model_id, freed_bytes, 0);
    }

    /// Account for streamable table bytes evicted inline by a resident `TextBatch` together with
    /// any host-side hot cache activated by switching to disk-streamed tables.
    pub fn record_internal_l1_eviction_with_host_cache(
        &mut self,
        model_id: &str,
        freed_bytes: u64,
        added_host_cache_bytes: u64,
    ) {
        if freed_bytes == 0 && added_host_cache_bytes == 0 {
            return;
        }
        if let Some(slot) = self.slots.get_mut(model_id)
            && let SlotState::Loaded {
                tier,
                resident_wired,
                resident_peak,
                ..
            } = &mut slot.state
        {
            if freed_bytes > 0 {
                *tier = LoadedTier::DegradedL1;
            }
            *resident_wired = resident_wired.saturating_sub(freed_bytes);
            *resident_peak = resident_peak
                .saturating_sub(freed_bytes)
                .saturating_add(added_host_cache_bytes);
        }
        if freed_bytes > 0 {
            for slot in self.slots.values_mut() {
                slot.last_unsatisfied_spill_ticket = None;
                slot.last_unsatisfied_cross_spill_ticket = None;
            }
        }
    }

    /// Remaining headroom for non-blocking `MossCondCache` growth under both gates and OS reserve.
    pub fn available_l1_headroom(&self, os_available_bytes: u64) -> u64 {
        let (model_wired, model_peak) = self.total_model_memory();
        let used_w = model_wired
            .saturating_add(self.reserved_lane_wired)
            .saturating_add(self.external_wired);
        let used_p = model_peak
            .saturating_add(self.reserved_lane_peak)
            .saturating_add(self.external_peak);
        let metal_head = self.config.budget.metal_cap_bytes.saturating_sub(used_w);
        let policy_head = self.config.budget.policy_cap_bytes.saturating_sub(used_p);
        let os_head = os_available_bytes.saturating_sub(self.config.budget.os_reserve_bytes);
        metal_head.min(policy_head).min(os_head)
    }

    /// Synchronize live L1 conditioning cache residency for a loaded image model.
    pub fn sync_l1_cache_bytes(&mut self, model_id: &str, l1_bytes: u64) {
        self.sync_live_bytes(model_id, l1_bytes, |slot| &mut slot.live_l1_bytes);
    }

    pub fn sync_vision_bytes(&mut self, model_id: &str, vision_bytes: u64) {
        self.sync_live_bytes(model_id, vision_bytes, |slot| &mut slot.live_vision_bytes);
    }

    fn sync_live_bytes(&mut self, model_id: &str, bytes: u64, field: fn(&mut ModelSlot) -> &mut u64) {
        let Some(slot) = self.slots.get_mut(model_id) else {
            return;
        };
        let previous = *field(slot);
        if let SlotState::Loaded {
            resident_wired,
            resident_peak,
            ..
        } = &mut slot.state
        {
            if bytes >= previous {
                let delta = bytes - previous;
                *resident_wired = resident_wired.saturating_add(delta);
                *resident_peak = resident_peak.saturating_add(delta);
            } else {
                let delta = previous - bytes;
                *resident_wired = resident_wired.saturating_sub(delta);
                *resident_peak = resident_peak.saturating_sub(delta);
            }
            *field(slot) = bytes;
        }
    }

    /// Validate that a model's envelope and request lane increment can fit in the budget.
    pub fn validate_envelope(&mut self, model_id: &str, lane_memory: Memory) -> Result<()> {
        self.validate_request_envelope(model_id, self.request_lane_memory(model_id, lane_memory))
    }

    fn request_lane_memory(&self, model_id: &str, requested: Memory) -> Memory {
        self.slots.get(model_id).map_or(requested, |slot| slot.spec.request_lane_memory(requested))
    }

    pub fn slot(&self, model_id: &str) -> Option<&ModelSlot> {
        self.slots.get(model_id)
    }

    pub fn stats(&self) -> AdmissionStats {
        let (model_wired, model_peak) = self.total_model_memory();
        AdmissionStats {
            active_lanes: self.grants.len(),
            queued_requests: self.queued_count,
            queued_bytes: self.queued_bytes,
            reserved_model_wired: model_wired,
            reserved_model_peak: model_peak,
            reserved_lane_wired: self.reserved_lane_wired,
            reserved_lane_peak: self.reserved_lane_peak,
            stale_acks_dropped: self.stale_acks_dropped,
            passive_evictions: self.passive_evictions,
            os_available_bytes: self.os_available_bytes,
            last_shortfall: self.last_shortfall,
        }
    }

    pub fn snapshots(&self) -> Vec<ModelSnapshot> {
        self.slots
            .values()
            .map(|slot| {
                let (resident_wired, resident_peak, draining, measurement, load_progress_pct) =
                    match slot.state {
                        SlotState::Loaded {
                            resident_wired,
                            resident_peak,
                            draining_for_evict,
                            measurement,
                            ..
                        } => (resident_wired, resident_peak, draining_for_evict, measurement, None),
                        SlotState::Loading {
                            reserved_wired,
                            reserved_peak,
                            progress_pct,
                            ..
                        } => (
                            reserved_wired,
                            reserved_peak,
                            false,
                            MeasurementKind::Estimated,
                            Some(progress_pct),
                        ),
                        SlotState::Evicting {
                            releasing_wired,
                            releasing_peak,
                            ..
                        } => (
                            releasing_wired,
                            releasing_peak,
                            true,
                            MeasurementKind::Measured,
                            None,
                        ),
                        _ => (0, 0, false, MeasurementKind::Estimated, None),
                    };
                let residency_tier = if slot.effective_residency == ResidencyMode::StagedStreaming
                    && matches!(slot.state, SlotState::Loaded { .. })
                {
                    "staged".to_owned()
                } else {
                    slot.state.residency_tier_name().to_owned()
                };
                let estimated_wired = if slot.effective_residency == ResidencyMode::StagedStreaming {
                    slot.spec
                        .image_lane_memory_for_budget_with_working_set(
                            ResidencyMode::StagedStreaming,
                            Some(&self.config.budget),
                            self.config.native_working_set_bytes,
                        )
                        .wired
                } else {
                    slot.spec
                        .min_wired_bytes
                        .max(self.load_envelope(&slot.spec).wired)
                };
                ModelSnapshot {
                    id: slot.spec.id.clone(),
                    kind: slot.spec.kind,
                    family: slot.spec.family.clone(),
                    state: slot.state.state_name().to_owned(),
                    residency_tier,
                    pinned: slot.spec.pinned,
                    draining_for_evict: draining,
                    resident_wired_bytes: resident_wired,
                    resident_peak_bytes: resident_peak,
                    estimated_wired_bytes: Some(estimated_wired),
                    measurement,
                    active_lanes: slot.active_lanes + slot.admitted_inflight,
                    queued_requests: self.queues.get(&slot.spec.id).map_or(0, VecDeque::len),
                    generation: slot.generation,
                    last_used_unix_ms: slot.last_used_unix_ms,
                    load_count: slot.load_count,
                    evict_count: slot.evict_count,
                    weights_digest: slot.spec.weights_digest.clone(),
                    max_position_embeddings: slot.spec.max_position_embeddings,
                    load_progress_pct,
                }
            })
            .collect()
    }

    /// Replace a model spec, charge its queued requests by it and report whether to drop its idle
    /// staged device.
    pub fn update_spec(&mut self, spec: Arc<ModelSpec>) -> bool {
        let mut drop_staged_device = false;
        if let Some(slot) = self.slots.get_mut(&spec.id) {
            drop_staged_device = slot.effective_residency == ResidencyMode::StagedStreaming
                && slot.is_idle()
                && matches!(slot.state, SlotState::Loaded { draining_for_evict: false, .. });
            let retry_failed = matches!(&slot.state, SlotState::FailedPermanent { weights_digest, .. }
                if weights_digest != &spec.weights_digest);
            if drop_staged_device || retry_failed {
                slot.state = SlotState::Cold;
            }
            slot.effective_residency = spec.effective_residency_mode(&self.config.budget);
            slot.spec = spec.clone();
        }
        for entry in self.queues.get_mut(&spec.id).into_iter().flatten() {
            entry.lane_memory = spec.request_lane_memory(entry.lane_memory);
        }
        self.registry.insert_or_replace((*spec).clone());
        drop_staged_device
    }

    /// Seed an already-loaded model at startup (used by single-model or preloaded harnesses).
    pub fn mark_preloaded(
        &mut self,
        model_id: &str,
        resident_wired: u64,
        resident_peak: u64,
        measured_load_ms: u64,
        now_ms: u64,
        unix_ms: u64,
    ) -> Result<u64> {
        let Some(slot) = self.slots.get_mut(model_id) else {
            return Err(Fault::new(
                "model_not_found",
                format!("Model `{model_id}` is not configured"),
            ));
        };
        slot.generation += 1;
        slot.load_count += 1;
        slot.served_since_load = 0;
        slot.last_used_ms = now_ms;
        slot.last_used_unix_ms = unix_ms;
        slot.state = SlotState::Loaded {
            generation: slot.generation,
            tier: LoadedTier::Full,
            draining_for_evict: false,
            loaded_at_ms: now_ms,
            measured_load_ms,
            resident_wired,
            resident_peak,
            measurement: MeasurementKind::Measured,
        };
        Ok(slot.generation)
    }

    /// Static fast-fail check before queuing or evicting any warm model.
    fn validate_request_envelope(&mut self, model_id: &str, lane_memory: Memory) -> Result<()> {
        self.request_envelopes().check(model_id, lane_memory).map_err(|denied| {
            if denied.permanent
                && let Some(slot) = self.slots.get_mut(model_id)
            {
                slot.state = SlotState::FailedPermanent {
                    weights_digest: slot.spec.weights_digest.clone(),
                    reason: denied.fault.message.clone(),
                };
            }
            denied.fault
        })
    }

    /// Copy what the request envelope check reads, so a caller can run it off the device thread.
    pub(crate) fn request_envelopes(&self) -> RequestEnvelopes {
        let models = self.slots.iter().map(|(id, slot)| {
            let rejected = match &slot.state {
                SlotState::FailedPermanent { weights_digest, reason }
                    if weights_digest == &slot.spec.weights_digest => Some(reason.clone()),
                _ => None,
            };
            (id.clone(), ModelEnvelope {
                spec: slot.spec.clone(),
                residency: slot.effective_residency,
                load: self.load_envelope(&slot.spec),
                rejected,
                refreshable: slot.checkpoint_refreshable(),
            })
        }).collect();
        RequestEnvelopes {
            budget: self.config.budget,
            native_working_set_bytes: self.config.native_working_set_bytes,
            models,
        }
    }

    /// Enqueue a request after Phase A preparation has completed and released its permit.
    /// Returns `(ticket_id, immediate_actions)`.
    pub fn enqueue(
        &mut self,
        request: QueueRequest,
        now_ms: u64,
        os_available_bytes: u64,
    ) -> Result<(u64, Vec<Action>)> {
        let aging = request.enqueued_at_ms;
        self.enqueue_with_aging(request, aging, now_ms, os_available_bytes)
    }

    /// Enqueue a request while preserving an earlier aging timestamp (used by `gen -> upscale`
    /// stage 2 so it inherits stage 1's anti-starvation priority without shrinking its own timeout).
    pub fn enqueue_with_aging(
        &mut self,
        request: QueueRequest,
        aging_at_ms: u64,
        now_ms: u64,
        os_available_bytes: u64,
    ) -> Result<(u64, Vec<Action>)> {
        self.enqueue_with_vision(request, 0, aging_at_ms, now_ms, os_available_bytes)
    }

    pub(crate) fn enqueue_with_vision(
        &mut self,
        request: QueueRequest,
        vision_bytes: u64,
        aging_at_ms: u64,
        now_ms: u64,
        mut os_available_bytes: u64,
    ) -> Result<(u64, Vec<Action>)> {
        let lane_memory = self.request_lane_memory(&request.model_id, request.lane_memory);
        self.validate_request_envelope(&request.model_id, Self::with_vision_memory(lane_memory, vision_bytes))?;
        if self.queued_count >= self.config.max_queued
            || self.queued_bytes.saturating_add(request.payload_bytes) > self.config.max_queue_bytes
        {
            return Err(Fault::new(
                "queue_full",
                "The admission queue item or byte limit has been reached",
            ));
        }
        let spec = self.slots[&request.model_id].spec.clone();
        self.next_ticket_id += 1;
        let ticket_id = self.next_ticket_id;
        let entry = QueueEntry {
            ticket_id,
            model_id: request.model_id.clone(),
            lane_memory,
            vision_bytes,
            payload_bytes: request.payload_bytes,
            enqueued_at_ms: request.enqueued_at_ms,
            aging_at_ms,
            queue_wait_timeout_ms: spec.queue_wait_timeout_ms,
            load_timeout_ms: spec.load_timeout_ms,
        };
        self.queues
            .entry(request.model_id.clone())
            .or_default()
            .push_back(entry);
        self.queued_count += 1;
        self.queued_bytes = self.queued_bytes.saturating_add(request.payload_bytes);

        // If the model was in orphan grace (>50% progress), a new arrival cancels the abort.
        if let Some(slot) = self.slots.get_mut(&request.model_id)
            && let SlotState::Loading {
                orphan_grace_until_ms,
                ..
            } = &mut slot.state
        {
            *orphan_grace_until_ms = None;
        }

        let mut actions = Vec::new();
        self.schedule(now_ms, &mut os_available_bytes, &mut actions);
        Ok((ticket_id, actions))
    }

    /// Cancel a queued ticket before it is admitted. Releases queue bytes immediately and
    /// triggers orphan abort or 10s grace when the last waiter for a loading model leaves.
    pub fn cancel_ticket(
        &mut self,
        ticket_id: u64,
        now_ms: u64,
        mut os_available_bytes: u64,
    ) -> Vec<Action> {
        let mut removed_model = None;
        for (model_id, queue) in &mut self.queues {
            if let Some(pos) = queue.iter().position(|entry| entry.ticket_id == ticket_id) {
                let entry = queue.remove(pos).unwrap();
                self.queued_count -= 1;
                self.queued_bytes = self.queued_bytes.saturating_sub(entry.payload_bytes);
                removed_model = Some(model_id.clone());
                break;
            }
        }
        let mut actions = Vec::new();
        if let Some(model_id) = removed_model {
            if self.queues.get(&model_id).is_none_or(VecDeque::is_empty) {
                self.os_unsolvable_watch.remove(&model_id);
            }
            self.check_orphan_load(&model_id, now_ms, &mut actions);
            self.refresh_cross_model_yield(now_ms);
            self.schedule(now_ms, &mut os_available_bytes, &mut actions);
        }
        actions
    }

    fn check_orphan_load(&mut self, model_id: &str, now_ms: u64, actions: &mut Vec<Action>) {
        let has_waiters = self.queues.get(model_id).is_some_and(|q| !q.is_empty());
        if has_waiters {
            return;
        }
        if self.directed_target.as_deref() == Some(model_id) {
            self.directed_target = None;
        }
        let Some(slot) = self.slots.get_mut(model_id) else {
            return;
        };
        if let SlotState::Loading {
            generation,
            op_id,
            progress_pct,
            orphan_grace_until_ms,
            from_manual_load,
            ..
        } = &mut slot.state
        {
            if *from_manual_load {
                return;
            }
            if *progress_pct <= 50 {
                let generation = *generation;
                let op_id = *op_id;
                slot.state = SlotState::Cold;
                actions.push(Action::AbortLoad {
                    model_id: model_id.to_owned(),
                    generation,
                    op_id,
                });
            } else if orphan_grace_until_ms.is_none() {
                *orphan_grace_until_ms = Some(now_ms.saturating_add(ORPHAN_GRACE_MS));
            }
        }
    }

    /// Transition a granted request from Phase B inflight to active execution on device.
    pub fn activate_grant(&mut self, grant_id: u64, now_ms: u64, unix_ms: u64) -> bool {
        let Some(grant) = self.grants.get_mut(&grant_id) else {
            return false;
        };
        if grant.active_on_device {
            return true;
        }
        grant.active_on_device = true;
        if let Some(slot) = self.slots.get_mut(&grant.model_id)
            && slot.generation == grant.generation
        {
            slot.admitted_inflight = slot.admitted_inflight.saturating_sub(1);
            slot.active_lanes += 1;
            slot.last_used_ms = now_ms;
            slot.last_used_unix_ms = unix_ms;
        }
        true
    }

    /// Non-blocking `Lease::grow` for an active lane. Tries free headroom first, then
    /// emits synchronous L1 or asynchronous idle L2 eviction when needed, and returns
    /// `Err(memory_pressure)` instead of blocking on other active lanes.
    pub fn try_grow_lane(
        &mut self,
        grant_id: u64,
        more: Memory,
        now_ms: u64,
        os_available_bytes: u64,
    ) -> (Result<()>, Vec<Action>) {
        let mut actions = Vec::new();
        if !self.grants.contains_key(&grant_id) {
            return (
                Err(Fault::new("device_unavailable", "Unknown lane grant")),
                actions,
            );
        }
        // Deduct unmaterialized inflight grants (including `grant_id` itself before activation)
        // and loading model peaks, preserving the deduction across OS resample retries.
        let mut os = OsBudget::new(os_available_bytes);
        os.commit(self.inflight_unmaterialized_os_peak());
        if self.can_allocate_reclaiming(
            more.wired,
            more.peak,
            more.peak,
            now_ms,
            &mut os,
        ) {
            self.commit_lane_growth(grant_id, more);
            return (Ok(()), actions);
        }
        // Trigger non-blocking L1 or idle L2 eviction so future ticks recover headroom,
        // without blocking this lane on other active lanes.
        let (need_w, need_p, need_os) =
            self.shortfall(more.wired, more.peak, more.peak, os.available);
        let owner_model = self.grants[&grant_id].model_id.clone();
        let ignore_residency = self.waiter_aged_for(&owner_model, now_ms);
        if let Some((l1_ids, l2_ids)) = self.plan_evictions(
            Some(&owner_model),
            need_w,
            need_p,
            need_os,
            now_ms,
            ignore_residency,
        ) {
            self.dispatch_evictions(l1_ids, l2_ids, None, false, &mut actions);
        }
        (
            Err(Fault::new(
                "memory_pressure",
                "The lane growth request exceeds current memory headroom",
            )
            .with_retry(true, Some(1), FaultStage::LaneGrowth)),
            actions,
        )
    }

    fn commit_lane_growth(&mut self, grant_id: u64, more: Memory) {
        if let Some(grant) = self.grants.get_mut(&grant_id) {
            grant.memory.wired = grant.memory.wired.saturating_add(more.wired);
            grant.memory.peak = grant.memory.peak.saturating_add(more.peak);
            self.reserved_lane_wired = self.reserved_lane_wired.saturating_add(more.wired);
            self.reserved_lane_peak = self.reserved_lane_peak.saturating_add(more.peak);
        }
    }

    fn with_vision_memory(memory: Memory, vision_bytes: u64) -> Memory {
        Memory {
            wired: memory.wired.saturating_add(vision_bytes),
            peak: memory.peak.saturating_add(vision_bytes),
        }
    }

    fn queued_vision_bytes(&self, entry: &QueueEntry) -> u64 {
        let slot = &self.slots[&entry.model_id];
        if entry.vision_bytes == 0 || slot.live_vision_bytes > 0 {
            return 0;
        }
        let reserved = self.grants.values().any(|grant| {
            grant.vision_bytes > 0 && grant.model_id == entry.model_id && grant.generation == slot.generation
        });
        if reserved { 0 } else { entry.vision_bytes }
    }

    fn queued_memory(&self, entry: &QueueEntry) -> Memory {
        Self::with_vision_memory(entry.lane_memory, self.queued_vision_bytes(entry))
    }

    pub(crate) fn vision_reservation(&self, grant_id: u64, needs_vision: bool) -> Option<(u64, u64)> {
        let grant = self.grants.get(&grant_id)?;
        if grant.vision_bytes > 0 {
            return Some((grant_id, grant.vision_bytes));
        }
        // Any media lane for this generation can be the first to reach open.
        if !needs_vision {
            return None;
        }
        self.grants.iter().find_map(|(&id, owner)| {
            (owner.vision_bytes > 0 && owner.model_id == grant.model_id && owner.generation == grant.generation)
                .then_some((id, owner.vision_bytes))
        })
    }

    pub(crate) fn settle_grant_vision(
        &mut self, grant_id: u64, reservation: Option<(u64, u64)>, extra: u64, vision_resident: bool,
    ) {
        if let Some(grant) = self.grants.get_mut(&grant_id) {
            grant.may_load_vision = false;
        }
        if let Some((owner, bytes)) = reservation {
            let successor = self.grants.get(&owner)
                .filter(|_| !vision_resident)
                .and_then(|grant| self.vision_successor(grant));
            match successor {
                Some(id) if id == owner => {}
                Some(id) => {
                    let grant = self.grants.get_mut(&owner).unwrap();
                    grant.vision_bytes = 0;
                    grant.memory.wired -= bytes;
                    grant.memory.peak -= bytes;
                    self.assign_vision(id, bytes);
                }
                None => {
                    if let Some(grant) = self.grants.get_mut(&owner) {
                        grant.vision_bytes = 0;
                    }
                    self.shrink_grant_memory(owner, Memory { wired: bytes, peak: bytes });
                }
            }
        }
        if extra > 0 {
            self.shrink_grant_memory(grant_id, Memory { wired: extra, peak: extra });
        }
    }

    fn vision_successor(&self, grant: &ActiveGrant) -> Option<u64> {
        self.grants.iter().find_map(|(&id, next)| {
            (next.may_load_vision && next.model_id == grant.model_id && next.generation == grant.generation)
                .then_some(id)
        })
    }

    fn assign_vision(&mut self, grant_id: u64, bytes: u64) {
        let grant = self.grants.get_mut(&grant_id).unwrap();
        grant.vision_bytes = bytes;
        grant.memory.wired += bytes;
        grant.memory.peak += bytes;
    }

    pub fn shrink_grant_memory(&mut self, grant_id: u64, reduce: Memory) {
        if let Some(grant) = self.grants.get_mut(&grant_id) {
            let wired = reduce.wired.min(grant.memory.wired);
            let peak = reduce.peak.min(grant.memory.peak);
            grant.memory.wired -= wired;
            grant.memory.peak -= peak;
            self.reserved_lane_wired -= wired;
            self.reserved_lane_peak -= peak;
        }
    }

    /// Release an admitted or active grant when a request finishes or is cancelled.
    pub fn release_grant(
        &mut self,
        grant_id: u64,
        now_ms: u64,
        unix_ms: u64,
        mut os_available_bytes: u64,
    ) -> Vec<Action> {
        let mut actions = Vec::new();
        let Some(mut grant) = self.grants.remove(&grant_id) else {
            return actions;
        };
        if grant.vision_bytes > 0 && let Some(next) = self.vision_successor(&grant) {
            let bytes = grant.vision_bytes;
            self.assign_vision(next, bytes);
            grant.memory.wired -= bytes;
            grant.memory.peak -= bytes;
        }
        self.last_device_cache_reclaim_ms = None;
        for slot in self.slots.values_mut() {
            slot.last_unsatisfied_spill_ticket = None;
            slot.last_unsatisfied_cross_spill_ticket = None;
        }
        self.reserved_lane_wired = self.reserved_lane_wired.saturating_sub(grant.memory.wired);
        self.reserved_lane_peak = self.reserved_lane_peak.saturating_sub(grant.memory.peak);
        if let Some(slot) = self.slots.get_mut(&grant.model_id)
            && slot.generation == grant.generation
        {
            if grant.active_on_device {
                slot.active_lanes = slot.active_lanes.saturating_sub(1);
            } else {
                slot.admitted_inflight = slot.admitted_inflight.saturating_sub(1);
            }
            slot.last_used_ms = now_ms;
            slot.last_used_unix_ms = unix_ms;
            if slot.is_idle()
                && let SlotState::Loaded {
                    draining_for_evict: true,
                    generation,
                    resident_wired,
                    resident_peak,
                    ..
                } = slot.state
            {
                let target = if slot.manual_unload_drain {
                    slot.manual_unload_drain = false;
                    None
                } else {
                    self.directed_target.clone()
                };
                self.next_op_id += 1;
                let op_id = self.next_op_id;
                slot.state = SlotState::Evicting {
                    generation,
                    op_id,
                    target_model: target.clone(),
                    barrier_error: None,
                    retrying: false,
                    releasing_wired: resident_wired,
                    releasing_peak: resident_peak,
                };
                actions.push(Action::EvictL2 {
                    model_id: grant.model_id.clone(),
                    generation,
                    op_id,
                    target_model: target,
                });
            }
        }
        self.schedule(now_ms, &mut os_available_bytes, &mut actions);
        actions
    }

    /// Release a lane grant synchronously when spilling it to disk, without triggering
    /// scheduling/eviction actions yet (used while a `TextBatch` is temporarily borrowed).
    pub fn release_grant_for_suspend_deferred(
        &mut self,
        grant_id: u64,
        suspended_id: u64,
        now_ms: u64,
        unix_ms: u64,
    ) -> Option<String> {
        let grant = self.grants.remove(&grant_id)?;
        self.last_device_cache_reclaim_ms = None;
        self.reserved_lane_wired = self.reserved_lane_wired.saturating_sub(grant.memory.wired);
        self.reserved_lane_peak = self.reserved_lane_peak.saturating_sub(grant.memory.peak);
        if let Some(slot) = self.slots.get_mut(&grant.model_id)
            && slot.generation == grant.generation
        {
            if grant.active_on_device {
                slot.active_lanes = slot.active_lanes.saturating_sub(1);
            } else {
                slot.admitted_inflight = slot.admitted_inflight.saturating_sub(1);
            }
            slot.suspended_origins.insert(suspended_id, grant.enqueued_at_ms);
            slot.suspended_memories.insert(suspended_id, grant.memory);
            slot.last_used_ms = now_ms;
            slot.last_used_unix_ms = unix_ms;
        }
        Some(grant.model_id)
    }

    /// Run scheduling after one or more same-model suspended grants were released while the
    /// batch is back in `MULTI_DEVICE_BATCHES`. Synchronously attempts to admit the head waiter
    /// of `model_id` first (bypassing its own `oldest_suspended_ms` once) while sharing one
    /// `OsBudget` pre-committed with unmaterialized peaks, then schedules other models only if
    /// `model_id`'s head waiter was admitted.
    pub fn schedule_after_same_model_suspend(
        &mut self,
        model_id: &str,
        now_ms: u64,
        os_available_bytes: u64,
    ) -> (bool, Vec<Action>) {
        let mut actions = Vec::new();
        self.expire_deadlines(now_ms, &mut actions);
        let mut os = OsBudget::new(os_available_bytes);
        os.commit(self.inflight_unmaterialized_os_peak());
        self.os_available_bytes = os.available;
        let admitted = self.try_admit_same_model_head(model_id, now_ms, &mut os, &mut actions);
        if admitted {
            if let Some(slot) = self.slots.get_mut(model_id) {
                slot.last_same_model_spill_ms = Some(now_ms);
            }
            self.schedule_ready_with_os(now_ms, &mut os, &mut actions);
        }
        (admitted, actions)
    }

    fn try_admit_same_model_head(
        &mut self,
        model_id: &str,
        now_ms: u64,
        os: &mut OsBudget,
        actions: &mut Vec<Action>,
    ) -> bool {
        if self
            .directed_target
            .as_deref()
            .is_some_and(|target| target != model_id)
        {
            return false;
        }
        if !matches!(
            self.slots.get(model_id).map(|s| &s.state),
            Some(SlotState::Loaded {
                draining_for_evict: false,
                ..
            })
        ) {
            return false;
        }
        if self.grants.len() + self.external_lanes >= self.config.budget.max_active_lanes {
            return false;
        }
        let Some(front) = self.queues.get(model_id).and_then(VecDeque::front) else {
            return false;
        };
        let vision_bytes = self.queued_vision_bytes(front);
        let lane_mem = Self::with_vision_memory(front.lane_memory, vision_bytes);
        if !self.can_allocate_reclaiming(lane_mem.wired, lane_mem.peak, lane_mem.peak, now_ms, os) {
            self.record_shortfall(model_id, lane_mem, os.available);
            return false;
        }
        self.os_unsolvable_watch.remove(model_id);
        let entry = self.queues.get_mut(model_id).unwrap().pop_front().unwrap();
        if self.directed_target.as_deref() == Some(model_id) {
            self.directed_target = None;
        }
        self.clear_cross_model_yield_for(model_id);
        self.queued_count -= 1;
        self.queued_bytes = self.queued_bytes.saturating_sub(entry.payload_bytes);
        os.commit(lane_mem.peak);
        self.os_available_bytes = os.available;
        let slot = self.slots.get_mut(model_id).unwrap();
        let generation = slot.generation;
        slot.admitted_inflight += 1;
        slot.served_since_load += 1;
        slot.last_used_ms = now_ms;
        self.next_grant_id += 1;
        let grant_id = self.next_grant_id;
        self.reserved_lane_wired = self.reserved_lane_wired.saturating_add(lane_mem.wired);
        self.reserved_lane_peak = self.reserved_lane_peak.saturating_add(lane_mem.peak);
        self.grants.insert(
            grant_id,
            ActiveGrant {
                model_id: model_id.to_owned(),
                generation,
                memory: lane_mem,
                vision_bytes,
                may_load_vision: entry.vision_bytes > 0,
                active_on_device: false,
                enqueued_at_ms: entry.enqueued_at_ms,
            },
        );
        actions.push(Action::Admit(AdmittedGrant {
            ticket_id: entry.ticket_id,
            grant_id,
            model_id: model_id.to_owned(),
            generation,
            lane_memory: entry.lane_memory,
        }));
        true
    }

    /// Remove exact suspended lane records when spilled requests are cancelled, fail on
    /// resume, or are cleaned up on shutdown, and re-run scheduling.
    pub fn drop_suspended_lanes(
        &mut self,
        model_id: &str,
        suspended_ids: &[u64],
        now_ms: u64,
        unix_ms: u64,
        mut os_available_bytes: u64,
    ) -> Vec<Action> {
        let mut actions = Vec::new();
        if let Some(slot) = self.slots.get_mut(model_id) {
            for id in suspended_ids {
                slot.suspended_origins.remove(id);
                slot.suspended_memories.remove(id);
            }
            slot.last_used_ms = now_ms;
            slot.last_used_unix_ms = unix_ms;
            if slot.is_idle()
                && let SlotState::Loaded {
                    draining_for_evict: true,
                    generation,
                    resident_wired,
                    resident_peak,
                    ..
                } = slot.state
            {
                let target = if slot.manual_unload_drain {
                    slot.manual_unload_drain = false;
                    None
                } else {
                    self.directed_target.clone()
                };
                self.next_op_id += 1;
                let op_id = self.next_op_id;
                slot.state = SlotState::Evicting {
                    generation,
                    op_id,
                    target_model: target.clone(),
                    barrier_error: None,
                    retrying: false,
                    releasing_wired: resident_wired,
                    releasing_peak: resident_peak,
                };
                actions.push(Action::EvictL2 {
                    model_id: model_id.to_owned(),
                    generation,
                    op_id,
                    target_model: target,
                });
            }
        }
        self.schedule(now_ms, &mut os_available_bytes, &mut actions);
        actions
    }

    fn inflight_unmaterialized_os_peak(&self) -> u64 {
        let grants_peak = self
            .grants
            .values()
            .filter(|grant| !grant.active_on_device)
            .fold(0u64, |acc, grant| acc.saturating_add(grant.memory.peak));
        let loading_peak = self.slots.values().fold(0u64, |acc, slot| match slot.state {
            SlotState::Loading { reserved_peak, .. } => acc.saturating_add(reserved_peak),
            _ => acc,
        });
        grants_peak.saturating_add(loading_peak)
    }

    /// Run scheduling after one or more cross-model victim lanes were spilled to disk.
    /// Attempts to start loading or admit `target_model` first so bystander queues cannot
    /// hijack the freed headroom. Returns `true` when `target_model` starts loading, starts
    /// directed eviction, or is admitted, and attaches a bounded `CrossModelYield` lease when
    /// `target_model` starts loading or evicting.
    pub fn schedule_after_cross_model_suspend(
        &mut self,
        target_model: &str,
        now_ms: u64,
        os_available_bytes: u64,
    ) -> (bool, Vec<Action>) {
        let mut actions = Vec::new();
        self.expire_deadlines(now_ms, &mut actions);
        let mut os = OsBudget::new(os_available_bytes);
        os.commit(self.inflight_unmaterialized_os_peak());
        self.os_available_bytes = os.available;
        self.refresh_cross_model_yield(now_ms);

        let has_waiters = self
            .queues
            .get(target_model)
            .is_some_and(|q| !q.is_empty());
        if !has_waiters {
            return (false, actions);
        }

        let satisfied = match self.slots.get(target_model).map(|s| &s.state) {
            Some(SlotState::Loaded {
                draining_for_evict: false,
                ..
            }) => self.try_admit_same_model_head(target_model, now_ms, &mut os, &mut actions),
            Some(SlotState::Cold) => self
                .try_start_load(target_model, false, now_ms, &mut os, &mut actions)
                .is_ok(),
            Some(SlotState::FailedTransient { retry_after_ms, .. }) if now_ms >= *retry_after_ms => {
                self.try_start_load(target_model, false, now_ms, &mut os, &mut actions)
                    .is_ok()
            }
            _ => false,
        };

        if satisfied {
            let started_loading_or_evicting = matches!(
                self.slots.get(target_model).map(|s| &s.state),
                Some(SlotState::Loading { .. })
            ) || self.directed_target.as_deref() == Some(target_model);
            if started_loading_or_evicting {
                self.cross_model_yield = Some(CrossModelYield {
                    target_model: target_model.to_owned(),
                    until_ms: now_ms.saturating_add(CROSS_MODEL_YIELD_LEASE_MS),
                });
            }
            self.schedule_ready_with_os(now_ms, &mut os, &mut actions);
        }
        (satisfied, actions)
    }

    fn clear_cross_model_yield_for(&mut self, model_id: &str) {
        if self
            .cross_model_yield
            .as_ref()
            .is_some_and(|lease| lease.target_model == model_id)
        {
            self.cross_model_yield = None;
        }
    }

    fn refresh_cross_model_yield(&mut self, now_ms: u64) {
        let should_clear = match self.cross_model_yield.as_ref() {
            None => false,
            Some(lease) => {
                if now_ms >= lease.until_ms {
                    true
                } else {
                    let has_waiters = self
                        .queues
                        .get(&lease.target_model)
                        .is_some_and(|q| !q.is_empty());
                    let is_loading = matches!(
                        self.slots.get(&lease.target_model).map(|s| &s.state),
                        Some(SlotState::Loading { .. })
                    );
                    !has_waiters && !is_loading
                }
            }
        };
        if should_clear {
            self.cross_model_yield = None;
        }
    }

    fn refresh_resume_priority(&mut self, now_ms: u64) {
        let should_clear = match self.resume_priority_for.as_ref() {
            None => false,
            Some((model_id, until_ms)) => {
                if now_ms >= *until_ms {
                    true
                } else {
                    self.slots.get(model_id).is_none_or(|slot| {
                        !matches!(slot.state, SlotState::Loaded { .. })
                            || slot.suspended_lanes() == 0
                    })
                }
            }
        };
        if should_clear {
            self.resume_priority_for = None;
        }
    }

    /// Re-acquire an active lane grant for a suspended lane of `model_id` without re-entering
    /// the queue or triggering cross-model evictions.
    pub fn try_admit_resume(
        &mut self,
        model_id: &str,
        suspended_id: u64,
        memory: Memory,
        now_ms: u64,
        unix_ms: u64,
        os_available_bytes: u64,
    ) -> Option<AdmittedGrant> {
        self.refresh_cross_model_yield(now_ms);
        self.refresh_resume_priority(now_ms);
        // Yield resume for non-target models while a bounded cross-model yield lease is active.
        if self
            .cross_model_yield
            .as_ref()
            .is_some_and(|lease| lease.target_model != model_id)
        {
            return None;
        }
        // Do not ping-pong back into memory while a same-model waiter is still blocked by memory.
        if self.has_same_model_pressured_waiter(model_id, now_ms, 0) {
            return None;
        }
        self.try_admit_resume_inner(
            model_id,
            suspended_id,
            memory,
            now_ms,
            unix_ms,
            os_available_bytes,
            false,
        )
    }

    /// Re-acquire an active lane grant for a suspended lane of `model_id` after a same-model
    /// or cross-model pressure spill exhausted all spillable victims without satisfying the
    /// target waiter.
    pub fn try_admit_resume_bypassing_pressure(
        &mut self,
        model_id: &str,
        suspended_id: u64,
        memory: Memory,
        now_ms: u64,
        unix_ms: u64,
        os_available_bytes: u64,
    ) -> Option<AdmittedGrant> {
        self.try_admit_resume_inner(
            model_id,
            suspended_id,
            memory,
            now_ms,
            unix_ms,
            os_available_bytes,
            true,
        )
    }

    fn try_admit_resume_inner(
        &mut self,
        model_id: &str,
        suspended_id: u64,
        memory: Memory,
        now_ms: u64,
        unix_ms: u64,
        os_available_bytes: u64,
        bypass_directed_target: bool,
    ) -> Option<AdmittedGrant> {
        if self.grants.len() + self.external_lanes >= self.config.budget.max_active_lanes {
            return None;
        }
        if !bypass_directed_target
            && self
                .directed_target
                .as_deref()
                .is_some_and(|target| target != model_id)
        {
            return None;
        }
        // Allow resuming already-admitted suspended lanes even when `draining_for_evict` is true
        // so manual `control_unload(drain=true)` drains suspended requests to completion.
        let generation = match self.slots.get(model_id).map(|slot| &slot.state) {
            Some(SlotState::Loaded { generation, .. }) => *generation,
            _ => return None,
        };
        // Commit unmaterialized inflight and loading peaks into `OsBudget` so any OS resample
        // inside `can_allocate_reclaiming` preserves the deduction.
        let mut os = OsBudget::new(os_available_bytes);
        os.commit(self.inflight_unmaterialized_os_peak());
        if !self.can_allocate_reclaiming(memory.wired, memory.peak, memory.peak, now_ms, &mut os) {
            return None;
        }
        let origin_ms = self
            .slots
            .get_mut(model_id)
            .and_then(|slot| {
                slot.suspended_memories.remove(&suspended_id);
                slot.suspended_origins.remove(&suspended_id)
            })
            .unwrap_or(now_ms);
        self.next_grant_id += 1;
        let grant_id = self.next_grant_id;
        self.grants.insert(
            grant_id,
            ActiveGrant {
                model_id: model_id.to_owned(),
                generation,
                memory,
                vision_bytes: 0,
                may_load_vision: false,
                active_on_device: true,
                enqueued_at_ms: origin_ms,
            },
        );
        self.reserved_lane_wired = self.reserved_lane_wired.saturating_add(memory.wired);
        self.reserved_lane_peak = self.reserved_lane_peak.saturating_add(memory.peak);
        if let Some(slot) = self.slots.get_mut(model_id)
            && slot.generation == generation
        {
            slot.active_lanes += 1;
            slot.last_used_ms = now_ms;
            slot.last_used_unix_ms = unix_ms;
        }
        self.refresh_resume_priority(now_ms);
        Some(AdmittedGrant {
            ticket_id: 0,
            grant_id,
            model_id: model_id.to_owned(),
            generation,
            lane_memory: memory,
        })
    }

    /// Record that `model_id`'s current head waiter remained unsatisfiable even after
    /// exhausting all spillable paused lanes, preventing immediate spill-resume thrashing
    /// on the next tick until budget is freed or the queue head changes.
    pub fn mark_unsatisfied_same_model_spill(&mut self, model_id: &str) {
        let head_ticket = self
            .queues
            .get(model_id)
            .and_then(VecDeque::front)
            .map(|entry| entry.ticket_id);
        if let Some(slot) = self.slots.get_mut(model_id) {
            slot.last_unsatisfied_spill_ticket = head_ticket;
        }
    }

    /// Record that `model_id`'s `head_ticket_id` remained unsatisfiable even after exhausting
    /// all cross-model spillable paused lanes. Only applies if `head_ticket_id` is still at the
    /// head of `model_id`'s queue.
    pub fn mark_unsatisfied_cross_model_spill(&mut self, model_id: &str, head_ticket_id: u64) {
        let still_head = self
            .queues
            .get(model_id)
            .and_then(VecDeque::front)
            .is_some_and(|entry| entry.ticket_id == head_ticket_id);
        if still_head && let Some(slot) = self.slots.get_mut(model_id) {
            slot.last_unsatisfied_cross_spill_ticket = Some(head_ticket_id);
        }
    }

    /// Select the oldest memory-pressured waiting model `(target_id, head_ticket_id)` eligible
    /// for cross-model spill when no eviction or load is currently in flight.
    pub fn cross_model_pressured_target(
        &self,
        now_ms: u64,
        min_wait_ms: u64,
    ) -> Option<(String, u64)> {
        if self.last_shortfall.is_none() || self.any_evicting() || self.any_loading() {
            return None;
        }
        let mut best: Option<(u64, u64, String)> = None;
        for (model_id, queue) in &self.queues {
            let Some(head) = queue.front() else {
                continue;
            };
            let Some(slot) = self.slots.get(model_id) else {
                continue;
            };
            if slot.blocked_shortfall.is_none()
                || slot.last_unsatisfied_cross_spill_ticket == Some(head.ticket_id)
                || now_ms.saturating_sub(head.enqueued_at_ms) < min_wait_ms
            {
                continue;
            }
            let eligible_state = match slot.state {
                SlotState::Cold => true,
                SlotState::FailedTransient { retry_after_ms, .. } => now_ms >= retry_after_ms,
                SlotState::Loaded {
                    draining_for_evict: false,
                    ..
                } => true,
                _ => false,
            };
            if !eligible_state {
                continue;
            }
            let key = (head.aging_at_ms, head.ticket_id);
            if best.as_ref().is_none_or(|(aging, tid, _)| key < (*aging, *tid)) {
                best = Some((head.aging_at_ms, head.ticket_id, model_id.clone()));
            }
        }
        best.map(|(_, ticket_id, model_id)| (model_id, ticket_id))
    }

    /// Return loaded, non-pinned victim models (`id != target_model`) holding active lanes,
    /// ordered by least-recently-used first and descending active lane wired bytes.
    pub fn cross_model_spill_victims(&self, target_model: &str) -> Vec<String> {
        let mut victims: Vec<(u64, std::cmp::Reverse<u64>, String)> = self
            .slots
            .iter()
            .filter_map(|(id, slot)| {
                if id == target_model
                    || slot.spec.pinned
                    || slot.active_lanes == 0
                    || !matches!(
                        slot.state,
                        SlotState::Loaded {
                            draining_for_evict: false,
                            ..
                        }
                    )
                {
                    return None;
                }
                let active_wired = self
                    .grants
                    .values()
                    .filter(|g| g.model_id == *id && g.active_on_device)
                    .fold(0u64, |acc, g| acc.saturating_add(g.memory.wired));
                Some((slot.last_used_ms, std::cmp::Reverse(active_wired), id.clone()))
            })
            .collect();
        victims.sort();
        victims.into_iter().map(|(_, _, id)| id).collect()
    }

    /// Whether a queued request for `model_id` has waited at least `min_wait_ms` while its
    /// loaded model slot still faces a memory shortfall.
    pub fn has_same_model_pressured_waiter(
        &self,
        model_id: &str,
        now_ms: u64,
        min_wait_ms: u64,
    ) -> bool {
        if self.any_evicting() {
            return false;
        }
        let Some(slot) = self.slots.get(model_id) else {
            return false;
        };
        if !matches!(slot.state, SlotState::Loaded { .. }) || slot.blocked_shortfall.is_none() {
            return false;
        }
        self.queues.get(model_id).is_some_and(|queue| {
            queue.front().is_some_and(|entry| {
                if slot.last_unsatisfied_spill_ticket == Some(entry.ticket_id) {
                    return false;
                }
                let waited = now_ms.saturating_sub(entry.enqueued_at_ms);
                // Never wait longer than a quarter of the entry's own queue timeout before spilling.
                let effective_min_wait = min_wait_ms.min(entry.queue_wait_timeout_ms / 4);
                if waited < effective_min_wait {
                    return false;
                }
                // Keep `min_wait_ms == 0` exact for in-flight `still_needed` and resume checks.
                if min_wait_ms == 0 || slot.active_lanes == 0 || waited >= SAME_MODEL_SPILL_FORCE_WAIT_MS {
                    return true;
                }
                slot.last_same_model_spill_ms
                    .is_none_or(|ts| now_ms.saturating_sub(ts) >= SAME_MODEL_SPILL_COOLDOWN_MS)
            })
        })
    }

    pub(crate) fn is_current_load(&self, model_id: &str, generation: u64, op_id: u64) -> bool {
        self.slots.get(model_id).is_some_and(|slot| matches!(
            slot.state,
            SlotState::Loading { generation: current_generation, op_id: current_op, .. }
                if current_generation == generation && current_op == op_id
        ))
    }

    pub(crate) fn poll_load_deadlines(&mut self, now_ms: u64, os_available_bytes: impl FnOnce() -> u64) -> Vec<Action> {
        let mut actions = Vec::new();
        self.expire_deadlines(now_ms, &mut actions);
        if !actions.is_empty() {
            self.schedule_ready(now_ms, &mut os_available_bytes(), &mut actions);
        }
        actions
    }

    fn expire_deadlines(&mut self, now_ms: u64, actions: &mut Vec<Action>) {
        self.expire_timeouts(now_ms, actions);
        self.expire_orphan_loads(now_ms, actions);
        self.refresh_cross_model_yield(now_ms);
    }

    /// Reject the queued requests that can never run on a checkpoint that changed after they
    /// entered the queue. A load that no request waits for ends too. An error means that the model
    /// itself does not fit.
    pub(crate) fn reject_unfit_requests(
        &mut self,
        model_id: &str,
        now_ms: u64,
        mut os_available_bytes: u64,
    ) -> Result<Vec<Action>> {
        let envelopes = self.request_envelopes();
        let mut actions = Vec::new();
        let queue = self.queues.entry(model_id.to_owned()).or_default();
        let mut i = 0;
        while i < queue.len() {
            match envelopes.check(model_id, Self::with_vision_memory(queue[i].lane_memory, queue[i].vision_bytes)) {
                Ok(()) => i += 1,
                Err(denied) if denied.permanent => return Err(denied.fault),
                Err(denied) => {
                    let entry = queue.remove(i).unwrap();
                    self.queued_count -= 1;
                    self.queued_bytes = self.queued_bytes.saturating_sub(entry.payload_bytes);
                    actions.push(Action::Reject {
                        ticket_id: entry.ticket_id,
                        code: denied.fault.code,
                        message: denied.fault.message,
                        retryable: false,
                        retry_after_seconds: None,
                        stage: FaultStage::QueueWait,
                    });
                }
            }
        }
        if !actions.is_empty() {
            if queue.is_empty() {
                self.os_unsolvable_watch.remove(model_id);
            }
            self.check_orphan_load(model_id, now_ms, &mut actions);
            self.schedule(now_ms, &mut os_available_bytes, &mut actions);
        }
        Ok(actions)
    }

    /// Preserve the reservation when a checkpoint changes after scheduling.
    pub(crate) fn refresh_load_reservation(
        &mut self,
        model_id: &str,
        now_ms: u64,
        os_available: u64,
    ) -> Result<()> {
        let env = self.load_envelope(&self.slots[model_id].spec);
        if env.wired > self.config.budget.metal_cap_bytes
            || env.peak > self.config.budget.policy_cap_bytes
        {
            return Err(Fault::new(
                "model_too_large",
                "Replacement checkpoint exceeds the configured memory budget",
            ));
        }
        let SlotState::Loading {
            reserved_wired,
            reserved_peak,
            ..
        } = self.slots[model_id].state
        else {
            return Err(Fault::new(
                "device_unavailable",
                "The model is no longer loading",
            ));
        };
        let more_wired = env.wired.saturating_sub(reserved_wired);
        let more_peak = env.peak.saturating_sub(reserved_peak);
        let mut os = OsBudget::new(os_available);
        if (more_wired > 0 || more_peak > 0)
            && !self.can_allocate_reclaiming(
                more_wired,
                more_peak,
                more_peak,
                now_ms,
                &mut os,
            )
        {
            return Err(Fault::new(
                "memory_pressure",
                "Insufficient headroom to load the replacement checkpoint",
            ));
        }
        if let SlotState::Loading {
            reserved_wired,
            reserved_peak,
            ..
        } = &mut self.slots.get_mut(model_id).unwrap().state
        {
            *reserved_wired = env.wired;
            *reserved_peak = env.peak;
        }
        Ok(())
    }

    /// Progress report for an in-flight load. Drops stale `(generation, op_id)` updates.
    pub fn on_load_progress(
        &mut self,
        model_id: &str,
        generation: u64,
        op_id: u64,
        progress_pct: u8,
    ) -> bool {
        let Some(slot) = self.slots.get_mut(model_id) else {
            self.stale_acks_dropped += 1;
            return false;
        };
        match &mut slot.state {
            SlotState::Loading {
                generation: cur_gen,
                op_id: cur_op,
                progress_pct: cur_pct,
                ..
            } if *cur_gen == generation && *cur_op == op_id => {
                *cur_pct = progress_pct.min(100);
                true
            }
            _ => {
                self.stale_acks_dropped += 1;
                false
            }
        }
    }

    /// Completion callback for a finished `LoadFlight`. Drops stale `(generation, op_id)` ACKs.
    pub fn on_load_complete(
        &mut self,
        model_id: &str,
        generation: u64,
        op_id: u64,
        measured_resident_wired: u64,
        measured_resident_peak: u64,
        now_ms: u64,
        unix_ms: u64,
        mut os_available_bytes: u64,
    ) -> (bool, Vec<Action>) {
        let mut actions = self.poll_load_deadlines(now_ms, || os_available_bytes);
        let Some(slot) = self.slots.get_mut(model_id) else {
            self.stale_acks_dropped += 1;
            return (false, actions);
        };
        let started_at_ms = match slot.state {
            SlotState::Loading {
                generation: cur_gen,
                op_id: cur_op,
                started_at_ms,
                ..
            } if cur_gen == generation && cur_op == op_id => started_at_ms,
            _ => {
                self.stale_acks_dropped += 1;
                return (false, actions);
            }
        };
        let measured_load_ms = now_ms.saturating_sub(started_at_ms);
        let spec = slot.spec.clone();
        let staged = slot.effective_residency == ResidencyMode::StagedStreaming;
        let (resident_wired, resident_peak) = if staged {
            (0, 0)
        } else {
            (
                measured_resident_wired,
                measured_resident_peak.max(measured_resident_wired),
            )
        };
        slot.load_count += 1;
        slot.served_since_load = 0;
        slot.live_l1_bytes = 0;
        slot.live_vision_bytes = 0;
        slot.last_used_ms = now_ms;
        slot.last_used_unix_ms = unix_ms;
        slot.state = SlotState::Loaded {
            generation,
            tier: LoadedTier::Full,
            draining_for_evict: false,
            loaded_at_ms: now_ms,
            measured_load_ms,
            resident_wired,
            resident_peak,
            measurement: MeasurementKind::Measured,
        };
        if self.directed_target.as_deref() == Some(model_id) {
            self.directed_target = None;
        }
        if !staged {
            self.registry.record_calibration(
                &spec,
                CalibrationEntry {
                    resident_wired_bytes: resident_wired,
                    resident_peak_bytes: resident_peak,
                    load_peak_wired_bytes: resident_wired.max(spec.load_peak_wired_bytes),
                    load_peak_bytes: resident_peak.max(spec.load_peak_bytes),
                    measured_load_ms,
                },
            );
        }
        self.schedule(now_ms, &mut os_available_bytes, &mut actions);
        (true, actions)
    }

    /// Failure callback for a `LoadFlight`. Drops stale `(generation, op_id)` ACKs.
    pub fn on_load_failed(
        &mut self,
        model_id: &str,
        generation: u64,
        op_id: u64,
        permanent: bool,
        reason: String,
        now_ms: u64,
        mut os_available_bytes: u64,
    ) -> (bool, Vec<Action>) {
        let mut actions = Vec::new();
        let Some(slot) = self.slots.get_mut(model_id) else {
            self.stale_acks_dropped += 1;
            return (false, actions);
        };
        match slot.state {
            SlotState::Loading {
                generation: cur_gen,
                op_id: cur_op,
                ..
            } if cur_gen == generation && cur_op == op_id => {}
            _ => {
                self.stale_acks_dropped += 1;
                return (false, actions);
            }
        }
        let digest = slot.spec.weights_digest.clone();
        slot.manual_load_pending = false;
        slot.state = if permanent {
            SlotState::FailedPermanent {
                weights_digest: digest,
                reason: reason.clone(),
            }
        } else {
            SlotState::FailedTransient {
                failed_at_ms: now_ms,
                retry_after_ms: now_ms.saturating_add(TRANSIENT_BACKOFF_MS),
                reason: reason.clone(),
            }
        };
        if self.directed_target.as_deref() == Some(model_id) {
            self.directed_target = None;
        }
        self.clear_cross_model_yield_for(model_id);
        self.last_device_cache_reclaim_ms = None;
        let (code, stage) = if permanent {
            ("model_too_large", FaultStage::ModelLoad)
        } else {
            ("device_unavailable", FaultStage::DeviceFault)
        };
        self.reject_model_queue_with_retry(model_id, code, &reason, false, None, stage, &mut actions);
        self.schedule(now_ms, &mut os_available_bytes, &mut actions);
        (true, actions)
    }

    /// Completion callback for L1 light eviction (streaming tables / cond cache).
    pub(crate) fn cancel_l1(&mut self, model_id: &str, generation: u64, op_id: u64) {
        if let Some(slot) = self.slots.get_mut(model_id)
            && slot.generation == generation
            && slot.pending_l1_op == Some(op_id)
        {
            slot.pending_l1_op = None;
        }
    }

    pub fn on_l1_complete(
        &mut self,
        model_id: &str,
        generation: u64,
        op_id: u64,
        reclaimed_bytes: u64,
        now_ms: u64,
        os_available_bytes: u64,
    ) -> (bool, Vec<Action>) {
        self.on_l1_complete_with_host_cache(
            model_id,
            generation,
            op_id,
            reclaimed_bytes,
            0,
            now_ms,
            os_available_bytes,
        )
    }

    /// Completion callback for L1 table eviction when switching from resident to disk-streamed
    /// tables also activates a host-side hot cache.
    pub fn on_l1_complete_with_host_cache(
        &mut self,
        model_id: &str,
        generation: u64,
        op_id: u64,
        reclaimed_bytes: u64,
        added_host_cache_bytes: u64,
        now_ms: u64,
        mut os_available_bytes: u64,
    ) -> (bool, Vec<Action>) {
        let mut actions = Vec::new();
        let Some(slot) = self.slots.get_mut(model_id) else {
            self.stale_acks_dropped += 1;
            return (false, actions);
        };
        if slot.pending_l1_op != Some(op_id) {
            self.stale_acks_dropped += 1;
            return (false, actions);
        }
        match &mut slot.state {
            SlotState::Loaded {
                generation: cur_gen,
                tier,
                resident_wired,
                resident_peak,
                ..
            } if *cur_gen == generation => {
                slot.pending_l1_op = None;
                slot.live_l1_bytes = 0;
                *tier = LoadedTier::DegradedL1;
                *resident_wired = resident_wired.saturating_sub(reclaimed_bytes);
                *resident_peak = resident_peak
                    .saturating_sub(reclaimed_bytes)
                    .saturating_add(added_host_cache_bytes);
            }
            _ => {
                self.stale_acks_dropped += 1;
                return (false, actions);
            }
        }
        self.last_device_cache_reclaim_ms = None;
        if reclaimed_bytes > 0 {
            for slot in self.slots.values_mut() {
                slot.last_unsatisfied_spill_ticket = None;
                slot.last_unsatisfied_cross_spill_ticket = None;
            }
        }
        self.schedule(now_ms, &mut os_available_bytes, &mut actions);
        (true, actions)
    }

    /// Completion callback for L2 full physical unload barrier.
    pub fn on_evict_complete(
        &mut self,
        model_id: &str,
        generation: u64,
        op_id: u64,
        now_ms: u64,
        mut os_available_bytes: u64,
    ) -> (bool, Vec<Action>) {
        let mut actions = Vec::new();
        let Some(slot) = self.slots.get_mut(model_id) else {
            self.stale_acks_dropped += 1;
            return (false, actions);
        };
        let (target_model, releasing_wired, releasing_peak) = match &slot.state {
            SlotState::Evicting {
                generation: cur_gen,
                op_id: cur_op,
                target_model,
                barrier_error,
                retrying,
                releasing_wired,
                releasing_peak,
            } if *cur_gen == generation
                && *cur_op == op_id
                && (barrier_error.is_none() || *retrying) =>
            {
                (target_model.clone(), *releasing_wired, *releasing_peak)
            }
            _ => {
                self.stale_acks_dropped += 1;
                return (false, actions);
            }
        };
        slot.evict_count += 1;
        slot.served_since_load = 0;
        slot.pending_l1_op = None;
        slot.live_l1_bytes = 0;
        slot.live_vision_bytes = 0;
        slot.manual_unload_drain = false;
        slot.last_same_model_spill_ms = None;
        slot.state = SlotState::Cold;
        self.last_device_cache_reclaim_ms = None;
        if releasing_wired > 0 || releasing_peak > 0 {
            for slot in self.slots.values_mut() {
                slot.last_unsatisfied_spill_ticket = None;
                slot.last_unsatisfied_cross_spill_ticket = None;
            }
        }
        if let Some(target) = target_model {
            self.directed_target = Some(target);
        }
        self.schedule(now_ms, &mut os_available_bytes, &mut actions);
        (true, actions)
    }

    pub fn on_evict_failed(
        &mut self,
        model_id: &str,
        generation: u64,
        op_id: u64,
        error: String,
        now_ms: u64,
        mut os_available_bytes: u64,
    ) -> Vec<Action> {
        let mut actions = Vec::new();
        if let Some(slot) = self.slots.get_mut(model_id)
            && let SlotState::Evicting {
                generation: current_generation,
                op_id: current_op,
                barrier_error,
                retrying,
                ..
            } = &mut slot.state
            && *current_generation == generation
            && *current_op == op_id
        {
            *barrier_error = Some(error);
            *retrying = false;
            if !self.any_evicting() {
                self.directed_target = None;
            }
            self.schedule(now_ms, &mut os_available_bytes, &mut actions);
        } else {
            self.stale_acks_dropped += 1;
        }
        actions
    }

    pub fn eviction_error(&self, model_id: &str) -> Option<Fault> {
        let SlotState::Evicting { barrier_error: Some(error), .. } = &self.slots.get(model_id)?.state else {
            return None;
        };
        Some(Fault::new("unload_failed", format!("Could not unload model `{model_id}`: {error}")))
    }

    /// Control-plane `POST /vf/v1/models/{id}/load`.
    pub fn request_manual_load(
        &mut self,
        model_id: &str,
        now_ms: u64,
        os_available_bytes: u64,
    ) -> Result<Vec<Action>> {
        if let Some(error) = self.eviction_error(model_id) {
            return Err(error);
        }
        self.validate_request_envelope(model_id, Memory::default())?;
        let mut actions = Vec::new();
        let slot = self.slots.get(model_id).unwrap();
        match slot.state {
            SlotState::Loaded {
                draining_for_evict: true,
                ..
            } => {
                return Err(Fault::new(
                    "model_busy",
                    format!("Model `{model_id}` is currently draining for eviction"),
                ));
            }
            SlotState::Loaded { .. } | SlotState::Loading { .. } => return Ok(actions),
            SlotState::Evicting { .. } => {
                return Err(Fault::new(
                    "model_busy",
                    format!("Model `{model_id}` is currently evicting"),
                ));
            }
            SlotState::Cold | SlotState::FailedTransient { .. } => {}
            SlotState::FailedPermanent { ref reason, .. } => {
                return Err(Fault::new("model_too_large", reason.clone()));
            }
        }
        let mut os = OsBudget::new(os_available_bytes);
        self.try_start_load(model_id, true, now_ms, &mut os, &mut actions)?;
        Ok(actions)
    }

    /// Control-plane `POST /vf/v1/models/{id}/unload`.
    pub fn request_manual_unload(
        &mut self,
        model_id: &str,
        drain: bool,
        now_ms: u64,
        mut os_available_bytes: u64,
    ) -> Result<Vec<Action>> {
        let Some(slot) = self.slots.get_mut(model_id) else {
            return Err(Fault::new(
                "model_not_found",
                format!("Model `{model_id}` is not configured"),
            ));
        };
        if slot.spec.pinned {
            return Err(Fault::new(
                "pinned_capacity",
                format!("Model `{model_id}` is pinned and cannot be unloaded"),
            ));
        }
        slot.manual_load_pending = false;
        let mut actions = Vec::new();
        match &mut slot.state {
            SlotState::Evicting { .. } => {
                if let Some(action) = Self::retry_eviction(model_id, &mut slot.state) {
                    actions.push(action);
                }
                return Ok(actions);
            }
            SlotState::Cold | SlotState::FailedTransient { .. } => {
                return Ok(actions);
            }
            SlotState::FailedPermanent { .. } => {
                slot.state = SlotState::Cold;
                return Ok(actions);
            }
            SlotState::Loading {
                generation, op_id, ..
            } => {
                if !drain {
                    return Err(Fault::new(
                        "model_busy",
                        format!("Model `{model_id}` is currently loading"),
                    ));
                }
                let generation = *generation;
                let op_id = *op_id;
                slot.state = SlotState::Cold;
                actions.push(Action::AbortLoad {
                    model_id: model_id.to_owned(),
                    generation,
                    op_id,
                });
            }
            SlotState::Loaded {
                generation,
                draining_for_evict,
                resident_wired,
                resident_peak,
                ..
            } => {
                if slot.active_lanes > 0
                    || slot.admitted_inflight > 0
                    || !slot.suspended_origins.is_empty()
                {
                    if !drain {
                        return Err(Fault::new(
                            "model_busy",
                            format!("Model `{model_id}` has active or suspended lanes"),
                        ));
                    }
                    *draining_for_evict = true;
                    slot.manual_unload_drain = true;
                    actions.push(Action::TightenStallLimit {
                        model_id: model_id.to_owned(),
                        stall_limit_ms: self.config.max_stall_ms.min(DRAINING_STALL_CAP_MS),
                    });
                } else {
                    let generation = *generation;
                    let releasing_wired = *resident_wired;
                    let releasing_peak = *resident_peak;
                    self.next_op_id += 1;
                    let op_id = self.next_op_id;
                    slot.state = SlotState::Evicting {
                        generation,
                        op_id,
                        target_model: None,
                        barrier_error: None,
                        retrying: false,
                        releasing_wired,
                        releasing_peak,
                    };
                    actions.push(Action::EvictL2 {
                        model_id: model_id.to_owned(),
                        generation,
                        op_id,
                        target_model: None,
                    });
                }
            }
        }
        self.schedule(now_ms, &mut os_available_bytes, &mut actions);
        Ok(actions)
    }

    fn retry_eviction(model_id: &str, state: &mut SlotState) -> Option<Action> {
        let SlotState::Evicting {
            generation, op_id, target_model, barrier_error: Some(_), retrying,
            ..
        } = state else {
            return None;
        };
        if *retrying {
            return None;
        }
        *retrying = true;
        Some(Action::EvictL2 {
            model_id: model_id.to_owned(),
            generation: *generation,
            op_id: *op_id,
            target_model: target_model.clone(),
        })
    }

    /// Periodic virtual-clock tick: timeouts, orphan grace expiry, passive OS memory
    /// pressure unloading, idle TTL expiry, anti-starvation draining, and queue scheduling.
    pub fn tick(
        &mut self,
        now_ms: u64,
        mut os_available_bytes: u64,
        memory_pressure_level: u64,
    ) -> Vec<Action> {
        let mut actions = Vec::new();
        self.expire_deadlines(now_ms, &mut actions);
        self.handle_passive_os_pressure(
            now_ms,
            &mut os_available_bytes,
            memory_pressure_level,
            &mut actions,
        );
        self.expire_idle_ttls(now_ms, &mut actions);
        self.schedule_ready(now_ms, &mut os_available_bytes, &mut actions);
        actions.extend(self.slots.iter_mut().filter_map(|(model_id, slot)| {
            Self::retry_eviction(model_id, &mut slot.state)
        }));
        actions
    }

    fn expire_timeouts(&mut self, now_ms: u64, actions: &mut Vec<Action>) {
        // Check every Loading slot (including manual loads / preloads with empty request queues).
        let slot_ids: Vec<String> = self.slots.keys().cloned().collect();
        for model_id in slot_ids {
            let loading_info = match &self.slots[&model_id].state {
                SlotState::Loading {
                    started_at_ms,
                    generation,
                    op_id,
                    ..
                } => Some((
                    *started_at_ms,
                    *generation,
                    *op_id,
                    self.slots[&model_id].spec.load_timeout_ms,
                )),
                _ => None,
            };
            if let Some((load_started, generation, op_id, load_timeout)) = loading_info {
                if now_ms.saturating_sub(load_started) >= load_timeout {
                    let slot = self.slots.get_mut(&model_id).unwrap();
                    slot.state = SlotState::Cold;
                    slot.manual_load_pending = false;
                    if self.directed_target.as_deref() == Some(model_id.as_str()) {
                        self.directed_target = None;
                    }
                    actions.push(Action::AbortLoad {
                        model_id: model_id.clone(),
                        generation,
                        op_id,
                    });
                    self.reject_model_queue_with_retry(
                        &model_id,
                        "load_timeout",
                        "Model load exceeded load_timeout_ms",
                        true,
                        Some(5),
                        FaultStage::ModelLoad,
                        actions,
                    );
                    continue;
                }
            }
            let mut expired_waiter = false;
            let blocked = self.slots.get(&model_id).and_then(|slot| slot.blocked_shortfall);
            if let Some(queue) = self.queues.get_mut(&model_id) {
                let mut i = 0;
                while i < queue.len() {
                    if now_ms.saturating_sub(queue[i].enqueued_at_ms) >= queue[i].queue_wait_timeout_ms {
                        expired_waiter = true;
                        let entry = queue.remove(i).unwrap();
                        self.queued_count -= 1;
                        self.queued_bytes = self.queued_bytes.saturating_sub(entry.payload_bytes);
                        let message = match blocked {
                            Some(shortfall) => format!("Request timed out waiting in queue ({shortfall})"),
                            None => "Request timed out waiting in queue".into(),
                        };
                        actions.push(Action::Reject {
                            ticket_id: entry.ticket_id,
                            code: "queue_timeout",
                            message,
                            retryable: true,
                            retry_after_seconds: Some(5),
                            stage: FaultStage::QueueWait,
                        });
                    } else {
                        i += 1;
                    }
                }
            }
            if expired_waiter && self.queues[&model_id].is_empty() {
                self.os_unsolvable_watch.remove(&model_id);
            }
            if expired_waiter
                && self.queues[&model_id].is_empty()
                && let SlotState::Loading {
                    generation,
                    op_id,
                    from_manual_load: false,
                    ..
                } = self.slots[&model_id].state
            {
                self.slots.get_mut(&model_id).unwrap().state = SlotState::Cold;
                actions.push(Action::AbortLoad {
                    model_id: model_id.clone(),
                    generation,
                    op_id,
                });
            }
            if expired_waiter
                && self.queues[&model_id].is_empty()
                && self.directed_target.as_deref() == Some(model_id.as_str())
            {
                self.directed_target = None;
            }
        }
    }

    fn expire_orphan_loads(&mut self, now_ms: u64, actions: &mut Vec<Action>) {
        let mut to_abort = Vec::new();
        for (model_id, slot) in &self.slots {
            if let SlotState::Loading {
                generation,
                op_id,
                orphan_grace_until_ms: Some(deadline),
                ..
            } = slot.state
                && now_ms >= deadline
            {
                to_abort.push((model_id.clone(), generation, op_id));
            }
        }
        for (model_id, generation, op_id) in to_abort {
            if let Some(slot) = self.slots.get_mut(&model_id) {
                slot.state = SlotState::Cold;
                actions.push(Action::AbortLoad {
                    model_id,
                    generation,
                    op_id,
                });
            }
        }
    }

    fn set_snapshots_paused(&mut self, paused: bool) {
        if self.snapshots_paused != paused {
            self.snapshots_paused = paused;
            self.host.pause_snapshots(paused);
        }
    }

    fn any_loading(&self) -> bool {
        self.slots
            .values()
            .any(|slot| matches!(slot.state, SlotState::Loading { .. }))
    }

    /// Release the device allocator's idle buffers subject to cooldown (or unconditionally when
    /// `force` is true). Active text lanes on the device thread do not block L0a reclamation,
    /// while concurrent external lanes or background model loads skip L0a for cross-thread safety.
    fn release_device_cache_if_cooled(
        &mut self,
        now_ms: u64,
        os: &mut OsBudget,
        force: bool,
    ) -> bool {
        if self.external_lanes > 0 || self.any_loading() {
            return false;
        }
        if !force
            && let Some(last_ms) = self.last_device_cache_reclaim_ms
            && now_ms.saturating_sub(last_ms) < DEVICE_CACHE_RECLAIM_COOLDOWN_MS
        {
            return false;
        }
        self.last_device_cache_reclaim_ms = Some(now_ms);
        match self.host.release_device_cache() {
            Some(raw_sample) => {
                os.apply_raw_sample(raw_sample);
                self.os_available_bytes = os.available;
                true
            }
            None => false,
        }
    }

    /// Free host memory until `target_os` bytes are available: L0a device allocator cache first,
    /// then pause and reclaim L0b in-memory snapshots. Prefers the live OS resample over logical
    /// byte addition whenever `HostMemory` supplies one.
    fn free_host(&mut self, target_os: u64, now_ms: u64, os: &mut OsBudget) -> u64 {
        self.release_device_cache_if_cooled(now_ms, os, false);
        let short = target_os.saturating_sub(os.available);
        if short > 0 {
            self.set_snapshots_paused(true);
            let (freed, sample) = self.host.reclaim_snapshots(short);
            match sample {
                Some(raw_sample) => os.apply_raw_sample(raw_sample),
                None => os.add_logical(freed),
            }
            self.os_available_bytes = os.available;
        }
        target_os.saturating_sub(os.available)
    }

    fn any_waiter_blocked_on_os(&self, os_available_bytes: u64) -> bool {
        for (model_id, slot) in &self.slots {
            let has_waiter = self.queues.get(model_id).is_some_and(|q| !q.is_empty());
            if !has_waiter && !slot.manual_load_pending {
                continue;
            }
            let mem = match slot.state {
                SlotState::Loaded {
                    draining_for_evict: false,
                    ..
                } => {
                    let Some(front) = self.queues.get(model_id).and_then(VecDeque::front) else {
                        continue;
                    };
                    self.queued_memory(front)
                }
                SlotState::Cold | SlotState::FailedTransient { .. } => {
                    self.load_envelope(&slot.spec)
                }
                _ => continue,
            };
            if self.shortfall(mem.wired, mem.peak, mem.peak, os_available_bytes).2 > 0 {
                return true;
            }
        }
        false
    }

    fn maybe_resume_snapshots(&mut self, os_available_bytes: u64) {
        self.os_deficit_active = os_available_bytes < self.config.budget.os_reserve_bytes;
        let os_admission_blocked = self.any_waiter_blocked_on_os(os_available_bytes);
        if !self.os_deficit_active && self.last_pressure_level <= 1 && !os_admission_blocked {
            self.set_snapshots_paused(false);
        }
    }

    fn handle_passive_os_pressure(
        &mut self,
        now_ms: u64,
        os_available_bytes: &mut u64,
        memory_pressure_level: u64,
        actions: &mut Vec<Action>,
    ) {
        self.last_pressure_level = memory_pressure_level;
        let deficit = self
            .config
            .budget
            .os_reserve_bytes
            .saturating_sub(*os_available_bytes);
        self.os_deficit_active = deficit > 0;
        if deficit == 0 && memory_pressure_level <= 1 {
            return;
        }
        // In-memory snapshots stop capturing until the pressure and OS blocks end, so a capture
        // never refills memory that the next tick has to clear again.
        self.set_snapshots_paused(true);
        let mut os = OsBudget::new(*os_available_bytes);
        let short = if deficit > 0 {
            let remaining = self.free_host(
                self.config.budget.os_reserve_bytes,
                now_ms,
                &mut os,
            );
            *os_available_bytes = os.available;
            self.os_deficit_active = remaining > 0;
            remaining
        } else if memory_pressure_level >= CRITICAL_PRESSURE {
            // Critical pressure with the reserve still free: every snapshot goes, then the
            // device cache, before any model.
            let (freed, sample) = self.host.clear_snapshots();
            match sample {
                Some(live) => os.apply_raw_sample(live),
                None => os.add_logical(freed),
            }
            self.os_available_bytes = os.available;
            let before = os.available;
            let relieved = freed > 0
                || (self.release_device_cache_if_cooled(now_ms, &mut os, false)
                    && os.available > before);
            *os_available_bytes = os.available;
            if relieved { 0 } else { 1 }
        } else {
            // A warning with the reserve free keeps the snapshots and only stops new ones.
            return;
        };
        if short == 0 {
            return;
        }
        let (l1_ids, l2_ids) = self.plan_passive_pressure_reclaim(short, now_ms);
        if !l1_ids.is_empty() || !l2_ids.is_empty() {
            self.passive_evictions += (l1_ids.len() + l2_ids.len()) as u64;
            self.dispatch_evictions(l1_ids, l2_ids, None, false, actions);
        }
    }

    fn plan_passive_pressure_reclaim(&self, need_bytes: u64, _now_ms: u64) -> (Vec<String>, Vec<String>) {
        let mut reclaimed = 0u64;
        let mut l1 = Vec::new();
        let mut l1_candidates: Vec<(&String, bool, u64, u64)> = self
            .slots
            .iter()
            .filter_map(|(id, slot)| {
                if let SlotState::Loaded { tier, .. } = slot.state
                    && slot.pending_l1_op.is_none()
                {
                    let l1_bytes = Self::reclaimable_l1_bytes(slot, tier, false);
                    if l1_bytes == 0 {
                        return None;
                    }
                    Some((id, !slot.is_idle(), slot.last_used_ms, l1_bytes))
                } else {
                    None
                }
            })
            .collect();
        l1_candidates.sort_by_key(|&(_, busy, last_used, _)| (busy, last_used));
        for (id, _, _, bytes) in l1_candidates {
            if reclaimed >= need_bytes {
                break;
            }
            l1.push(id.clone());
            reclaimed = reclaimed.saturating_add(bytes);
        }
        if reclaimed >= need_bytes {
            return (l1, Vec::new());
        }
        let mut l2 = Vec::new();
        let mut l2_candidates: Vec<(&String, u64, u64)> = self
            .slots
            .iter()
            .filter_map(|(id, slot)| {
                if let SlotState::Loaded {
                    resident_wired,
                    resident_peak,
                    ..
                } = slot.state
                    && (resident_wired > 0 || resident_peak > 0)
                    && slot.is_idle()
                    && !slot.spec.pinned
                    // A model with queued requests loads again on the next admission pass, so
                    // evicting it frees nothing and only stalls its queue.
                    && self.queues.get(id).is_none_or(VecDeque::is_empty)
                {
                    Some((id, slot.last_used_ms, resident_peak))
                } else {
                    None
                }
            })
            .collect();
        l2_candidates.sort_by_key(|&(_, last_used, _)| last_used);
        for (id, _, bytes) in l2_candidates {
            if reclaimed >= need_bytes {
                break;
            }
            l2.push(id.clone());
            reclaimed = reclaimed.saturating_add(bytes);
        }
        l1.retain(|id| !l2.contains(id));
        (l1, l2)
    }

    fn expire_idle_ttls(&mut self, now_ms: u64, actions: &mut Vec<Action>) {
        let expired: Vec<String> = self
            .slots
            .iter()
            .filter_map(|(id, slot)| {
                if slot.spec.idle_ttl_ms > 0
                    && !slot.spec.pinned
                    && slot.is_idle()
                    && self.queues.get(id).is_none_or(VecDeque::is_empty)
                    && matches!(slot.state, SlotState::Loaded { .. })
                    && now_ms.saturating_sub(slot.last_used_ms) >= slot.spec.idle_ttl_ms
                {
                    Some(id.clone())
                } else {
                    None
                }
            })
            .collect();
        self.dispatch_evictions(Vec::new(), expired, None, false, actions);
    }

    fn unlatch_obsolete_drains(
        &mut self,
        now_ms: u64,
        os_available_bytes: u64,
        actions: &mut Vec<Action>,
    ) {
        if self.directed_target.is_some() {
            return;
        }
        let any_aged_starved = self.queues.iter().any(|(model_id, queue)| {
            let Some(head) = queue.front() else {
                return false;
            };
            let Some(slot) = self.slots.get(model_id) else {
                return false;
            };
            if now_ms.saturating_sub(head.aging_at_ms) < slot.spec.switch_aging_ms {
                return false;
            }
            match slot.state {
                SlotState::Cold | SlotState::FailedTransient { .. } => true,
                SlotState::Loaded {
                    draining_for_evict: false,
                    ..
                } => {
                    let memory = self.queued_memory(head);
                    !self.can_allocate(memory.wired, memory.peak, memory.peak, os_available_bytes)
                }
                _ => false,
            }
        });
        if any_aged_starved {
            return;
        }
        let restore_ms = self.config.max_stall_ms;
        for (model_id, slot) in &mut self.slots {
            if !slot.manual_unload_drain
                && let SlotState::Loaded {
                    draining_for_evict, ..
                } = &mut slot.state
                && *draining_for_evict
            {
                *draining_for_evict = false;
                actions.push(Action::RestoreStallLimit {
                    model_id: model_id.clone(),
                    stall_limit_ms: restore_ms,
                });
            }
        }
    }

    fn schedule(&mut self, now_ms: u64, os_available_bytes: &mut u64, actions: &mut Vec<Action>) {
        self.expire_deadlines(now_ms, actions);
        self.schedule_ready(now_ms, os_available_bytes, actions);
    }

    fn schedule_ready(
        &mut self,
        now_ms: u64,
        os_available_bytes: &mut u64,
        actions: &mut Vec<Action>,
    ) {
        let mut os = OsBudget::new(*os_available_bytes);
        os.commit(self.inflight_unmaterialized_os_peak());
        self.schedule_ready_with_os(now_ms, &mut os, actions);
        *os_available_bytes = os.available;
    }

    fn schedule_ready_with_os(
        &mut self,
        now_ms: u64,
        os: &mut OsBudget,
        actions: &mut Vec<Action>,
    ) {
        self.refresh_cross_model_yield(now_ms);
        self.refresh_resume_priority(now_ms);
        self.os_available_bytes = os.available;
        // Every round records again what memory blocks now.
        self.last_shortfall = None;
        for slot in self.slots.values_mut() {
            slot.blocked_shortfall = None;
        }
        // 0. If the starved model that triggered draining cancelled, unlatch warm drains.
        self.unlatch_obsolete_drains(now_ms, os.available, actions);

        // 1. Prioritize a directed reservation target BEFORE admitting unrelated warm queues
        //    so bystander warm models cannot hijack headroom freed by L2 eviction.
        if let Some(target) = self.directed_target.clone() {
            let head_info = self
                .queues
                .get(&target)
                .and_then(VecDeque::front)
                .map(|entry| (entry.ticket_id, entry.aging_at_ms));
            let waiting = head_info.is_some();
            let manual = self
                .slots
                .get(&target)
                .is_some_and(|slot| slot.manual_load_pending);
            if !waiting && !manual {
                self.directed_target = None;
                self.unlatch_obsolete_drains(now_ms, os.available, actions);
            } else if matches!(
                self.slots.get(&target).map(|s| &s.state),
                Some(SlotState::Cold | SlotState::FailedTransient { .. })
            ) {
                let load_res = self.try_start_load(
                    &target,
                    manual && !waiting,
                    now_ms,
                    os,
                    actions,
                );
                if load_res.is_err() && !self.any_evicting() {
                    if let Some((head_ticket_id, head_enqueued_ms)) = head_info {
                        self.handle_blocked_cold_model(
                            &target,
                            head_ticket_id,
                            head_enqueued_ms,
                            now_ms,
                            os,
                            actions,
                        );
                    }
                    if !self.any_evicting() && !self.any_draining() {
                        if !self.queues.get(&target).is_some_and(|q| !q.is_empty())
                            && let Some(slot) = self.slots.get_mut(&target)
                        {
                            slot.manual_load_pending = false;
                        }
                        if self.directed_target.as_deref() == Some(target.as_str()) {
                            self.directed_target = None;
                        }
                    }
                }
            }
        }

        // 2. Admit queued requests for already-Loaded, non-draining models.
        //    When a directed target is still waiting to load, do not let other models grab
        //    fresh lane headroom until the directed handoff starts loading.
        self.admit_ready_queues(now_ms, os, actions);

        if self.directed_target.is_some() && !self.any_evicting() && !self.any_draining() {
            self.directed_target = None;
        }
        if self.directed_target.is_some() {
            self.maybe_resume_snapshots(os.available);
            return;
        }

        // 3. Consider Cold models with waiting requests (or pending manual load) in oldest-head order.
        //    When a bounded resume-priority window is active after evicting a bystander for a
        //    suspended lane, defer new cold loads so the coordinator can resume the suspended lane
        //    first; the window expires automatically (Fail-Open).
        if self.resume_priority_for.is_none() {
            let mut waiting_cold: Vec<(u64, Option<u64>, String, bool)> = self
                .queues
                .iter()
                .filter_map(|(model_id, queue)| {
                    let head = queue.front()?;
                    let slot = self.slots.get(model_id)?;
                    match slot.state {
                        SlotState::Cold => {
                            Some((head.aging_at_ms, Some(head.ticket_id), model_id.clone(), false))
                        }
                        SlotState::FailedTransient { retry_after_ms, .. }
                            if now_ms >= retry_after_ms =>
                        {
                            Some((head.aging_at_ms, Some(head.ticket_id), model_id.clone(), false))
                        }
                        _ => None,
                    }
                })
                .collect();
            for (model_id, slot) in &self.slots {
                if slot.manual_load_pending
                    && !waiting_cold.iter().any(|(_, _, id, _)| id == model_id)
                    && matches!(slot.state, SlotState::Cold | SlotState::FailedTransient { .. })
                {
                    waiting_cold.push((now_ms, None, model_id.clone(), true));
                }
            }
            waiting_cold.sort_by_key(|(ts, _, _, _)| *ts);

            for (head_enqueued_ms, head_ticket_id, model_id, is_manual) in waiting_cold {
                if self
                    .try_start_load(&model_id, is_manual, now_ms, os, actions)
                    .is_ok()
                {
                    self.os_unsolvable_watch.remove(&model_id);
                    continue;
                }
                // If we cannot load immediately and no eviction is already in flight, check
                // anti-starvation aging and L3 fast-fail exhaustion.
                if !is_manual
                    && let Some(ticket_id) = head_ticket_id
                {
                    self.handle_blocked_cold_model(
                        &model_id,
                        ticket_id,
                        head_enqueued_ms,
                        now_ms,
                        os,
                        actions,
                    );
                }
            }
        }
        self.reclaim_for_suspended_lanes(now_ms, os, actions);
        self.maybe_resume_snapshots(os.available);
    }

    /// Reclaim idle bystander models via normal `plan_evictions` when a loaded slot holds
    /// suspended lanes that cannot resume under current free headroom and no load or eviction
    /// is in flight. Keeps `try_admit_resume` pure (never emitting `EvictL2` directly).
    fn reclaim_for_suspended_lanes(
        &mut self,
        now_ms: u64,
        os: &mut OsBudget,
        actions: &mut Vec<Action>,
    ) {
        if self.any_evicting() || self.any_loading() || self.directed_target.is_some() {
            return;
        }
        let mut candidates: Vec<(u64, String, Memory, bool)> = self
            .slots
            .iter()
            .filter_map(|(id, slot)| {
                if !matches!(slot.state, SlotState::Loaded { .. }) {
                    return None;
                }
                if self
                    .cross_model_yield
                    .as_ref()
                    .is_some_and(|lease| lease.target_model != *id)
                {
                    return None;
                }
                if self.has_same_model_pressured_waiter(id, now_ms, 0) {
                    return None;
                }
                let (origin_ms, need_mem) = slot.oldest_suspended_need()?;
                let ignore_residency = slot.manual_unload_drain
                    || now_ms.saturating_sub(origin_ms) >= slot.spec.switch_aging_ms;
                Some((origin_ms, id.clone(), need_mem, ignore_residency))
            })
            .collect();
        candidates.sort_by(|a, b| (a.0, &a.1).cmp(&(b.0, &b.1)));
        for (_, model_id, need_mem, ignore_residency) in candidates {
            if self.can_allocate(need_mem.wired, need_mem.peak, need_mem.peak, os.available) {
                continue;
            }
            let (nw, np, nos) =
                self.shortfall(need_mem.wired, need_mem.peak, need_mem.peak, os.available);
            if let Some((l1, l2)) = self.plan_evictions_inner(
                Some(&model_id),
                nw,
                np,
                nos,
                now_ms,
                ignore_residency,
                true,
                false,
            ) && (!l1.is_empty() || !l2.is_empty())
            {
                if !l2.is_empty() {
                    self.resume_priority_for = Some((
                        model_id.clone(),
                        now_ms.saturating_add(CROSS_MODEL_YIELD_LEASE_MS),
                    ));
                }
                self.dispatch_evictions(l1, l2, None, false, actions);
                break;
            }
        }
    }

    fn handle_blocked_cold_model(
        &mut self,
        model_id: &str,
        head_ticket_id: u64,
        head_enqueued_ms: u64,
        now_ms: u64,
        os: &mut OsBudget,
        actions: &mut Vec<Action>,
    ) {
        let aging = self.slots[model_id].spec.switch_aging_ms;
        let need_mem = self.load_envelope(&self.slots[model_id].spec);
        if now_ms.saturating_sub(head_enqueued_ms) >= aging {
            self.trigger_draining_for_starved_model(
                model_id,
                need_mem,
                now_ms,
                os.available,
                actions,
            );
        }
        if !self.any_evicting() && !self.any_draining() {
            if let Some(shortfall) = self.check_l3_fast_fail_for(
                model_id,
                head_ticket_id,
                need_mem,
                now_ms,
                os,
                false,
            ) {
                self.reject_model_queue_with_retry(
                    model_id,
                    "memory_pressure",
                    &format!(
                        "Insufficient host memory after exhausting admission recovery ({shortfall})"
                    ),
                    false,
                    None,
                    FaultStage::L3Exhausted,
                    actions,
                );
                if let Some(slot) = self.slots.get_mut(model_id) {
                    slot.manual_load_pending = false;
                }
            } else if self.can_allocate(
                need_mem.wired,
                need_mem.peak,
                need_mem.peak,
                os.available,
            ) {
                self.os_unsolvable_watch.remove(model_id);
                self.start_load_flight(
                    model_id,
                    need_mem,
                    false,
                    now_ms,
                    os,
                    actions,
                );
            }
        }
    }

    fn admit_ready_queues(
        &mut self,
        now_ms: u64,
        os: &mut OsBudget,
        actions: &mut Vec<Action>,
    ) {
        let ready_models: Vec<String> = self
            .slots
            .iter()
            .filter_map(|(id, slot)| {
                if self
                    .directed_target
                    .as_deref()
                    .is_some_and(|target| target != id.as_str())
                {
                    return None;
                }
                if matches!(
                    slot.state,
                    SlotState::Loaded {
                        draining_for_evict: false,
                        ..
                    }
                ) && self.queues.get(id).is_some_and(|q| !q.is_empty())
                {
                    Some(id.clone())
                } else {
                    None
                }
            })
            .collect();

        for model_id in ready_models {
            if self
                .directed_target
                .as_deref()
                .is_some_and(|target| target != model_id.as_str())
            {
                continue;
            }
            if !matches!(
                self.slots.get(&model_id).map(|s| &s.state),
                Some(SlotState::Loaded {
                    draining_for_evict: false,
                    ..
                })
            ) {
                continue;
            }
            let mut l3_cascading = false;
            loop {
                if self.grants.len() + self.external_lanes >= self.config.budget.max_active_lanes {
                    break;
                }
                let Some(front) = self.queues.get(&model_id).and_then(VecDeque::front) else {
                    break;
                };
                let ticket_id = front.ticket_id;
                let keep_target_vision = front.vision_bytes > 0;
                let vision_bytes = self.queued_vision_bytes(front);
                let lane_mem = Self::with_vision_memory(front.lane_memory, vision_bytes);
                let enqueued_at_ms = front.enqueued_at_ms;
                let aging_at_ms = front.aging_at_ms;
                // Newer arrivals on the same model yield to older suspended lanes.
                if let Some(oldest_suspended) = self
                    .slots
                    .get(&model_id)
                    .and_then(ModelSlot::oldest_suspended_ms)
                    && enqueued_at_ms > oldest_suspended
                {
                    break;
                }
                if !self.can_allocate_reclaiming(
                    lane_mem.wired,
                    lane_mem.peak,
                    lane_mem.peak,
                    now_ms,
                    os,
                ) {
                    self.record_shortfall(&model_id, lane_mem, os.available);
                    let mut recovered_after_recheck = false;
                    if !self.any_evicting() {
                        // Try freeing idle models first, and if blocked by active warm lanes past
                        // aging threshold, enter directed draining for starved ready models such as
                        // `StagedStreaming` MOSS.
                        let (nw, np, nos) = self.shortfall(
                            lane_mem.wired,
                            lane_mem.peak,
                            lane_mem.peak,
                            os.available,
                        );
                        let ignore_residency = self.waiter_aged_for(&model_id, now_ms);
                        if let Some((l1, l2)) = self.plan_evictions_inner(
                            Some(&model_id),
                            nw,
                            np,
                            nos,
                            now_ms,
                            ignore_residency,
                            false,
                            keep_target_vision,
                        ) {
                            self.os_unsolvable_watch.remove(&model_id);
                            self.directed_target = Some(model_id.clone());
                            self.dispatch_evictions(l1, l2, Some(model_id.clone()), keep_target_vision, actions);
                        } else {
                            let aging = self.slots[&model_id].spec.switch_aging_ms;
                            if now_ms.saturating_sub(aging_at_ms) >= aging {
                                self.trigger_draining_for_starved_model(
                                    &model_id,
                                    lane_mem,
                                    now_ms,
                                    os.available,
                                    actions,
                                );
                            }
                            if !self.any_evicting() && !self.any_draining() {
                                if let Some(shortfall) = self.check_l3_fast_fail_for(
                                    &model_id,
                                    ticket_id,
                                    lane_mem,
                                    now_ms,
                                    os,
                                    l3_cascading,
                                ) {
                                    let entry = self
                                        .queues
                                        .get_mut(&model_id)
                                        .unwrap()
                                        .pop_front()
                                        .unwrap();
                                    self.queued_count -= 1;
                                    self.queued_bytes =
                                        self.queued_bytes.saturating_sub(entry.payload_bytes);
                                    actions.push(Action::Reject {
                                        ticket_id: entry.ticket_id,
                                        code: "memory_pressure",
                                        message: format!(
                                            "Insufficient host memory after exhausting admission recovery ({shortfall})"
                                        ),
                                        retryable: false,
                                        retry_after_seconds: None,
                                        stage: FaultStage::L3Exhausted,
                                    });
                                    if shortfall.wired == 0
                                        && shortfall.peak == 0
                                        && shortfall.os > 0
                                    {
                                        l3_cascading = true;
                                    }
                                    continue;
                                } else if self.can_allocate(
                                    lane_mem.wired,
                                    lane_mem.peak,
                                    lane_mem.peak,
                                    os.available,
                                ) {
                                    recovered_after_recheck = true;
                                }
                            }
                        }
                    }
                    if !recovered_after_recheck {
                        break;
                    }
                }
                l3_cascading = false;
                self.os_unsolvable_watch.remove(&model_id);
                let entry = self.queues.get_mut(&model_id).unwrap().pop_front().unwrap();
                if self.directed_target.as_deref() == Some(model_id.as_str()) {
                    self.directed_target = None;
                }
                self.clear_cross_model_yield_for(&model_id);
                self.queued_count -= 1;
                self.queued_bytes = self.queued_bytes.saturating_sub(entry.payload_bytes);
                os.commit(lane_mem.peak);
                self.os_available_bytes = os.available;
                let slot = self.slots.get_mut(&model_id).unwrap();
                let generation = slot.generation;
                slot.admitted_inflight += 1;
                slot.served_since_load += 1;
                slot.last_used_ms = now_ms;

                self.next_grant_id += 1;
                let grant_id = self.next_grant_id;
                self.reserved_lane_wired = self.reserved_lane_wired.saturating_add(lane_mem.wired);
                self.reserved_lane_peak = self.reserved_lane_peak.saturating_add(lane_mem.peak);
                self.grants.insert(
                    grant_id,
                    ActiveGrant {
                        model_id: model_id.clone(),
                        generation,
                        memory: lane_mem,
                        vision_bytes,
                        may_load_vision: entry.vision_bytes > 0,
                        active_on_device: false,
                        enqueued_at_ms: entry.enqueued_at_ms,
                    },
                );
                actions.push(Action::Admit(AdmittedGrant {
                    ticket_id: entry.ticket_id,
                    grant_id,
                    model_id: model_id.clone(),
                    generation,
                    lane_memory: entry.lane_memory,
                }));
            }
        }
    }

    fn load_envelope(&self, spec: &ModelSpec) -> Memory {
        if let Some(slot) = self.slots.get(&spec.id)
            && slot.effective_residency == ResidencyMode::StagedStreaming
        {
            return Memory::default();
        }
        if let Some(cal) = self.registry.calibration_for(spec) {
            Memory {
                wired: cal.load_peak_wired_bytes.max(spec.load_peak_wired_bytes),
                peak: cal.load_peak_bytes.max(spec.load_peak_bytes),
            }
        } else {
            spec.load_peak_memory()
        }
    }

    /// Record what blocks `model_id` from taking `memory`, for its queue timeouts and the
    /// metrics.
    fn record_shortfall(&mut self, model_id: &str, memory: Memory, os_available: u64) {
        let (wired, peak, os) = self.shortfall(memory.wired, memory.peak, memory.peak, os_available);
        let shortfall = Shortfall { wired, peak, os, os_available };
        if let Some(slot) = self.slots.get_mut(model_id) {
            slot.blocked_shortfall = Some(shortfall);
        }
        self.last_shortfall = Some(shortfall);
    }

    fn try_start_load(
        &mut self,
        model_id: &str,
        from_manual_load: bool,
        now_ms: u64,
        os: &mut OsBudget,
        actions: &mut Vec<Action>,
    ) -> Result<()> {
        let spec = self.slots[model_id].spec.clone();
        let env = self.load_envelope(&spec);
        if self.can_allocate_reclaiming(
            env.wired,
            env.peak,
            env.peak,
            now_ms,
            os,
        ) {
            self.os_unsolvable_watch.remove(model_id);
            self.start_load_flight(
                model_id,
                env,
                from_manual_load,
                now_ms,
                os,
                actions,
            );
            return Ok(());
        }
        if !from_manual_load && self.queues.get(model_id).is_some_and(|queue| !queue.is_empty()) {
            self.record_shortfall(model_id, env, os.available);
        }
        // Only one set of evictions at a time to avoid over-eviction.
        if self.any_evicting() {
            return Err(Fault::new("memory_pressure", "Eviction already in progress"));
        }
        let (nw, np, nos) = self.shortfall(env.wired, env.peak, env.peak, os.available);
        let ignore_residency = !from_manual_load && self.waiter_aged_for(model_id, now_ms);
        if let Some((l1_ids, l2_ids)) =
            self.plan_evictions(Some(model_id), nw, np, nos, now_ms, ignore_residency)
        {
            self.os_unsolvable_watch.remove(model_id);
            if from_manual_load
                && let Some(slot) = self.slots.get_mut(model_id)
            {
                slot.manual_load_pending = true;
            }
            self.directed_target = Some(model_id.to_owned());
            self.dispatch_evictions(l1_ids, l2_ids, Some(model_id.to_owned()), false, actions);
            return Ok(());
        }
        Err(Fault::new(
            "memory_pressure",
            "Insufficient idle headroom to load model now",
        ))
    }

    fn start_load_flight(
        &mut self,
        model_id: &str,
        env: Memory,
        from_manual_load: bool,
        now_ms: u64,
        os: &mut OsBudget,
        actions: &mut Vec<Action>,
    ) {
        os.commit(env.peak);
        self.os_available_bytes = os.available;
        let slot = self.slots.get_mut(model_id).unwrap();
        slot.manual_load_pending = false;
        slot.generation += 1;
        let generation = slot.generation;
        self.next_op_id += 1;
        let op_id = self.next_op_id;
        slot.state = SlotState::Loading {
            generation,
            op_id,
            started_at_ms: now_ms,
            progress_pct: 0,
            orphan_grace_until_ms: None,
            reserved_wired: env.wired,
            reserved_peak: env.peak,
            from_manual_load,
        };
        if self.directed_target.as_deref() == Some(model_id) {
            self.directed_target = None;
        }
        actions.push(Action::StartLoad {
            model_id: model_id.to_owned(),
            generation,
            op_id,
            target_wired: env.wired,
            target_peak: env.peak,
        });
    }

    fn waiter_aged_for(&self, model_id: &str, now_ms: u64) -> bool {
        let Some(slot) = self.slots.get(model_id) else {
            return false;
        };
        let Some(front) = self.queues.get(model_id).and_then(VecDeque::front) else {
            return false;
        };
        now_ms.saturating_sub(front.aging_at_ms) >= slot.spec.switch_aging_ms
    }

    fn any_draining(&self) -> bool {
        self.slots.values().any(|slot| {
            matches!(
                slot.state,
                SlotState::Loaded {
                    draining_for_evict: true,
                    ..
                }
            )
        })
    }

    fn is_internally_exhausted_for(&self, model_id: &str, nw: u64, np: u64, nos: u64) -> bool {
        // 1. Must have a memory shortfall.
        if nw == 0 && np == 0 && nos == 0 {
            return false;
        }
        // 2. Zero active grants and zero external lanes.
        if !self.grants.is_empty() || self.external_lanes > 0 {
            return false;
        }
        // 3. Zero in-flight evictions or loads.
        if self.slots.values().any(|slot| {
            matches!(slot.state, SlotState::Evicting { .. } | SlotState::Loading { .. })
                || slot.pending_l1_op.is_some()
        }) {
            return false;
        }
        let keep_target_vision = self.queues.get(model_id).and_then(VecDeque::front)
            .is_some_and(|head| head.vision_bytes > 0);
        // 4. L0a + L0b already attempted in this round (can_allocate_reclaiming ran before this).
        // When a hard wired or policy-cap shortfall exceeds the maximum globally reclaimable
        // capacity across all L1 caches and all other non-pinned models (ignoring min_residency),
        // the request is immediately unsolvable even if some L1 or non-pinned models remain.
        if nw > 0 || np > 0 {
            let mut max_reclaim_w = 0u64;
            let mut max_reclaim_p = 0u64;
            for (id, slot) in &self.slots {
                if let SlotState::Loaded {
                    tier,
                    resident_wired,
                    resident_peak,
                    ..
                } = slot.state
                {
                    let l1 = if slot.pending_l1_op.is_none() {
                        Self::reclaimable_l1_bytes(slot, tier, keep_target_vision && id == model_id)
                    } else {
                        0
                    };
                    if id != model_id && !slot.spec.pinned {
                        max_reclaim_w = max_reclaim_w.saturating_add(resident_wired.max(l1));
                        max_reclaim_p = max_reclaim_p.saturating_add(resident_peak.max(l1));
                    } else {
                        max_reclaim_w = max_reclaim_w.saturating_add(l1);
                        max_reclaim_p = max_reclaim_p.saturating_add(l1);
                    }
                }
            }
            if nw > max_reclaim_w || np > max_reclaim_p {
                return true;
            }
        }
        // 5. L1 completely empty across all loaded models.
        let any_l1 = self.slots.iter().any(|(id, slot)| {
            matches!(slot.state, SlotState::Loaded { tier, .. }
                if slot.pending_l1_op.is_none() && Self::reclaimable_l1_bytes(slot, tier, keep_target_vision && id == model_id) > 0)
        });
        if any_l1 {
            return false;
        }
        // 6. Globally no other non-pinned unloadable model (regardless of min_residency).
        let any_unloadable_other = self.slots.iter().any(|(id, slot)| {
            id != model_id
                && !slot.spec.pinned
                && matches!(
                    slot.state,
                    SlotState::Loaded {
                        resident_wired,
                        resident_peak,
                        ..
                    } if resident_wired > 0 || resident_peak > 0
                )
        });
        !any_unloadable_other
    }

    fn check_l3_fast_fail_for(
        &mut self,
        model_id: &str,
        head_ticket_id: u64,
        mem: Memory,
        now_ms: u64,
        os: &mut OsBudget,
        cascade_l3: bool,
    ) -> Option<Shortfall> {
        let (nw, np, nos) = self.shortfall(mem.wired, mem.peak, mem.peak, os.available);
        if !self.is_internally_exhausted_for(model_id, nw, np, nos) {
            self.os_unsolvable_watch.remove(model_id);
            return None;
        }
        // Internal hard deadlock (wired or policy cap): fast-fail immediately at 0ms.
        if nw > 0 || np > 0 {
            self.os_unsolvable_watch.remove(model_id);
            return Some(Shortfall {
                wired: nw,
                peak: np,
                os: nos,
                os_available: os.available,
            });
        }
        // Once the queue head's settle window expired and triggered L3 in this round,
        // reject remaining unsolvable entries in the same queue immediately instead of
        // restarting a fresh 5s timer per waiter.
        if cascade_l3 {
            self.os_unsolvable_watch.remove(model_id);
            return Some(Shortfall {
                wired: nw,
                peak: np,
                os: nos,
                os_available: os.available,
            });
        }
        // Pure OS shortfall: observe for OS_UNSOLVABLE_SETTLE_MS per queue head ticket,
        // resetting when the queue head changes (e.g. cancellation) or shortfall drops
        // by at least step = clamp(best / 4, 1 MiB, 64 MiB).
        let watch = self
            .os_unsolvable_watch
            .entry(model_id.to_owned())
            .or_insert(OsUnsolvableWatch {
                head_ticket_id,
                started_at_ms: now_ms,
                best_os_shortfall: nos,
            });
        if watch.head_ticket_id != head_ticket_id {
            watch.head_ticket_id = head_ticket_id;
            watch.started_at_ms = now_ms;
            watch.best_os_shortfall = nos;
            return None;
        }
        let step = (watch.best_os_shortfall / 4).clamp(1 << 20, 64 << 20);
        if watch.best_os_shortfall.saturating_sub(nos) >= step {
            watch.started_at_ms = now_ms;
            watch.best_os_shortfall = nos;
            return None;
        }
        let elapsed = now_ms.saturating_sub(watch.started_at_ms);
        let best_before = watch.best_os_shortfall;
        if elapsed < OS_UNSOLVABLE_SETTLE_MS {
            return None;
        }
        // Final L0a recheck before fast-failing.
        self.release_device_cache_if_cooled(now_ms, os, true);
        let (nw2, np2, nos2) = self.shortfall(mem.wired, mem.peak, mem.peak, os.available);
        if nw2 == 0 && np2 == 0 && nos2 == 0 {
            self.os_unsolvable_watch.remove(model_id);
            return None;
        }
        if nw2 == 0 && np2 == 0 && best_before.saturating_sub(nos2) >= step {
            if let Some(watch) = self.os_unsolvable_watch.get_mut(model_id) {
                watch.started_at_ms = now_ms;
                watch.best_os_shortfall = nos2;
            }
            return None;
        }
        self.os_unsolvable_watch.remove(model_id);
        Some(Shortfall {
            wired: nw2,
            peak: np2,
            os: nos2,
            os_available: os.available,
        })
    }

    fn trigger_draining_for_starved_model(
        &mut self,
        target_model: &str,
        need_mem: Memory,
        now_ms: u64,
        os_available_bytes: u64,
        actions: &mut Vec<Action>,
    ) {
        let (need_w, need_p, need_os) =
            self.shortfall(need_mem.wired, need_mem.peak, need_mem.peak, os_available_bytes);
        if need_w == 0 && need_p == 0 && need_os == 0 {
            return;
        }
        let pure_os = need_w == 0 && need_p == 0 && need_os > 0;
        let ignore_residency = self.waiter_aged_for(target_model, now_ms);
        // Check if already draining or evicting enough memory.
        let mut already_draining_w = 0u64;
        let mut already_draining_p = 0u64;
        for slot in self.slots.values() {
            match slot.state {
                SlotState::Loaded {
                    draining_for_evict: true,
                    resident_wired,
                    resident_peak,
                    ..
                } if slot.suspended_lanes() == 0 => {
                    already_draining_w = already_draining_w.saturating_add(resident_wired);
                    already_draining_p = already_draining_p.saturating_add(resident_peak);
                }
                SlotState::Evicting {
                    barrier_error: None,
                    releasing_wired,
                    releasing_peak,
                    ..
                } => {
                    already_draining_w = already_draining_w.saturating_add(releasing_wired);
                    already_draining_p = already_draining_p.saturating_add(releasing_peak);
                }
                _ => {}
            }
        }
        if (pure_os && already_draining_p > 0)
            || (!pure_os && already_draining_w >= need_w && already_draining_p >= need_p)
        {
            if self.directed_target.is_none() {
                self.directed_target = Some(target_model.to_owned());
            }
            return;
        }
        // Pick active non-pinned warm models that satisfied residency (unless aged)
        // and preserve the zero-progress ping-pong guard (`served_since_load > 0 || !has_waiters`).
        let mut candidates: Vec<(u64, String, u64, u64)> = self
            .slots
            .iter()
            .filter_map(|(id, slot)| {
                if id == target_model || slot.spec.pinned || slot.suspended_lanes() > 0 {
                    return None;
                }
                if let SlotState::Loaded {
                    draining_for_evict: false,
                    loaded_at_ms,
                    measured_load_ms,
                    resident_wired,
                    resident_peak,
                    ..
                } = slot.state
                {
                    if resident_wired == 0 && resident_peak == 0 {
                        return None;
                    }
                    let has_waiters = self.queues.get(id).is_some_and(|q| !q.is_empty());
                    let zero_service_expired = slot.served_since_load == 0
                        && has_waiters
                        && now_ms.saturating_sub(loaded_at_ms) >= ORPHAN_GRACE_MS;
                    if slot.served_since_load == 0 && has_waiters && !zero_service_expired {
                        return None;
                    }
                    let min_res = effective_min_residency_ms(&slot.spec, measured_load_ms);
                    if ignore_residency
                        || zero_service_expired
                        || now_ms.saturating_sub(loaded_at_ms) >= min_res
                    {
                        return Some((slot.last_used_ms, id.clone(), resident_wired, resident_peak));
                    }
                }
                None
            })
            .collect();
        candidates.sort_by_key(|(last_used, _, _, _)| *last_used);

        let mut gain_w = already_draining_w;
        let mut gain_p = already_draining_p;
        let mut to_drain = Vec::new();
        if pure_os {
            if let Some((_, id, _, _)) = candidates.into_iter().next() {
                to_drain.push(id);
            } else {
                return;
            }
        } else {
            for (_, id, w, p) in candidates {
                if gain_w >= need_w && gain_p >= need_p {
                    break;
                }
                gain_w = gain_w.saturating_add(w);
                gain_p = gain_p.saturating_add(p);
                to_drain.push(id);
            }
            if gain_w < need_w || gain_p < need_p {
                return;
            }
        }
        self.directed_target = Some(target_model.to_owned());
        let stall_cap = self.config.max_stall_ms.min(DRAINING_STALL_CAP_MS);
        for id in to_drain {
            let slot = self.slots.get_mut(&id).unwrap();
            let idle = slot.is_idle();
            if let SlotState::Loaded {
                draining_for_evict,
                generation,
                resident_wired,
                resident_peak,
                ..
            } = &mut slot.state
            {
                if idle {
                    let generation = *generation;
                    let releasing_wired = *resident_wired;
                    let releasing_peak = *resident_peak;
                    self.next_op_id += 1;
                    let op_id = self.next_op_id;
                    slot.state = SlotState::Evicting {
                        generation,
                        op_id,
                        target_model: Some(target_model.to_owned()),
                        barrier_error: None,
                        retrying: false,
                        releasing_wired,
                        releasing_peak,
                    };
                    actions.push(Action::EvictL2 {
                        model_id: id,
                        generation,
                        op_id,
                        target_model: Some(target_model.to_owned()),
                    });
                } else {
                    *draining_for_evict = true;
                    actions.push(Action::TightenStallLimit {
                        model_id: id,
                        stall_limit_ms: stall_cap,
                    });
                }
            }
        }
    }

    fn reclaimable_l1_bytes(slot: &ModelSlot, tier: LoadedTier, preserve_vision: bool) -> u64 {
        let other_l1 = if tier == LoadedTier::Full {
            if slot.live_l1_bytes > 0 { slot.live_l1_bytes } else { slot.spec.l1_reclaimable_bytes }
        } else {
            0
        };
        other_l1.saturating_add(if preserve_vision { 0 } else { slot.live_vision_bytes })
    }

    /// All-or-Nothing L1 -> L2 eviction planner with reverse redundancy pruning.
    pub fn plan_evictions(
        &self,
        exclude_model: Option<&str>,
        need_wired: u64,
        need_peak: u64,
        need_os: u64,
        now_ms: u64,
        ignore_residency: bool,
    ) -> Option<(Vec<String>, Vec<String>)> {
        self.plan_evictions_inner(
            exclude_model,
            need_wired,
            need_peak,
            need_os,
            now_ms,
            ignore_residency,
            false,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn plan_evictions_inner(
        &self,
        exclude_model: Option<&str>,
        need_wired: u64,
        need_peak: u64,
        need_os: u64,
        now_ms: u64,
        ignore_residency: bool,
        protect_zero_service_grace: bool,
        keep_target_vision: bool,
    ) -> Option<(Vec<String>, Vec<String>)> {
        if need_wired == 0 && need_peak == 0 && need_os == 0 {
            return Some((Vec::new(), Vec::new()));
        }
        // Step 1: L1 candidates (bystander idle -> bystander busy -> self, then last_used_ms ASC).
        let mut l1_pool: Vec<(bool, bool, u64, String, u64)> = self
            .slots
            .iter()
            .filter_map(|(id, slot)| {
                if let SlotState::Loaded { tier, .. } = slot.state
                    && slot.pending_l1_op.is_none()
                {
                    let is_target = exclude_model == Some(id.as_str());
                    let l1_bytes = Self::reclaimable_l1_bytes(slot, tier, keep_target_vision && is_target);
                    if l1_bytes == 0 {
                        return None;
                    }
                    Some((
                        is_target,
                        !slot.is_idle(),
                        slot.last_used_ms,
                        id.clone(),
                        l1_bytes,
                    ))
                } else {
                    None
                }
            })
            .collect();
        l1_pool.sort_by_key(|&(is_self, busy, last_used, _, _)| (is_self, busy, last_used));

        let mut selected_l1 = Vec::new();
        let mut l1_gains: BTreeMap<String, u64> = BTreeMap::new();
        let mut l1_gain = 0u64;
        for (_, _, _, id, bytes) in l1_pool {
            if l1_gain >= need_wired && l1_gain >= need_peak && l1_gain >= need_os {
                break;
            }
            l1_gains.insert(id.clone(), bytes);
            selected_l1.push(id);
            l1_gain = l1_gain.saturating_add(bytes);
        }
        if l1_gain >= need_wired
            && l1_gain >= need_peak
            && (l1_gain >= need_os || (need_os > 0 && !selected_l1.is_empty()))
        {
            return Some((selected_l1, Vec::new()));
        }

        // Step 2: Idle non-pinned L2 candidates (no waiters first, then last_used_ms ASC).
        let rem_w = need_wired.saturating_sub(l1_gain);
        let rem_p = need_peak.saturating_sub(l1_gain);
        let rem_os = need_os.saturating_sub(l1_gain);

        let mut l2_pool: Vec<(bool, u64, String, u64, u64)> = self
            .slots
            .iter()
            .filter_map(|(id, slot)| {
                if exclude_model == Some(id.as_str()) || slot.spec.pinned || !slot.is_idle() {
                    return None;
                }
                if let SlotState::Loaded {
                    loaded_at_ms,
                    measured_load_ms,
                    resident_wired,
                    resident_peak,
                    ..
                } = slot.state
                {
                    if resident_wired == 0 && resident_peak == 0 {
                        return None;
                    }
                    let has_waiters = self.queues.get(id).is_some_and(|q| !q.is_empty());
                    let in_zero_service_grace = slot.served_since_load == 0
                        && now_ms.saturating_sub(loaded_at_ms) < ORPHAN_GRACE_MS;
                    let zero_service_expired =
                        slot.served_since_load == 0 && has_waiters && !in_zero_service_grace;
                    if (slot.served_since_load == 0 && has_waiters && !zero_service_expired)
                        || (protect_zero_service_grace && in_zero_service_grace)
                    {
                        return None;
                    }
                    if !ignore_residency && !zero_service_expired {
                        let min_res = effective_min_residency_ms(&slot.spec, measured_load_ms);
                        if now_ms.saturating_sub(loaded_at_ms) < min_res {
                            return None;
                        }
                    }
                    let already_l1 = l1_gains.get(id).copied().unwrap_or(0);
                    let marg_w = resident_wired.saturating_sub(already_l1);
                    let marg_p = resident_peak.saturating_sub(already_l1);
                    Some((has_waiters, slot.last_used_ms, id.clone(), marg_w, marg_p))
                } else {
                    None
                }
            })
            .collect();
        l2_pool.sort_by_key(|&(has_waiters, last_used, _, _, _)| (has_waiters, last_used));

        // Pure OS shortfall: evict one LRU idle non-pinned model at a time and resample.
        if rem_w == 0 && rem_p == 0 && rem_os > 0 {
            let Some((_, _, id, _, _)) = l2_pool.into_iter().next() else {
                return None;
            };
            let pruned = vec![id];
            selected_l1.retain(|l1_id| !pruned.contains(l1_id));
            return Some((selected_l1, pruned));
        }

        let mut chosen: Vec<(String, u64, u64)> = Vec::new();
        let mut sum_w = 0u64;
        let mut sum_p = 0u64;
        for (_, _, id, w, p) in l2_pool {
            chosen.push((id, w, p));
            sum_w = sum_w.saturating_add(w);
            sum_p = sum_p.saturating_add(p);
            if sum_w >= rem_w && sum_p >= rem_p {
                break;
            }
        }
        // Mixed shortfall: satisfy wired and peak caps minimally, leaving any remaining
        // OS shortfall for post-resample progressive single-model eviction.
        if sum_w < rem_w || sum_p < rem_p {
            return None;
        }

        // Linear redundancy pruning: walk accumulated candidates and drop any earlier item
        // whose removal still satisfies wired and peak caps.
        let mut pruned = Vec::with_capacity(chosen.len());
        let mut kept_w = sum_w;
        let mut kept_p = sum_p;
        for (id, w, p) in chosen {
            let next_w = kept_w.saturating_sub(w);
            let next_p = kept_p.saturating_sub(p);
            if next_w >= rem_w && next_p >= rem_p {
                kept_w = next_w;
                kept_p = next_p;
            } else {
                pruned.push(id);
            }
        }
        selected_l1.retain(|id| !pruned.contains(id));
        Some((selected_l1, pruned))
    }

    fn dispatch_evictions(
        &mut self,
        l1_ids: Vec<String>,
        l2_ids: Vec<String>,
        target_model: Option<String>,
        preserve_target_vision: bool,
        actions: &mut Vec<Action>,
    ) {
        for id in l1_ids {
            let preserve_vision = preserve_target_vision && target_model.as_ref() == Some(&id);
            if let Some(slot) = self.slots.get_mut(&id)
                && let SlotState::Loaded { generation, tier, .. } = slot.state
                && slot.pending_l1_op.is_none()
                && Self::reclaimable_l1_bytes(slot, tier, preserve_vision) > 0
            {
                self.next_op_id += 1;
                let op_id = self.next_op_id;
                slot.pending_l1_op = Some(op_id);
                actions.push(Action::EvictL1 {
                    model_id: id,
                    generation,
                    op_id,
                    preserve_vision,
                });
            }
        }
        for id in l2_ids {
            if let Some(slot) = self.slots.get_mut(&id)
                && let SlotState::Loaded {
                    generation,
                    resident_wired,
                    resident_peak,
                    ..
                } = slot.state
            {
                self.next_op_id += 1;
                let op_id = self.next_op_id;
                slot.state = SlotState::Evicting {
                    generation,
                    op_id,
                    target_model: target_model.clone(),
                    barrier_error: None,
                    retrying: false,
                    releasing_wired: resident_wired,
                    releasing_peak: resident_peak,
                };
                actions.push(Action::EvictL2 {
                    model_id: id,
                    generation,
                    op_id,
                    target_model: target_model.clone(),
                });
            }
        }
    }

    fn reject_model_queue_with_retry(
        &mut self,
        model_id: &str,
        code: &'static str,
        message: &str,
        retryable: bool,
        retry_after_seconds: Option<u64>,
        stage: FaultStage,
        actions: &mut Vec<Action>,
    ) {
        self.os_unsolvable_watch.remove(model_id);
        if let Some(queue) = self.queues.get_mut(model_id) {
            while let Some(entry) = queue.pop_front() {
                self.queued_count -= 1;
                self.queued_bytes = self.queued_bytes.saturating_sub(entry.payload_bytes);
                actions.push(Action::Reject {
                    ticket_id: entry.ticket_id,
                    code,
                    message: message.to_owned(),
                    retryable,
                    retry_after_seconds,
                    stage,
                });
            }
        }
    }

    fn any_evicting(&self) -> bool {
        self.slots
            .values()
            .any(|slot| matches!(slot.state, SlotState::Evicting { barrier_error: None, .. }) || slot.pending_l1_op.is_some())
    }

    fn total_model_memory(&self) -> (u64, u64) {
        let mut wired = 0u64;
        let mut peak = 0u64;
        for slot in self.slots.values() {
            let m = slot.reserved_memory();
            wired = wired.saturating_add(m.wired);
            peak = peak.saturating_add(m.peak);
        }
        (wired, peak)
    }

    fn can_allocate(
        &self,
        add_wired: u64,
        add_peak: u64,
        add_os: u64,
        os_available_bytes: u64,
    ) -> bool {
        let (model_wired, model_peak) = self.total_model_memory();
        let proj_wired = model_wired
            .saturating_add(self.reserved_lane_wired)
            .saturating_add(self.external_wired)
            .saturating_add(add_wired);
        let proj_peak = model_peak
            .saturating_add(self.reserved_lane_peak)
            .saturating_add(self.external_peak)
            .saturating_add(add_peak);
        self.config
            .budget
            .check_admission(proj_wired, proj_peak, add_os, os_available_bytes)
            .is_ok()
    }

    /// [`Self::can_allocate`], after freeing host memory by the shortfall when only host
    /// memory is short: the device allocator's idle buffers (subject to cooldown), then
    /// in-memory snapshots. Both are cheaper than any model eviction or `memory_pressure`
    /// reply. The new sample and the freed bytes count as available.
    fn can_allocate_reclaiming(
        &mut self,
        add_wired: u64,
        add_peak: u64,
        add_os: u64,
        now_ms: u64,
        os: &mut OsBudget,
    ) -> bool {
        if self.can_allocate(add_wired, add_peak, add_os, os.available) {
            return true;
        }
        let (need_wired, need_peak, need_os) =
            self.shortfall(add_wired, add_peak, add_os, os.available);
        if need_wired > 0 || need_peak > 0 || need_os == 0 {
            return false;
        }
        // The freed bytes stay available to every later check of this sample.
        let target_os = self.config.budget.os_reserve_bytes.saturating_add(add_os);
        self.free_host(target_os, now_ms, os) == 0
            && self.can_allocate(add_wired, add_peak, add_os, os.available)
    }

    fn shortfall(
        &self,
        add_wired: u64,
        add_peak: u64,
        add_os: u64,
        os_available_bytes: u64,
    ) -> (u64, u64, u64) {
        let (model_wired, model_peak) = self.total_model_memory();
        let proj_wired = model_wired
            .saturating_add(self.reserved_lane_wired)
            .saturating_add(self.external_wired)
            .saturating_add(add_wired);
        let proj_peak = model_peak
            .saturating_add(self.reserved_lane_peak)
            .saturating_add(self.external_peak)
            .saturating_add(add_peak);
        let os_shortfall = self
            .config
            .budget
            .os_reserve_bytes
            .saturating_add(add_os)
            .saturating_sub(os_available_bytes);
        (
            proj_wired.saturating_sub(self.config.budget.metal_cap_bytes),
            proj_peak.saturating_sub(self.config.budget.policy_cap_bytes),
            os_shortfall,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vision_reservation_becomes_resident_and_can_be_evicted_after_tables() {
        let config = crate::config::Config::parse_toml(
            "[models.alpha]\npath = \"/example/alpha\"\nkind = \"text\"\n",
        ).unwrap();
        let registry = ModelRegistry::from_config(&config).unwrap();
        let mut spec = (**registry.specs().next().unwrap()).clone();
        spec.pinned = true;
        spec.estimate_available = true;
        spec.full_wired_bytes = 1024;
        spec.min_wired_bytes = 768;
        spec.full_peak_bytes = 1024;
        spec.min_peak_bytes = 768;
        spec.load_peak_wired_bytes = 1024;
        spec.load_peak_bytes = 1024;
        spec.l1_reclaimable_bytes = 256;
        let available = 1 << 30;
        let mut engine = AdmissionEngine::new(
            AdmissionConfig {
                budget: DualGateBudget {
                    metal_cap_bytes: 4096,
                    policy_cap_bytes: 4096,
                    os_reserve_bytes: 0,
                    max_active_lanes: 4,
                },
                max_queued: 4, max_queue_bytes: 1024, max_stall_ms: 1000,
                native_working_set_bytes: None,
            },
            ModelRegistry::new(vec![spec]).unwrap(),
        ).unwrap();
        engine.mark_preloaded("alpha", 1024, 1024, 0, 0, 0).unwrap();
        let reclaim = |engine: &mut AdmissionEngine| {
            let (l1, l2) = engine.plan_passive_pressure_reclaim(1, 0);
            let mut actions = Vec::new();
            engine.dispatch_evictions(l1, l2, None, false, &mut actions);
            actions
        };
        let first = reclaim(&mut engine);
        let [Action::EvictL1 { generation, op_id, .. }] = first.as_slice() else {
            panic!("expected table eviction: {first:?}");
        };
        assert!(engine.on_l1_complete("alpha", *generation, *op_id, 256, 1, available).0);
        assert_eq!(engine.stats().reserved_model_wired, 768);

        let mut grants = Vec::new();
        for _ in 0..4 {
            let (_, actions) = engine.enqueue(QueueRequest {
                model_id: "alpha".into(), lane_memory: Memory { wired: 192, peak: 192 },
                payload_bytes: 1, enqueued_at_ms: 2,
            }, 2, available).unwrap();
            let [Action::Admit(grant)] = actions.as_slice() else {
                panic!("expected media grant: {actions:?}");
            };
            grants.push(grant.grant_id);
        }
        for id in grants {
            engine.sync_vision_bytes("alpha", 128);
            engine.shrink_grant_memory(id, Memory { wired: 128, peak: 128 });
        }
        let stats = engine.stats();
        assert_eq!((stats.reserved_model_wired, stats.reserved_model_peak), (896, 896));
        assert_eq!((stats.reserved_lane_wired, stats.reserved_lane_peak), (256, 256));
        let second = reclaim(&mut engine);
        let [Action::EvictL1 { generation, op_id, .. }] = second.as_slice() else {
            panic!("expected vision eviction: {second:?}");
        };
        engine.sync_vision_bytes("alpha", 0);
        assert!(engine.on_l1_complete("alpha", *generation, *op_id, 0, 3, available).0);
        assert_eq!(engine.slot("alpha").unwrap().live_vision_bytes, 0);
        assert_eq!(engine.stats().reserved_model_wired, 768);
        engine.sync_vision_bytes("alpha", 128);
        assert_eq!(engine.stats().reserved_model_wired, 896);
        engine.sync_vision_bytes("alpha", 0);
        assert_eq!(engine.stats().reserved_model_wired, 768);
    }

    #[test]
    fn failed_unload_preserves_reservation_until_a_successful_retry() {
        let config = crate::config::Config::parse_toml(
            "[models.alpha]\npath = \"/example/alpha\"\nkind = \"text\"\n",
        ).unwrap();
        let available = 1 << 30;
        let mut engine = AdmissionEngine::new(
            AdmissionConfig {
                budget: DualGateBudget {
                    metal_cap_bytes: available,
                    policy_cap_bytes: available,
                    os_reserve_bytes: 0,
                    max_active_lanes: 2,
                },
                max_queued: 4,
                max_queue_bytes: 1024,
                max_stall_ms: 1000,
                native_working_set_bytes: None,
            },
            ModelRegistry::from_config(&config).unwrap(),
        ).unwrap();
        let load = engine.request_manual_load("alpha", 0, available).unwrap();
        let [Action::StartLoad { generation, op_id, .. }] = load.as_slice() else {
            panic!("expected model load");
        };
        assert!(engine.on_load_complete("alpha", *generation, *op_id, 1024, 2048, 1, 1, available).0);
        let evict = engine.request_manual_unload("alpha", true, 2, available).unwrap();
        let [Action::EvictL2 { generation, op_id, .. }] = evict.as_slice() else {
            panic!("expected model eviction");
        };
        engine.directed_target = Some("alpha".into());
        engine.on_evict_failed("alpha", *generation, *op_id, "stream fence failed".into(), 2, available);
        assert!(!engine.any_evicting());
        assert!(engine.directed_target.is_none());
        let failed = &engine.snapshots()[0];
        assert_eq!(failed.state, "unload_failed");
        assert_eq!(failed.evict_count, 0);
        assert_eq!((failed.resident_wired_bytes, failed.resident_peak_bytes), (1024, 2048));
        assert_eq!(engine.eviction_error("alpha").unwrap().code, "unload_failed");
        assert_eq!(engine.request_manual_load("alpha", 3, available).unwrap_err().code, "unload_failed");
        assert!(!engine.on_evict_complete("alpha", *generation, *op_id, 3, available).0);

        let retry = engine.tick(4, available, 0);
        assert_eq!(engine.eviction_error("alpha").unwrap().code, "unload_failed");
        assert!(matches!(retry.as_slice(), [Action::EvictL2 { .. }]));
        assert!(engine.on_evict_complete("alpha", *generation, *op_id, 5, available).0);
        assert_eq!(engine.snapshots()[0].state, "cold");
    }

    #[test]
    fn polling_a_load_deadline_wakes_a_waiting_model() {
        let config = crate::config::Config::parse_toml(
            r#"
            [models.first]
            path = "/example/first"
            kind = "text"
            load_timeout_ms = 10

            [models.waiting]
            path = "/example/waiting"
            kind = "text"
            "#,
        ).unwrap();
        let mut engine = AdmissionEngine::new(
            AdmissionConfig {
                budget: DualGateBudget {
                    metal_cap_bytes: 80 << 20,
                    policy_cap_bytes: 80 << 20,
                    os_reserve_bytes: 0,
                    max_active_lanes: 2,
                },
                max_queued: 4,
                max_queue_bytes: 1024,
                max_stall_ms: 1000,
                native_working_set_bytes: None,
            },
            ModelRegistry::from_config(&config).unwrap(),
        ).unwrap();
        let available = 1 << 30;
        let mut enqueue = |id: &str, now_ms| engine.enqueue(
            QueueRequest {
                model_id: id.into(),
                lane_memory: Memory::default(),
                payload_bytes: 1,
                enqueued_at_ms: now_ms,
            },
            now_ms,
            available,
        ).unwrap();
        let (_, first) = enqueue("first", 0);
        assert!(matches!(first.as_slice(), [Action::StartLoad { model_id, .. }] if model_id == "first"));
        let (_, waiting) = enqueue("waiting", 1);
        assert!(waiting.is_empty());
        let actions = engine.poll_load_deadlines(10, || available);
        assert!(matches!(actions.as_slice(), [
            Action::AbortLoad { model_id: expired, .. },
            Action::Reject { code: "load_timeout", .. },
            Action::StartLoad { model_id: next, .. },
        ] if expired == "first" && next == "waiting"), "{actions:?}");
    }

    #[test]
    fn snapshots_expose_load_progress_pct_only_while_loading() {
        let config = crate::config::Config::parse_toml(
            r#"
            [models.alpha]
            path = "/example/alpha"
            kind = "text"
            "#,
        )
        .unwrap();
        let mut engine = AdmissionEngine::new(
            AdmissionConfig {
                budget: DualGateBudget {
                    metal_cap_bytes: 80 << 20,
                    policy_cap_bytes: 80 << 20,
                    os_reserve_bytes: 0,
                    max_active_lanes: 2,
                },
                max_queued: 4,
                max_queue_bytes: 1024,
                max_stall_ms: 1000,
                native_working_set_bytes: None,
            },
            ModelRegistry::from_config(&config).unwrap(),
        )
        .unwrap();
        let available = 1 << 30;
        let cold = &engine.snapshots()[0];
        assert_eq!(cold.load_progress_pct, None);
        assert!(serde_json::to_value(cold).unwrap().get("load_progress_pct").is_none());

        let (_, actions) = engine
            .enqueue(
                QueueRequest {
                    model_id: "alpha".into(),
                    lane_memory: Memory::default(),
                    payload_bytes: 1,
                    enqueued_at_ms: 0,
                },
                0,
                available,
            )
            .unwrap();
        let (generation, op_id) = match actions.as_slice() {
            [Action::StartLoad { generation, op_id, .. }] => (*generation, *op_id),
            other => panic!("expected StartLoad, got {other:?}"),
        };
        let loading_init = &engine.snapshots()[0];
        assert_eq!(loading_init.load_progress_pct, Some(0));
        assert_eq!(serde_json::to_value(loading_init).unwrap()["load_progress_pct"], 0);

        assert!(engine.on_load_progress("alpha", generation, op_id, 42));
        let loading_mid = &engine.snapshots()[0];
        assert_eq!(loading_mid.load_progress_pct, Some(42));
        assert_eq!(serde_json::to_value(loading_mid).unwrap()["load_progress_pct"], 42);

        let (ok, _) = engine.on_load_complete("alpha", generation, op_id, 1024, 1024, 10, 10, available);
        assert!(ok);
        let loaded = &engine.snapshots()[0];
        assert_eq!(loaded.load_progress_pct, None);
        assert!(serde_json::to_value(loaded).unwrap().get("load_progress_pct").is_none());
    }

    fn upscale_engine(available: u64) -> AdmissionEngine {
        let config = crate::config::Config::parse_toml(
            "[models.up]\npath = \"/example/up\"\nkind = \"upscale\"\nlane_wired_bytes = 67108864\n",
        ).unwrap();
        AdmissionEngine::new(
            AdmissionConfig {
                budget: DualGateBudget {
                    metal_cap_bytes: available,
                    policy_cap_bytes: available,
                    os_reserve_bytes: 0,
                    max_active_lanes: 2,
                },
                max_queued: 4,
                max_queue_bytes: 1024,
                max_stall_ms: 1000,
                native_working_set_bytes: None,
            },
            ModelRegistry::from_config(&config).unwrap(),
        ).unwrap()
    }

    fn upscale_request(engine: &AdmissionEngine) -> QueueRequest {
        QueueRequest {
            model_id: "up".into(),
            lane_memory: engine.slots["up"].spec.image_lane_memory(ResidencyMode::ResidentDit),
            payload_bytes: 1,
            enqueued_at_ms: 0,
        }
    }

    /// Replace the checkpoint and return the lane memory of the new one.
    fn replace_upscale_checkpoint(engine: &mut AdmissionEngine, lane_wired: u64) -> Memory {
        let mut spec = (*engine.slots["up"].spec).clone();
        spec.weights_digest = "replaced".into();
        spec.lane_base_bytes = lane_wired;
        let lane = spec.image_lane_memory(ResidencyMode::ResidentDit);
        engine.update_spec(Arc::new(spec));
        lane
    }

    #[test]
    fn an_upscale_grant_charges_the_lane_of_the_current_checkpoint() {
        let available = 4 << 30;
        let mut engine = upscale_engine(available);
        let request = upscale_request(&engine);
        let stale = request.lane_memory;
        let current = replace_upscale_checkpoint(&mut engine, 128 << 20);

        let (_, load) = engine.enqueue(request, 0, available).unwrap();
        let [Action::StartLoad { generation, op_id, .. }] = load.as_slice() else {
            panic!("expected model load");
        };
        let (_, admitted) = engine.on_load_complete("up", *generation, *op_id, 1024, 1024, 1, 1, available);
        let [Action::Admit(grant)] = admitted.as_slice() else {
            panic!("expected admission");
        };
        assert_ne!(stale, current);
        assert_eq!(grant.lane_memory, current);
        assert_eq!(engine.stats().reserved_lane_wired, current.wired);
        assert_eq!(engine.stats().reserved_lane_peak, current.peak);
    }

    #[test]
    fn queued_upscale_requests_follow_a_checkpoint_that_changes_before_the_load() {
        let available = 4 << 30;
        for (lane_wired, fits, manual) in [(128 << 20, true, false), (2 << 30, false, false), (2 << 30, false, true)] {
            let mut engine = upscale_engine(available);
            let request = upscale_request(&engine);
            let mut started = Vec::new();
            if manual {
                started = engine.request_manual_load("up", 0, available).unwrap();
            }
            let mut tickets = Vec::new();
            for _ in 0..2 {
                let (ticket, actions) = engine.enqueue(request.clone(), 0, available).unwrap();
                tickets.push(ticket);
                started.extend(actions);
            }
            let [Action::StartLoad { generation, op_id, .. }] = started.as_slice() else {
                panic!("expected one model load, got {started:?}");
            };
            let (generation, op_id) = (*generation, *op_id);

            let current = replace_upscale_checkpoint(&mut engine, lane_wired);
            assert_ne!(request.lane_memory, current);
            let actions = engine.reject_unfit_requests("up", 1, available).unwrap();
            let rejected: Vec<_> = actions.iter().filter_map(|action| match action {
                Action::Reject { ticket_id, code: "request_too_large_for_model", retryable: false, .. } => Some(*ticket_id),
                _ => None,
            }).collect();
            assert_eq!(rejected, if fits { Vec::new() } else { tickets });
            let aborted = matches!(actions.last(), Some(Action::AbortLoad { .. }));
            assert_eq!(actions.len(), rejected.len() + usize::from(aborted), "{actions:?}");
            assert_eq!(aborted, !fits && !manual, "a manual load needs no request");
            assert_eq!(engine.is_current_load("up", generation, op_id), !aborted);
            let queued = if fits { 2 } else { 0 };
            assert_eq!((engine.stats().queued_requests, engine.stats().queued_bytes), (queued, queued));
            if aborted {
                assert_eq!(engine.stats().reserved_model_wired, 0);
                continue;
            }

            engine.refresh_load_reservation("up", 1, available).unwrap();
            let (_, admitted) = engine.on_load_complete("up", generation, op_id, 1024, 1024, 2, 2, available);
            assert_eq!(admitted.len(), queued);
            for action in &admitted {
                let Action::Admit(grant) = action else {
                    panic!("expected admission, got {action:?}");
                };
                assert_eq!(grant.lane_memory, current);
            }
            assert_eq!(engine.stats().reserved_lane_wired, current.wired * queued as u64);
            assert_eq!(engine.stats().reserved_lane_peak, current.peak * queued as u64);
        }
    }

    #[test]
    fn snapshots_report_estimated_wired_bytes_from_load_envelope() {
        let config = crate::config::Config::parse_toml(
            r#"
            [models.alpha]
            path = "/example/alpha"
            kind = "text"
            lane_wired_bytes = 1048576
            "#,
        )
        .unwrap();
        let engine = AdmissionEngine::new(
            AdmissionConfig {
                budget: DualGateBudget {
                    metal_cap_bytes: 2 << 30,
                    policy_cap_bytes: 2 << 30,
                    os_reserve_bytes: 0,
                    max_active_lanes: 2,
                },
                max_queued: 4,
                max_queue_bytes: 1024,
                max_stall_ms: 1000,
                native_working_set_bytes: None,
            },
            ModelRegistry::from_config(&config).unwrap(),
        )
        .unwrap();
        let spec = &engine.slots["alpha"].spec;
        let expected = spec.min_wired_bytes.max(engine.load_envelope(spec).wired);
        let snap = &engine.snapshots()[0];
        assert_eq!(snap.estimated_wired_bytes, Some(expected));
        assert_eq!(
            serde_json::to_value(snap).unwrap()["estimated_wired_bytes"],
            expected
        );
    }

    #[test]
    fn same_model_suspend_prioritizes_target_zeta_over_alphabetically_earlier_alpha() {
        let gib = 1u64 << 30;
        let config = crate::config::Config::parse_toml(
            r#"
            [models.alpha]
            path = "/example/alpha"
            kind = "text"
            lane_wired_bytes = 1073741824
            idle_ttl_seconds = 0
            min_residency_ms = 0

            [models.zeta]
            path = "/example/zeta"
            kind = "text"
            lane_wired_bytes = 1073741824
            idle_ttl_seconds = 0
            min_residency_ms = 0
            "#,
        )
        .unwrap();
        let mut engine = AdmissionEngine::new(
            AdmissionConfig {
                budget: DualGateBudget {
                    metal_cap_bytes: 3 * gib,
                    policy_cap_bytes: 3 * gib,
                    os_reserve_bytes: 0,
                    max_active_lanes: 4,
                },
                max_queued: 8,
                max_queue_bytes: 4096,
                max_stall_ms: 1000,
                native_working_set_bytes: None,
            },
            ModelRegistry::from_config(&config).unwrap(),
        )
        .unwrap();
        let avail = 8 * gib;
        let lane_1g = Memory { wired: gib, peak: gib };

        // Load alpha (1 GiB weights) and zeta (1 GiB weights), total 2 GiB weights leaving 1 GiB for lanes.
        let load_a = engine.request_manual_load("alpha", 1, avail).unwrap();
        let Some(Action::StartLoad { generation: ga, op_id: oa, .. }) =
            load_a.into_iter().find(|a| matches!(a, Action::StartLoad { .. }))
        else {
            panic!("expected alpha load");
        };
        let _ = engine.on_load_complete("alpha", ga, oa, gib, gib, 2, 2, avail);

        let load_z = engine.request_manual_load("zeta", 3, avail).unwrap();
        let Some(Action::StartLoad { generation: gz, op_id: oz, .. }) =
            load_z.into_iter().find(|a| matches!(a, Action::StartLoad { .. }))
        else {
            panic!("expected zeta load");
        };
        let _ = engine.on_load_complete("zeta", gz, oz, gib, gib, 4, 4, avail);

        // Admit active lane Z1 (1 GiB) on zeta, filling the 3 GiB cap.
        let (_, z1_acts) = engine
            .enqueue(
                QueueRequest {
                    model_id: "zeta".to_owned(),
                    lane_memory: lane_1g,
                    payload_bytes: 1,
                    enqueued_at_ms: 10,
                },
                10,
                avail,
            )
            .unwrap();
        let Some(Action::Admit(grant_z1)) = z1_acts.into_iter().next() else {
            panic!("expected Z1 admit");
        };
        engine.activate_grant(grant_z1.grant_id, 10, 10);

        // Enqueue competing waiter on alphabetically earlier `alpha` (t=20) and `zeta` Z2 (t=25).
        let (ticket_alpha, _) = engine
            .enqueue(
                QueueRequest {
                    model_id: "alpha".to_owned(),
                    lane_memory: lane_1g,
                    payload_bytes: 1,
                    enqueued_at_ms: 20,
                },
                20,
                avail,
            )
            .unwrap();
        let (ticket_z2, _) = engine
            .enqueue(
                QueueRequest {
                    model_id: "zeta".to_owned(),
                    lane_memory: lane_1g,
                    payload_bytes: 1,
                    enqueued_at_ms: 25,
                },
                25,
                avail,
            )
            .unwrap();

        // Suspend Z1 on zeta and run schedule_after_same_model_suspend("zeta", ...).
        engine
            .release_grant_for_suspend_deferred(grant_z1.grant_id, 1, 80, 80)
            .unwrap();
        let (admitted, actions) = engine.schedule_after_same_model_suspend("zeta", 80, avail);
        assert!(admitted);
        let admitted_tickets: Vec<u64> = actions
            .iter()
            .filter_map(|a| match a {
                Action::Admit(g) => Some(g.ticket_id),
                _ => None,
            })
            .collect();
        assert_eq!(
            admitted_tickets,
            vec![ticket_z2],
            "zeta head waiter must claim its own spilled capacity before alphabetically earlier alpha ({ticket_alpha})"
        );
    }

    #[test]
    fn same_model_suspend_unsatisfied_zeta_head_does_not_leak_capacity_to_alpha() {
        let gib = 1024_u64 * 1024 * 1024;
        let half_gib = 512_u64 * 1024 * 1024;
        let config = crate::config::Config::parse_toml(
            r#"
            [models.alpha]
            path = "/example/alpha"
            kind = "text"
            lane_wired_bytes = 1073741824
            idle_ttl_seconds = 0
            min_residency_ms = 0

            [models.zeta]
            path = "/example/zeta"
            kind = "text"
            lane_wired_bytes = 1073741824
            idle_ttl_seconds = 0
            min_residency_ms = 0
            "#,
        )
        .unwrap();
        let mut engine = AdmissionEngine::new(
            AdmissionConfig {
                budget: DualGateBudget {
                    metal_cap_bytes: 3 * gib,
                    policy_cap_bytes: 3 * gib,
                    os_reserve_bytes: 0,
                    max_active_lanes: 4,
                },
                max_queued: 8,
                max_queue_bytes: 4096,
                max_stall_ms: 1000,
                native_working_set_bytes: None,
            },
            ModelRegistry::from_config(&config).unwrap(),
        )
        .unwrap();
        let avail = 8 * gib;
        let lane_1g = Memory { wired: gib, peak: gib };
        let lane_1_5g = Memory { wired: gib + half_gib, peak: gib + half_gib };

        // Load alpha (1 GiB) and zeta (1 GiB), leaving 1 GiB for lanes.
        let load_a = engine.request_manual_load("alpha", 1, avail).unwrap();
        let Some(Action::StartLoad { generation: ga, op_id: oa, .. }) =
            load_a.into_iter().find(|a| matches!(a, Action::StartLoad { .. }))
        else {
            panic!("expected alpha load");
        };
        let _ = engine.on_load_complete("alpha", ga, oa, gib, gib, 2, 2, avail);

        let load_z = engine.request_manual_load("zeta", 3, avail).unwrap();
        let Some(Action::StartLoad { generation: gz, op_id: oz, .. }) =
            load_z.into_iter().find(|a| matches!(a, Action::StartLoad { .. }))
        else {
            panic!("expected zeta load");
        };
        let _ = engine.on_load_complete("zeta", gz, oz, gib, gib, 4, 4, avail);

        // Admit active lane Z1 (1 GiB) on zeta.
        let (_, z1_acts) = engine
            .enqueue(
                QueueRequest {
                    model_id: "zeta".to_owned(),
                    lane_memory: lane_1g,
                    payload_bytes: 1,
                    enqueued_at_ms: 10,
                },
                10,
                avail,
            )
            .unwrap();
        let Some(Action::Admit(grant_z1)) = z1_acts.into_iter().next() else {
            panic!("expected Z1 admit");
        };
        engine.activate_grant(grant_z1.grant_id, 10, 10);

        // Enqueue alpha (1 GiB) and zeta Z2 (1.5 GiB). Spilling Z1 frees 1 GiB, which is still
        // not enough for Z2 (1.5 GiB), so alpha must NOT steal the freed 1 GiB and Z1 must be
        // able to reclaim its own grant immediately.
        let (_ticket_alpha, _) = engine
            .enqueue(
                QueueRequest {
                    model_id: "alpha".to_owned(),
                    lane_memory: lane_1g,
                    payload_bytes: 1,
                    enqueued_at_ms: 20,
                },
                20,
                avail,
            )
            .unwrap();
        let (_ticket_z2, _) = engine
            .enqueue(
                QueueRequest {
                    model_id: "zeta".to_owned(),
                    lane_memory: lane_1_5g,
                    payload_bytes: 1,
                    enqueued_at_ms: 25,
                },
                25,
                avail,
            )
            .unwrap();

        engine
            .release_grant_for_suspend_deferred(grant_z1.grant_id, 1, 80, 80)
            .unwrap();
        let (admitted, actions) = engine.schedule_after_same_model_suspend("zeta", 80, avail);
        assert!(!admitted, "1.5 GiB Z2 must not fit in 1 GiB headroom");
        assert!(
            actions.iter().all(|a| !matches!(a, Action::Admit(_))),
            "alpha must not steal zeta's spilled capacity when zeta head still does not fit"
        );
        let resumed = engine.try_admit_resume_bypassing_pressure("zeta", 1, lane_1g, 80, 80, avail);
        assert!(
            resumed.is_some(),
            "zeta must be able to reclaim its own spilled lane immediately"
        );
    }

    #[test]
    fn same_model_suspend_preserves_os_budget_commitment_across_schedule_ready() {
        let gib = 1024_u64 * 1024 * 1024;
        let half_gib = 512_u64 * 1024 * 1024;
        let config = crate::config::Config::parse_toml(
            r#"
            [models.alpha]
            path = "/example/alpha"
            kind = "text"
            lane_wired_bytes = 1073741824
            idle_ttl_seconds = 0
            min_residency_ms = 0

            [models.zeta]
            path = "/example/zeta"
            kind = "text"
            lane_wired_bytes = 1073741824
            idle_ttl_seconds = 0
            min_residency_ms = 0
            "#,
        )
        .unwrap();
        let mut engine = AdmissionEngine::new(
            AdmissionConfig {
                budget: DualGateBudget {
                    metal_cap_bytes: 8 * gib,
                    policy_cap_bytes: 8 * gib,
                    os_reserve_bytes: 0,
                    max_active_lanes: 4,
                },
                max_queued: 8,
                max_queue_bytes: 4096,
                max_stall_ms: 1000,
                native_working_set_bytes: None,
            },
            ModelRegistry::from_config(&config).unwrap(),
        )
        .unwrap();
        let lane_1g = Memory { wired: gib, peak: gib };

        // Load alpha and zeta with plenty of OS headroom initially.
        let load_a = engine.request_manual_load("alpha", 1, 8 * gib).unwrap();
        let Some(Action::StartLoad { generation: ga, op_id: oa, .. }) =
            load_a.into_iter().find(|a| matches!(a, Action::StartLoad { .. }))
        else {
            panic!("expected alpha load");
        };
        let _ = engine.on_load_complete("alpha", ga, oa, gib, gib, 2, 2, 8 * gib);

        let load_z = engine.request_manual_load("zeta", 3, 8 * gib).unwrap();
        let Some(Action::StartLoad { generation: gz, op_id: oz, .. }) =
            load_z.into_iter().find(|a| matches!(a, Action::StartLoad { .. }))
        else {
            panic!("expected zeta load");
        };
        let _ = engine.on_load_complete("zeta", gz, oz, gib, gib, 4, 4, 8 * gib);

        // Admit Z1 on zeta.
        let (_, z1_acts) = engine
            .enqueue(
                QueueRequest {
                    model_id: "zeta".to_owned(),
                    lane_memory: lane_1g,
                    payload_bytes: 1,
                    enqueued_at_ms: 10,
                },
                10,
                8 * gib,
            )
            .unwrap();
        let Some(Action::Admit(grant_z1)) = z1_acts.into_iter().next() else {
            panic!("expected Z1 admit");
        };
        engine.activate_grant(grant_z1.grant_id, 10, 10);

        // Under tight OS headroom (0.5 GiB), enqueue alpha (1 GiB) and zeta Z2 (1 GiB).
        let (_ticket_alpha, _) = engine
            .enqueue(
                QueueRequest {
                    model_id: "alpha".to_owned(),
                    lane_memory: lane_1g,
                    payload_bytes: 1,
                    enqueued_at_ms: 20,
                },
                20,
                half_gib,
            )
            .unwrap();
        let (ticket_z2, _) = engine
            .enqueue(
                QueueRequest {
                    model_id: "zeta".to_owned(),
                    lane_memory: lane_1g,
                    payload_bytes: 1,
                    enqueued_at_ms: 25,
                },
                25,
                half_gib,
            )
            .unwrap();

        // Spill Z1: OS available rises to 1.5 GiB (enough for Z2 = 1 GiB, leaving 0.5 GiB).
        // Inject a fixed 1.5 GiB HostMemory sampler so any resample inside schedule_ready_with_os
        // would oversubscribe alpha (1 GiB) if OsBudget committed bytes were reset.
        struct FixedHostMemory(u64);
        impl HostMemory for FixedHostMemory {
            fn release_device_cache(&mut self) -> Option<u64> {
                Some(self.0)
            }
            fn reclaim_snapshots(&mut self, _need: u64) -> (u64, Option<u64>) {
                (0, Some(self.0))
            }
            fn clear_snapshots(&mut self) -> (u64, Option<u64>) {
                (0, Some(self.0))
            }
            fn pause_snapshots(&mut self, _paused: bool) {}
        }
        engine.set_host_memory(Box::new(FixedHostMemory(gib + half_gib)));
        engine
            .release_grant_for_suspend_deferred(grant_z1.grant_id, 1, 80, 80)
            .unwrap();
        let (admitted, actions) = engine.schedule_after_same_model_suspend("zeta", 80, gib + half_gib);
        assert!(admitted);
        let admitted_tickets: Vec<u64> = actions
            .iter()
            .filter_map(|a| match a {
                Action::Admit(g) => Some(g.ticket_id),
                _ => None,
            })
            .collect();
        assert_eq!(admitted_tickets, vec![ticket_z2]);
    }

    #[test]
    fn unsatisfied_spill_suppression_does_not_cross_clear_between_two_pressured_models() {
        let gib = 1024_u64 * 1024 * 1024;
        let half_gib = 512_u64 * 1024 * 1024;
        let config = crate::config::Config::parse_toml(
            r#"
            [models.alpha]
            path = "/example/alpha"
            kind = "text"
            lane_wired_bytes = 1073741824
            idle_ttl_seconds = 0
            min_residency_ms = 0

            [models.beta]
            path = "/example/beta"
            kind = "text"
            lane_wired_bytes = 1073741824
            idle_ttl_seconds = 0
            min_residency_ms = 0
            "#,
        )
        .unwrap();
        let mut engine = AdmissionEngine::new(
            AdmissionConfig {
                budget: DualGateBudget {
                    metal_cap_bytes: 4 * gib,
                    policy_cap_bytes: 4 * gib,
                    os_reserve_bytes: 0,
                    max_active_lanes: 4,
                },
                max_queued: 8,
                max_queue_bytes: 4096,
                max_stall_ms: 1000,
                native_working_set_bytes: None,
            },
            ModelRegistry::from_config(&config).unwrap(),
        )
        .unwrap();
        let avail = 8 * gib;
        let lane_1g = Memory { wired: gib, peak: gib };
        let lane_1_5g = Memory { wired: gib + half_gib, peak: gib + half_gib };

        // Load alpha (1 GiB) and beta (1 GiB), leaving 2 GiB for lanes (1 GiB each).
        let load_a = engine.request_manual_load("alpha", 1, avail).unwrap();
        let Some(Action::StartLoad { generation: ga, op_id: oa, .. }) =
            load_a.into_iter().find(|a| matches!(a, Action::StartLoad { .. }))
        else {
            panic!("expected alpha load");
        };
        let _ = engine.on_load_complete("alpha", ga, oa, gib, gib, 2, 2, avail);

        let load_b = engine.request_manual_load("beta", 3, avail).unwrap();
        let Some(Action::StartLoad { generation: gb, op_id: ob, .. }) =
            load_b.into_iter().find(|a| matches!(a, Action::StartLoad { .. }))
        else {
            panic!("expected beta load");
        };
        let _ = engine.on_load_complete("beta", gb, ob, gib, gib, 4, 4, avail);

        // Admit one active 1 GiB lane on alpha and one active 1 GiB lane on beta.
        let (_, a1_acts) = engine
            .enqueue(
                QueueRequest {
                    model_id: "alpha".to_owned(),
                    lane_memory: lane_1g,
                    payload_bytes: 1,
                    enqueued_at_ms: 10,
                },
                10,
                avail,
            )
            .unwrap();
        let Some(Action::Admit(grant_a1)) = a1_acts.into_iter().next() else {
            panic!("expected alpha active lane");
        };
        engine.activate_grant(grant_a1.grant_id, 10, 10);

        let (_, b1_acts) = engine
            .enqueue(
                QueueRequest {
                    model_id: "beta".to_owned(),
                    lane_memory: lane_1g,
                    payload_bytes: 1,
                    enqueued_at_ms: 11,
                },
                11,
                avail,
            )
            .unwrap();
        let Some(Action::Admit(grant_b1)) = b1_acts.into_iter().next() else {
            panic!("expected beta active lane");
        };
        engine.activate_grant(grant_b1.grant_id, 11, 11);

        // Enqueue a 1.5 GiB waiter on alpha and a 1.5 GiB waiter on beta.
        let _ = engine
            .enqueue(
                QueueRequest {
                    model_id: "alpha".to_owned(),
                    lane_memory: lane_1_5g,
                    payload_bytes: 1,
                    enqueued_at_ms: 20,
                },
                20,
                avail,
            )
            .unwrap();
        let _ = engine
            .enqueue(
                QueueRequest {
                    model_id: "beta".to_owned(),
                    lane_memory: lane_1_5g,
                    payload_bytes: 1,
                    enqueued_at_ms: 21,
                },
                21,
                avail,
            )
            .unwrap();
        assert!(engine.has_same_model_pressured_waiter("alpha", 80, 50));
        assert!(engine.has_same_model_pressured_waiter("beta", 80, 50));

        // Alpha spills 1 GiB -> still < 1.5 GiB -> rolls back and marks unsatisfied.
        engine
            .release_grant_for_suspend_deferred(grant_a1.grant_id, 1, 80, 80)
            .unwrap();
        let (admitted_a, _) = engine.schedule_after_same_model_suspend("alpha", 80, avail);
        assert!(!admitted_a);
        assert!(engine
            .try_admit_resume_bypassing_pressure("alpha", 1, lane_1g, 80, 80, avail)
            .is_some());
        engine.mark_unsatisfied_same_model_spill("alpha");
        assert!(!engine.has_same_model_pressured_waiter("alpha", 81, 0));

        // Beta spills 1 GiB -> still < 1.5 GiB -> rolls back and marks unsatisfied.
        // Beta's temporary spill must NOT clear alpha's suppression marker.
        engine
            .release_grant_for_suspend_deferred(grant_b1.grant_id, 2, 81, 81)
            .unwrap();
        let (admitted_b, _) = engine.schedule_after_same_model_suspend("beta", 81, avail);
        assert!(!admitted_b);
        assert!(engine
            .try_admit_resume_bypassing_pressure("beta", 2, lane_1g, 81, 81, avail)
            .is_some());
        engine.mark_unsatisfied_same_model_spill("beta");
        assert!(
            !engine.has_same_model_pressured_waiter("alpha", 82, 0),
            "beta's temporary spill must not clear alpha's unsatisfied marker"
        );
        assert!(
            !engine.has_same_model_pressured_waiter("beta", 82, 0),
            "beta's own unsatisfied marker must remain active"
        );

        // Real net budget increase (L1 reclaim) clears both markers so both can retry.
        engine.record_internal_l1_eviction_with_host_cache("alpha", half_gib, 0);
        assert!(engine.has_same_model_pressured_waiter("alpha", 83, 0));
        assert!(engine.has_same_model_pressured_waiter("beta", 83, 0));
    }

    #[test]
    fn cross_model_orphan_grace_allows_b2_and_resumes_a_without_deadlock() {
        let gib = 1024_u64 * 1024 * 1024;
        let config = crate::config::Config::parse_toml(
            r#"
            [models.model_a]
            path = "/example/a"
            kind = "text"
            lane_wired_bytes = 2147483648
            idle_ttl_seconds = 0
            min_residency_ms = 0

            [models.model_b]
            path = "/example/b"
            kind = "text"
            lane_wired_bytes = 1073741824
            idle_ttl_seconds = 0
            min_residency_ms = 30000
            "#,
        )
        .unwrap();
        let mut reg = ModelRegistry::from_config(&config).unwrap();
        let mut spec_b = (*reg.get("model_b").unwrap()).clone();
        spec_b.full_wired_bytes = gib;
        spec_b.full_peak_bytes = gib;
        spec_b.min_wired_bytes = gib;
        spec_b.min_peak_bytes = gib;
        spec_b.load_peak_wired_bytes = gib;
        spec_b.load_peak_bytes = gib;
        reg.insert_or_replace(spec_b);

        let mut engine = AdmissionEngine::new(
            AdmissionConfig {
                budget: DualGateBudget {
                    metal_cap_bytes: 4 * gib,
                    policy_cap_bytes: 4 * gib,
                    os_reserve_bytes: 0,
                    max_active_lanes: 4,
                },
                max_queued: 8,
                max_queue_bytes: 4096,
                max_stall_ms: 1000,
                native_working_set_bytes: None,
            },
            reg,
        )
        .unwrap();
        let avail = 16 * gib;
        let lane_a = Memory { wired: 2 * gib, peak: 2 * gib };
        let lane_b = Memory { wired: gib, peak: gib };

        // Preload model_a (1.5 GiB) and admit active lane A1 (2 GiB) at t=10 (3.5 GiB used, 0.5 GiB free).
        engine
            .mark_preloaded("model_a", (3 * gib) / 2, (3 * gib) / 2, 1, 1, 1)
            .unwrap();
        let (_, a1_acts) = engine
            .enqueue(
                QueueRequest {
                    model_id: "model_a".into(),
                    lane_memory: lane_a,
                    payload_bytes: 1,
                    enqueued_at_ms: 10,
                },
                10,
                avail,
            )
            .unwrap();
        let Some(Action::Admit(grant_a1)) = a1_acts.into_iter().next() else {
            panic!("expected A1 admit");
        };
        engine.activate_grant(grant_a1.grant_id, 10, 10);

        // Cold model_b (needs 1 GiB load) arrives at t=20 and is blocked (only 0.5 GiB free).
        let (ticket_b1, b1_acts) = engine
            .enqueue(
                QueueRequest {
                    model_id: "model_b".into(),
                    lane_memory: lane_b,
                    payload_bytes: 1,
                    enqueued_at_ms: 20,
                },
                20,
                avail,
            )
            .unwrap();
        assert!(b1_acts.is_empty());
        assert_eq!(
            engine.cross_model_pressured_target(80, 50),
            Some(("model_b".to_owned(), ticket_b1))
        );
        assert_eq!(
            engine.cross_model_spill_victims("model_b"),
            vec!["model_a".to_owned()]
        );

        // Spill A1 to disk and trigger schedule_after_cross_model_suspend -> starts loading B + CrossModelYield.
        engine
            .release_grant_for_suspend_deferred(grant_a1.grant_id, 1, 80, 80)
            .unwrap();
        let (satisfied, acts) = engine.schedule_after_cross_model_suspend("model_b", 80, avail);
        assert!(satisfied);
        let Some(Action::StartLoad { generation: gb, op_id: ob, .. }) =
            acts.into_iter().find(|a| matches!(a, Action::StartLoad { .. }))
        else {
            panic!("expected StartLoad for model_b");
        };

        // While B is loading and CrossModelYield is active, A must yield resume.
        assert!(
            engine
                .try_admit_resume("model_a", 1, lane_a, 100, 100, avail)
                .is_none(),
            "A must yield resume while CrossModelYield for B is active"
        );

        // B1 reaches 60% progress and cancels -> B enters 10s orphan_grace without aborting.
        assert!(engine.on_load_progress("model_b", gb, ob, 60));
        let cancel_acts = engine.cancel_ticket(ticket_b1, 200, avail);
        assert!(
            cancel_acts.iter().all(|a| !matches!(a, Action::AbortLoad { .. })),
            "B (>50%) must enter orphan_grace rather than abort immediately"
        );

        // B2 arrives inside orphan_grace (t=300 > A's oldest_suspended_ms=10).
        let (ticket_b2, _) = engine
            .enqueue(
                QueueRequest {
                    model_id: "model_b".into(),
                    lane_memory: lane_b,
                    payload_bytes: 1,
                    enqueued_at_ms: 300,
                },
                300,
                avail,
            )
            .unwrap();

        // B finishes loading at t=400 -> B2 MUST be admitted immediately (no cross-model age lock!).
        let (accepted, load_acts) =
            engine.on_load_complete("model_b", gb, ob, gib, gib, 400, 400, avail);
        assert!(accepted);
        let grant_b2 = load_acts
            .into_iter()
            .find_map(|a| match a {
                Action::Admit(g) if g.ticket_id == ticket_b2 => Some(g),
                _ => None,
            })
            .expect("B2 arriving in orphan_grace must be admitted immediately without deadlock");
        engine.activate_grant(grant_b2.grant_id, 400, 400);

        // B2 finishes and B is unloaded -> A resumes without starvation.
        let _ = engine.release_grant(grant_b2.grant_id, 500, 500, avail);
        let unload_acts = engine.request_manual_unload("model_b", false, 501, avail).unwrap();
        let Some(Action::EvictL2 { generation: eb_gen, op_id: eb_op, .. }) =
            unload_acts.into_iter().find(|a| matches!(a, Action::EvictL2 { .. }))
        else {
            panic!("expected EvictL2 for model_b");
        };
        let _ = engine.on_evict_complete("model_b", eb_gen, eb_op, 502, avail);

        let resumed_a = engine.try_admit_resume("model_a", 1, lane_a, 503, 503, avail);
        assert!(
            resumed_a.is_some(),
            "A must resume cleanly after B2 completes"
        );
    }

    #[test]
    fn zero_service_slot_downgrades_to_evictable_after_orphan_grace() {
        let gib = 1024_u64 * 1024 * 1024;
        let config = crate::config::Config::parse_toml(
            r#"
            [models.model_a]
            path = "/example/a"
            kind = "text"
            lane_wired_bytes = 1073741824
            idle_ttl_seconds = 0
            min_residency_ms = 0

            [models.model_b]
            path = "/example/b"
            kind = "text"
            lane_wired_bytes = 1073741824
            idle_ttl_seconds = 0
            min_residency_ms = 30000
            "#,
        )
        .unwrap();
        let mut engine = AdmissionEngine::new(
            AdmissionConfig {
                budget: DualGateBudget {
                    metal_cap_bytes: 3 * gib,
                    policy_cap_bytes: 3 * gib,
                    os_reserve_bytes: 0,
                    max_active_lanes: 4,
                },
                max_queued: 8,
                max_queue_bytes: 4096,
                max_stall_ms: 1000,
                native_working_set_bytes: None,
            },
            ModelRegistry::from_config(&config).unwrap(),
        )
        .unwrap();
        let avail = 16 * gib;

        // Model A is loaded (1 GiB) with an active 0.5 GiB lane, and Model B loads at t=100
        // (1.5 GiB resident, served_since_load == 0). Total used = 3.0 GiB; B's 1 GiB waiter
        // cannot fit yet and stays queued while A is active.
        engine.mark_preloaded("model_a", gib, gib, 1, 1, 1).unwrap();
        let (_, a_acts) = engine
            .enqueue(
                QueueRequest {
                    model_id: "model_a".into(),
                    lane_memory: Memory { wired: gib / 2, peak: gib / 2 },
                    payload_bytes: 1,
                    enqueued_at_ms: 10,
                },
                10,
                avail,
            )
            .unwrap();
        let Some(Action::Admit(grant_a)) = a_acts.into_iter().next() else {
            panic!("expected model_a admit");
        };
        engine.activate_grant(grant_a.grant_id, 10, 10);

        engine
            .mark_preloaded("model_b", (3 * gib) / 2, (3 * gib) / 2, 1, 100, 100)
            .unwrap();
        let (_, b_acts) = engine
            .enqueue(
                QueueRequest {
                    model_id: "model_b".into(),
                    lane_memory: Memory { wired: gib, peak: gib },
                    payload_bytes: 1,
                    enqueued_at_ms: 100,
                },
                100,
                avail,
            )
            .unwrap();
        assert!(b_acts.is_empty(), "B waiter must stay queued rather than fast-failing");
        assert_eq!(engine.slot("model_b").unwrap().served_since_load, 0);

        // Inside ORPHAN_GRACE_MS, B is protected from eviction.
        assert!(
            engine
                .plan_evictions(
                    Some("model_a"),
                    gib,
                    gib,
                    0,
                    100 + ORPHAN_GRACE_MS - 1,
                    false,
                )
                .is_none(),
            "B must remain protected while within ORPHAN_GRACE_MS"
        );

        // Once ORPHAN_GRACE_MS elapses with served_since_load == 0, B downgrades to evictable
        // even with ignore_residency=false (bypassing its 30s min_residency floor).
        let (_, l2) = engine
            .plan_evictions(
                Some("model_a"),
                gib,
                gib,
                0,
                100 + ORPHAN_GRACE_MS,
                false,
            )
            .expect("B must downgrade to evictable after ORPHAN_GRACE_MS even with ignore_residency=false");
        assert_eq!(l2, vec!["model_b".to_owned()]);
    }

    #[test]
    fn cross_model_yield_expires_fail_open_exhausted_rollback_and_pinned_protection() {
        let gib = 1024_u64 * 1024 * 1024;
        let config = crate::config::Config::parse_toml(
            r#"
            [models.pinned_a]
            path = "/example/pinned"
            kind = "text"
            pin = true
            lane_wired_bytes = 1073741824
            idle_ttl_seconds = 0
            min_residency_ms = 0

            [models.victim_a]
            path = "/example/victim"
            kind = "text"
            lane_wired_bytes = 1073741824
            idle_ttl_seconds = 0
            min_residency_ms = 0

            [models.target_b]
            path = "/example/target"
            kind = "text"
            lane_wired_bytes = 1073741824
            idle_ttl_seconds = 0
            min_residency_ms = 0
            "#,
        )
        .unwrap();
        let mut reg = ModelRegistry::from_config(&config).unwrap();
        let mut spec_b = (*reg.get("target_b").unwrap()).clone();
        spec_b.full_wired_bytes = 2 * gib;
        spec_b.full_peak_bytes = 2 * gib;
        spec_b.min_wired_bytes = 2 * gib;
        spec_b.min_peak_bytes = 2 * gib;
        spec_b.load_peak_wired_bytes = 2 * gib;
        spec_b.load_peak_bytes = 2 * gib;
        reg.insert_or_replace(spec_b);

        let mut engine = AdmissionEngine::new(
            AdmissionConfig {
                budget: DualGateBudget {
                    metal_cap_bytes: 4 * gib,
                    policy_cap_bytes: 4 * gib,
                    os_reserve_bytes: 0,
                    max_active_lanes: 4,
                },
                max_queued: 8,
                max_queue_bytes: 4096,
                max_stall_ms: 1000,
                native_working_set_bytes: None,
            },
            reg,
        )
        .unwrap();
        let avail = 16 * gib;
        let lane_1g = Memory { wired: gib, peak: gib };

        // Load pinned_a (0.5 GiB) + active 1 GiB lane, and victim_a (1 GiB) + active 1 GiB lane.
        // Total used = 3.5 GiB, free = 0.5 GiB.
        engine
            .mark_preloaded("pinned_a", gib / 2, gib / 2, 1, 1, 1)
            .unwrap();
        engine
            .mark_preloaded("victim_a", gib, gib, 1, 2, 2)
            .unwrap();
        let (_, pa_acts) = engine
            .enqueue(
                QueueRequest {
                    model_id: "pinned_a".into(),
                    lane_memory: lane_1g,
                    payload_bytes: 1,
                    enqueued_at_ms: 10,
                },
                10,
                avail,
            )
            .unwrap();
        let Some(Action::Admit(grant_pa)) = pa_acts.into_iter().next() else {
            panic!("expected pinned_a admit");
        };
        engine.activate_grant(grant_pa.grant_id, 10, 10);

        let (_, va_acts) = engine
            .enqueue(
                QueueRequest {
                    model_id: "victim_a".into(),
                    lane_memory: lane_1g,
                    payload_bytes: 1,
                    enqueued_at_ms: 11,
                },
                11,
                avail,
            )
            .unwrap();
        let Some(Action::Admit(grant_va)) = va_acts.into_iter().next() else {
            panic!("expected victim_a admit");
        };
        engine.activate_grant(grant_va.grant_id, 11, 11);

        // target_b needs 2 GiB to load, but spilling victim_a only frees 1 GiB (total free 1.5 GiB < 2 GiB).
        let (ticket_b, _) = engine
            .enqueue(
                QueueRequest {
                    model_id: "target_b".into(),
                    lane_memory: lane_1g,
                    payload_bytes: 1,
                    enqueued_at_ms: 20,
                },
                20,
                avail,
            )
            .unwrap();
        assert_eq!(
            engine.cross_model_pressured_target(80, 50),
            Some(("target_b".to_owned(), ticket_b))
        );
        // Pinned model must NEVER be selected as a spill victim.
        assert_eq!(
            engine.cross_model_spill_victims("target_b"),
            vec!["victim_a".to_owned()]
        );

        // Exhausting victim_a still cannot satisfy target_b -> returns false, rolls back victim_a,
        // and suppresses repeat oscillation until net budget increases.
        engine
            .release_grant_for_suspend_deferred(grant_va.grant_id, 1, 80, 80)
            .unwrap();
        let (satisfied, _) = engine.schedule_after_cross_model_suspend("target_b", 80, avail);
        assert!(!satisfied);
        let rolled_back =
            engine.try_admit_resume_bypassing_pressure("victim_a", 1, lane_1g, 80, 80, avail);
        assert!(rolled_back.is_some(), "victim_a must roll back immediately");
        // Wrong head_ticket_id must not suppress; matching head_ticket_id suppresses thrashing.
        engine.mark_unsatisfied_cross_model_spill("target_b", ticket_b + 999);
        assert_eq!(
            engine.cross_model_pressured_target(80, 0),
            Some(("target_b".to_owned(), ticket_b))
        );
        engine.mark_unsatisfied_cross_model_spill("target_b", ticket_b);
        assert!(
            engine.cross_model_pressured_target(81, 0).is_none(),
            "unsatisfied cross spill must suppress immediate thrashing"
        );
        // Stale on_evict_complete ACK must NOT clear suppression.
        let (stale_ok, _) = engine.on_evict_complete("victim_a", 999, 999, 82, avail);
        assert!(!stale_ok);
        assert!(
            engine.cross_model_pressured_target(82, 0).is_none(),
            "stale eviction ACK must not clear unsatisfied cross-spill suppression"
        );
        // Draining slot must never be selected as a cross-model spill victim.
        if let SlotState::Loaded {
            draining_for_evict, ..
        } = &mut engine.slots.get_mut("victim_a").unwrap().state
        {
            *draining_for_evict = true;
        }
        assert!(
            engine.cross_model_spill_victims("target_b").is_empty(),
            "draining slot must be excluded from cross-model spill victims"
        );
        if let SlotState::Loaded {
            draining_for_evict, ..
        } = &mut engine.slots.get_mut("victim_a").unwrap().state
        {
            *draining_for_evict = false;
        }

        // Now release pinned_a's lane (real net budget increase) -> suppression clears!
        let _ = engine.release_grant(grant_pa.grant_id, 90, 90, avail);
        // Free is now 1.5 GiB (< 2 GiB), so target_b is still blocked and eligible again.
        assert_eq!(
            engine.cross_model_pressured_target(90, 50),
            Some(("target_b".to_owned(), ticket_b))
        );

        // Spill victim_a again (now free = 2.5 GiB >= 2 GiB) -> target_b starts loading with CrossModelYield.
        let va_grant_id = rolled_back.unwrap().grant_id;
        engine
            .release_grant_for_suspend_deferred(va_grant_id, 2, 100, 100)
            .unwrap();
        let (satisfied, _) = engine.schedule_after_cross_model_suspend("target_b", 100, avail);
        assert!(satisfied);

        // Before CROSS_MODEL_YIELD_LEASE_MS expires, victim_a yields resume.
        assert!(
            engine
                .try_admit_resume(
                    "victim_a",
                    2,
                    Memory { wired: gib / 4, peak: gib / 4 },
                    100 + CROSS_MODEL_YIELD_LEASE_MS - 1,
                    100 + CROSS_MODEL_YIELD_LEASE_MS - 1,
                    avail,
                )
                .is_none()
        );
        // At wall-clock lease expiry, CrossModelYield fails open and victim_a can resume.
        assert!(
            engine
                .try_admit_resume(
                    "victim_a",
                    2,
                    Memory { wired: gib / 4, peak: gib / 4 },
                    100 + CROSS_MODEL_YIELD_LEASE_MS,
                    100 + CROSS_MODEL_YIELD_LEASE_MS,
                    avail,
                )
                .is_some(),
            "CrossModelYield must fail open once its bounded wall-clock lease expires"
        );
    }

    #[test]
    fn concurrent_manual_unload_drain_across_models_has_no_deadlock() {
        let gib = 1024_u64 * 1024 * 1024;
        let config = crate::config::Config::parse_toml(
            r#"
            [models.model_a]
            path = "/example/a"
            kind = "text"
            lane_wired_bytes = 1073741824
            idle_ttl_seconds = 0
            min_residency_ms = 0

            [models.model_b]
            path = "/example/b"
            kind = "text"
            lane_wired_bytes = 1073741824
            idle_ttl_seconds = 0
            min_residency_ms = 30000
            "#,
        )
        .unwrap();
        let mut engine = AdmissionEngine::new(
            AdmissionConfig {
                budget: DualGateBudget {
                    metal_cap_bytes: 4 * gib,
                    policy_cap_bytes: 4 * gib,
                    os_reserve_bytes: 0,
                    max_active_lanes: 4,
                },
                max_queued: 8,
                max_queue_bytes: 4096,
                max_stall_ms: 1000,
                native_working_set_bytes: None,
            },
            ModelRegistry::from_config(&config).unwrap(),
        )
        .unwrap();
        let avail = 16 * gib;
        let lane_1g = Memory { wired: gib, peak: gib };

        engine.mark_preloaded("model_a", gib, gib, 1, 1, 1).unwrap();
        engine.mark_preloaded("model_b", gib, gib, 1, 2, 2).unwrap();

        let (_, a_acts) = engine
            .enqueue(
                QueueRequest {
                    model_id: "model_a".into(),
                    lane_memory: lane_1g,
                    payload_bytes: 1,
                    enqueued_at_ms: 10,
                },
                10,
                avail,
            )
            .unwrap();
        let Some(Action::Admit(grant_a)) = a_acts.into_iter().next() else {
            panic!("expected model_a admit");
        };
        engine.activate_grant(grant_a.grant_id, 10, 10);

        let (_, b_acts) = engine
            .enqueue(
                QueueRequest {
                    model_id: "model_b".into(),
                    lane_memory: lane_1g,
                    payload_bytes: 1,
                    enqueued_at_ms: 11,
                },
                11,
                avail,
            )
            .unwrap();
        let Some(Action::Admit(grant_b)) = b_acts.into_iter().next() else {
            panic!("expected model_b admit");
        };
        engine.activate_grant(grant_b.grant_id, 11, 11);

        // Suspend both lanes so both models hold suspended lanes when dual manual_unload(drain=true) arrives.
        engine
            .release_grant_for_suspend_deferred(grant_a.grant_id, 1, 20, 20)
            .unwrap();
        engine
            .release_grant_for_suspend_deferred(grant_b.grant_id, 2, 21, 21)
            .unwrap();

        let _ = engine.request_manual_unload("model_a", true, 30, avail).unwrap();
        let _ = engine.request_manual_unload("model_b", true, 31, avail).unwrap();

        // Both suspended lanes can resume without cross-model drain deadlock, finish, and trigger EvictL2.
        let resumed_a = engine
            .try_admit_resume("model_a", 1, lane_1g, 40, 40, avail)
            .expect("model_a suspended lane must resume while both models drain");
        let resumed_b = engine
            .try_admit_resume("model_b", 2, lane_1g, 41, 41, avail)
            .expect("model_b suspended lane must resume while both models drain");

        let evict_a = engine.release_grant(resumed_a.grant_id, 50, 50, avail);
        let Some(Action::EvictL2 { generation: ga, op_id: oa, .. }) =
            evict_a.into_iter().find(|a| matches!(a, Action::EvictL2 { .. }))
        else {
            panic!("expected EvictL2 for model_a after draining");
        };
        let _ = engine.on_evict_complete("model_a", ga, oa, 51, avail);

        let evict_b = engine.release_grant(resumed_b.grant_id, 52, 52, avail);
        let Some(Action::EvictL2 { generation: gb, op_id: ob, .. }) =
            evict_b.into_iter().find(|a| matches!(a, Action::EvictL2 { .. }))
        else {
            panic!("expected EvictL2 for model_b after draining");
        };
        let _ = engine.on_evict_complete("model_b", gb, ob, 53, avail);

        assert_eq!(engine.slot("model_a").unwrap().state, SlotState::Cold);
        assert_eq!(engine.slot("model_b").unwrap().state, SlotState::Cold);
        assert_eq!(engine.stats().active_lanes, 0);
    }

    #[test]
    fn default_ttl_zero_evicts_idle_b_in_schedule_to_resume_a_and_dual_drain_three_models() {
        let gib = 1024_u64 * 1024 * 1024;
        // Part 1: Default TTL=0, no manual unload. A (1 GiB weights + 2 GiB lane) spills for
        // cold B (1.5 GiB weights + 1.5 GiB lane) under 4 GiB cap. When B completes, schedule()
        // automatically evicts idle B so A can resume without manual intervention.
        let config = crate::config::Config::parse_toml(
            r#"
            [models.model_a]
            path = "/example/a"
            kind = "text"
            lane_wired_bytes = 2147483648
            idle_ttl_seconds = 0
            min_residency_ms = 0

            [models.model_b]
            path = "/example/b"
            kind = "text"
            lane_wired_bytes = 1610612736
            idle_ttl_seconds = 0
            min_residency_ms = 0
            "#,
        )
        .unwrap();
        let mut reg = ModelRegistry::from_config(&config).unwrap();
        let mut spec_b = (*reg.get("model_b").unwrap()).clone();
        spec_b.full_wired_bytes = (3 * gib) / 2;
        spec_b.full_peak_bytes = (3 * gib) / 2;
        spec_b.min_wired_bytes = (3 * gib) / 2;
        spec_b.min_peak_bytes = (3 * gib) / 2;
        spec_b.load_peak_wired_bytes = (3 * gib) / 2;
        spec_b.load_peak_bytes = (3 * gib) / 2;
        reg.insert_or_replace(spec_b);

        let mut engine = AdmissionEngine::new(
            AdmissionConfig {
                budget: DualGateBudget {
                    metal_cap_bytes: 4 * gib,
                    policy_cap_bytes: 4 * gib,
                    os_reserve_bytes: 0,
                    max_active_lanes: 4,
                },
                max_queued: 8,
                max_queue_bytes: 4096,
                max_stall_ms: 1000,
                native_working_set_bytes: None,
            },
            reg,
        )
        .unwrap();
        let avail = 16 * gib;
        let lane_a = Memory { wired: 2 * gib, peak: 2 * gib };
        let lane_b = Memory { wired: (3 * gib) / 2, peak: (3 * gib) / 2 };

        engine.mark_preloaded("model_a", gib, gib, 1, 1, 1).unwrap();
        let (_, a_acts) = engine
            .enqueue(
                QueueRequest {
                    model_id: "model_a".into(),
                    lane_memory: lane_a,
                    payload_bytes: 1,
                    enqueued_at_ms: 10,
                },
                10,
                avail,
            )
            .unwrap();
        let Some(Action::Admit(grant_a)) = a_acts.into_iter().next() else {
            panic!("expected model_a admit");
        };
        engine.activate_grant(grant_a.grant_id, 10, 10);

        let _ = engine
            .enqueue(
                QueueRequest {
                    model_id: "model_b".into(),
                    lane_memory: lane_b,
                    payload_bytes: 1,
                    enqueued_at_ms: 20,
                },
                20,
                avail,
            )
            .unwrap();
        engine
            .release_grant_for_suspend_deferred(grant_a.grant_id, 1, 80, 80)
            .unwrap();
        let (satisfied, acts) = engine.schedule_after_cross_model_suspend("model_b", 80, avail);
        assert!(satisfied);
        let Some(Action::StartLoad { generation: gb, op_id: ob, .. }) =
            acts.into_iter().find(|a| matches!(a, Action::StartLoad { .. }))
        else {
            panic!("expected StartLoad for model_b");
        };
        let (ok, load_acts) = engine.on_load_complete(
            "model_b",
            gb,
            ob,
            (3 * gib) / 2,
            (3 * gib) / 2,
            100,
            100,
            avail,
        );
        assert!(ok);
        let Some(Action::Admit(grant_b)) =
            load_acts.into_iter().find(|a| matches!(a, Action::Admit(_)))
        else {
            panic!("expected model_b admit");
        };
        engine.activate_grant(grant_b.grant_id, 100, 100);

        // B finishes with TTL=0 -> release_grant -> schedule() automatically emits EvictL2(model_b)!
        let rel_acts = engine.release_grant(grant_b.grant_id, 200, 200, avail);
        let Some(Action::EvictL2 {
            model_id,
            generation: eb_gen,
            op_id: eb_op,
            ..
        }) = rel_acts.into_iter().find(|a| matches!(a, Action::EvictL2 { .. }))
        else {
            panic!("schedule() must emit EvictL2 for idle model_b to let suspended model_a resume");
        };
        assert_eq!(model_id, "model_b");
        let (ev_ok, _) = engine.on_evict_complete("model_b", eb_gen, eb_op, 201, avail);
        assert!(ev_ok);
        assert!(
            engine
                .try_admit_resume("model_a", 1, lane_a, 202, 202, avail)
                .is_some(),
            "model_a must resume after idle model_b is evicted under TTL=0"
        );

        // Part 2: 6 GiB cap, 3 models: A (1 GiB + 2 GiB lane), C (1 GiB + 2 GiB lane),
        // B (2.5 GiB resident idle, TTL=0). Both A and C hold suspended lanes and receive
        // manual_unload(drain=true) concurrently -> schedule() evicts idle B -> A and C both
        // resume, finish draining, and reach Cold.
        let config3 = crate::config::Config::parse_toml(
            r#"
            [models.model_a]
            path = "/example/a"
            kind = "text"
            lane_wired_bytes = 2147483648
            idle_ttl_seconds = 0
            min_residency_ms = 30000

            [models.model_b]
            path = "/example/b"
            kind = "text"
            lane_wired_bytes = 536870912
            idle_ttl_seconds = 0
            min_residency_ms = 30000

            [models.model_c]
            path = "/example/c"
            kind = "text"
            lane_wired_bytes = 2147483648
            idle_ttl_seconds = 0
            min_residency_ms = 30000
            "#,
        )
        .unwrap();
        let mut eng3 = AdmissionEngine::new(
            AdmissionConfig {
                budget: DualGateBudget {
                    metal_cap_bytes: 6 * gib,
                    policy_cap_bytes: 6 * gib,
                    os_reserve_bytes: 0,
                    max_active_lanes: 4,
                },
                max_queued: 8,
                max_queue_bytes: 4096,
                max_stall_ms: 1000,
                native_working_set_bytes: None,
            },
            ModelRegistry::from_config(&config3).unwrap(),
        )
        .unwrap();
        eng3.mark_preloaded("model_a", gib, gib, 1, 1, 1).unwrap();
        eng3.mark_preloaded("model_c", gib, gib, 1, 2, 2).unwrap();
        let (_, aa) = eng3
            .enqueue(
                QueueRequest {
                    model_id: "model_a".into(),
                    lane_memory: lane_a,
                    payload_bytes: 1,
                    enqueued_at_ms: 10,
                },
                10,
                avail,
            )
            .unwrap();
        let Some(Action::Admit(ga)) = aa.into_iter().next() else {
            panic!("expected model_a admit");
        };
        eng3.activate_grant(ga.grant_id, 10, 10);
        let (_, ca) = eng3
            .enqueue(
                QueueRequest {
                    model_id: "model_c".into(),
                    lane_memory: lane_a,
                    payload_bytes: 1,
                    enqueued_at_ms: 11,
                },
                11,
                avail,
            )
            .unwrap();
        let Some(Action::Admit(gc)) = ca.into_iter().next() else {
            panic!("expected model_c admit");
        };
        eng3.activate_grant(gc.grant_id, 11, 11);

        // Suspend A and C, and make B resident idle (2.5 GiB) -> total weights 4.5 GiB, free 1.5 GiB < 2 GiB.
        eng3.release_grant_for_suspend_deferred(ga.grant_id, 1, 20, 20)
            .unwrap();
        eng3.release_grant_for_suspend_deferred(gc.grant_id, 2, 21, 21)
            .unwrap();
        eng3.mark_preloaded("model_b", (5 * gib) / 2, (5 * gib) / 2, 1, 25, 25)
            .unwrap();
        eng3.slots.get_mut("model_b").unwrap().served_since_load = 1;

        // Dual manual_unload(drain=true) on A and C -> schedule() evicts idle B even inside 30s min_residency!
        let drain_a_acts = eng3.request_manual_unload("model_a", true, 30, avail).unwrap();
        let _ = eng3.request_manual_unload("model_c", true, 31, avail).unwrap();
        let Some(Action::EvictL2 {
            model_id: ev_id,
            generation: eb_gen,
            op_id: eb_op,
            ..
        }) = drain_a_acts
            .into_iter()
            .find(|a| matches!(a, Action::EvictL2 { .. }))
        else {
            panic!("dual drain on A/C must evict idle resident B");
        };
        assert_eq!(ev_id, "model_b");
        let (ev_ok, _) = eng3.on_evict_complete("model_b", eb_gen, eb_op, 32, avail);
        assert!(ev_ok);

        // Now free = 4 GiB -> both A (2 GiB) and C (2 GiB) resume, complete, and evict to Cold!
        let ra = eng3
            .try_admit_resume("model_a", 1, lane_a, 40, 40, avail)
            .expect("model_a must resume after B evicts");
        let rc = eng3
            .try_admit_resume("model_c", 2, lane_a, 41, 41, avail)
            .expect("model_c must resume after B evicts");
        let ea = eng3.release_grant(ra.grant_id, 50, 50, avail);
        let Some(Action::EvictL2 { generation: ea_gen, op_id: ea_op, .. }) =
            ea.into_iter().find(|a| matches!(a, Action::EvictL2 { .. }))
        else {
            panic!("expected EvictL2 for model_a");
        };
        let _ = eng3.on_evict_complete("model_a", ea_gen, ea_op, 51, avail);
        let ec = eng3.release_grant(rc.grant_id, 52, 52, avail);
        let Some(Action::EvictL2 { generation: ec_gen, op_id: ec_op, .. }) =
            ec.into_iter().find(|a| matches!(a, Action::EvictL2 { .. }))
        else {
            panic!("expected EvictL2 for model_c");
        };
        let _ = eng3.on_evict_complete("model_c", ec_gen, ec_op, 53, avail);
        assert_eq!(eng3.slot("model_a").unwrap().state, SlotState::Cold);
        assert_eq!(eng3.slot("model_b").unwrap().state, SlotState::Cold);
        assert_eq!(eng3.slot("model_c").unwrap().state, SlotState::Cold);
        assert_eq!(eng3.stats().active_lanes, 0);
    }

    #[test]
    fn resume_priority_window_prevents_b_preempting_a_and_skips_draining_suspended_slots() {
        let gib = 1u64 << 30;
        let avail = 32 * gib;
        let config = crate::config::Config::parse_toml(
            r#"
            [models.model_a]
            path = "/example/model_a"
            kind = "text"
            lane_wired_bytes = 2147483648
            idle_ttl_seconds = 0
            min_residency_ms = 30000
            switch_aging_ms = 15000

            [models.model_b]
            path = "/example/model_b"
            kind = "text"
            lane_wired_bytes = 2147483648
            idle_ttl_seconds = 0
            min_residency_ms = 30000
            switch_aging_ms = 15000
            "#,
        )
        .unwrap();
        let mut engine = AdmissionEngine::new(
            AdmissionConfig {
                budget: DualGateBudget {
                    metal_cap_bytes: 4 * gib,
                    policy_cap_bytes: 4 * gib,
                    os_reserve_bytes: 0,
                    max_active_lanes: 4,
                },
                max_queued: 8,
                max_queue_bytes: 4096,
                max_stall_ms: 60_000,
                native_working_set_bytes: None,
            },
            ModelRegistry::from_config(&config).unwrap(),
        )
        .unwrap();
        let lane_2g = Memory {
            wired: 2 * gib,
            peak: 2 * gib,
        };

        // 1. Load A (1 GiB weights), admit 2 GiB lane, suspend A at t=50.
        engine.mark_preloaded("model_a", gib, gib, 1, 0, 0).unwrap();
        let (_, a_acts) = engine
            .enqueue(
                QueueRequest {
                    model_id: "model_a".into(),
                    lane_memory: lane_2g,
                    payload_bytes: 1,
                    enqueued_at_ms: 10,
                },
                10,
                avail,
            )
            .unwrap();
        let Some(Action::Admit(grant_a)) = a_acts.into_iter().next() else {
            panic!("expected model_a admit");
        };
        engine.activate_grant(grant_a.grant_id, 10, 10);
        engine
            .release_grant_for_suspend_deferred(grant_a.grant_id, 1, 50, 50)
            .unwrap();

        // 2. B arrives with 2 GiB waiter; B loads (1.5 GiB weights), leaving 1.5 GiB free (< 2 GiB).
        //    Neither B's waiter nor A's suspended lane can fit while both weights are resident.
        let (_, b_acts) = engine
            .enqueue(
                QueueRequest {
                    model_id: "model_b".into(),
                    lane_memory: lane_2g,
                    payload_bytes: 1,
                    enqueued_at_ms: 100,
                },
                100,
                avail,
            )
            .unwrap();
        let Some(Action::StartLoad {
            generation: gb,
            op_id: ob,
            ..
        }) = b_acts
            .into_iter()
            .find(|a| matches!(a, Action::StartLoad { .. }))
        else {
            panic!("expected model_b load");
        };
        let _ = engine.on_load_complete(
            "model_b",
            gb,
            ob,
            (3 * gib) / 2,
            (3 * gib) / 2,
            200,
            200,
            avail,
        );
        assert_eq!(engine.slot("model_b").unwrap().served_since_load, 0);

        // 3. Before 10s ORPHAN_GRACE_MS, B stays protected; after 10s (t=10_200), tick()
        //    evicts zero-service B via reclaim_for_suspended_lanes and arms resume_priority_for(A).
        let early = engine.tick(5_000, avail, 0);
        assert!(
            !early
                .iter()
                .any(|a| matches!(a, Action::EvictL2 { model_id, .. } if model_id == "model_b"))
        );

        let evict_acts = engine.tick(200 + ORPHAN_GRACE_MS, avail, 0);
        let Some(Action::EvictL2 {
            model_id: ev_id,
            generation: ev_gen,
            op_id: ev_op,
            ..
        }) = evict_acts
            .into_iter()
            .find(|a| matches!(a, Action::EvictL2 { .. }))
        else {
            panic!("expected EvictL2 for zero-service expired model_b");
        };
        assert_eq!(ev_id, "model_b");
        assert!(engine.resume_priority_for.is_some());

        // 4. on_evict_complete(B) runs schedule() synchronously: must NOT preempt A by restarting B!
        let (ok, post_evict_acts) =
            engine.on_evict_complete("model_b", ev_gen, ev_op, 200 + ORPHAN_GRACE_MS + 10, avail);
        assert!(ok);
        assert!(
            !post_evict_acts
                .iter()
                .any(|a| matches!(a, Action::StartLoad { model_id, .. } if model_id == "model_b")),
            "on_evict_complete(B) must not preempt A's recovery window: {post_evict_acts:?}"
        );
        assert_eq!(engine.slot("model_b").unwrap().state, SlotState::Cold);

        // 5. A resumes cleanly into the freed 3 GiB headroom and clears resume_priority_for!
        let resume_a = engine
            .try_admit_resume(
                "model_a",
                1,
                lane_2g,
                200 + ORPHAN_GRACE_MS + 20,
                200 + ORPHAN_GRACE_MS + 20,
                avail,
            )
            .expect("model_a must resume during its bounded priority window");
        assert!(engine.resume_priority_for.is_none());

        // 6. Verify trigger_draining_for_starved_model skips slots with suspended_lanes > 0
        //    even past switch_aging_ms (15s), and zero-byte EvictL2 ACK does not clear suppression.
        engine
            .release_grant_for_suspend_deferred(
                resume_a.grant_id,
                2,
                200 + ORPHAN_GRACE_MS + 30,
                200 + ORPHAN_GRACE_MS + 30,
            )
            .unwrap();
        let mut drain_acts = Vec::new();
        engine.trigger_draining_for_starved_model(
            "model_b",
            Memory {
                wired: (7 * gib) / 2,
                peak: (7 * gib) / 2,
            },
            30_000,
            avail,
            &mut drain_acts,
        );
        assert!(
            !matches!(
                engine.slot("model_a").unwrap().state,
                SlotState::Loaded {
                    draining_for_evict: true,
                    ..
                }
            ),
            "trigger_draining_for_starved_model must never drain a slot holding suspended lanes"
        );
        assert!(engine.directed_target.is_none());

        // Zero-byte eviction (StagedStreaming (0, 0)) must not clear unsatisfied spill suppression.
        let b_head = engine
            .queues
            .get("model_b")
            .and_then(VecDeque::front)
            .map(|e| e.ticket_id)
            .unwrap();
        engine.mark_unsatisfied_cross_model_spill("model_b", b_head);
        assert_eq!(
            engine
                .slot("model_b")
                .unwrap()
                .last_unsatisfied_cross_spill_ticket,
            Some(b_head)
        );
        engine.slots.get_mut("model_b").unwrap().state = SlotState::Evicting {
            generation: 99,
            op_id: 999,
            target_model: None,
            barrier_error: None,
            retrying: false,
            releasing_wired: 0,
            releasing_peak: 0,
        };
        let (zero_ok, _) = engine.on_evict_complete("model_b", 99, 999, 30_010, avail);
        assert!(zero_ok);
        assert_eq!(
            engine
                .slot("model_b")
                .unwrap()
                .last_unsatisfied_cross_spill_ticket,
            Some(b_head),
            "zero-byte eviction must not clear cross-model spill suppression"
        );
    }

    #[test]
    fn manual_unload_drain_with_suspended_lane_does_not_lock_directed_target_before_b_evicts() {
        let gib = 1u64 << 30;
        let avail = 32 * gib;
        let config = crate::config::Config::parse_toml(
            r#"
            [models.model_a]
            path = "/example/model_a"
            kind = "text"
            lane_wired_bytes = 2147483648
            idle_ttl_seconds = 0
            min_residency_ms = 30000
            switch_aging_ms = 15000

            [models.model_b]
            path = "/example/model_b"
            kind = "text"
            lane_wired_bytes = 2147483648
            idle_ttl_seconds = 0
            min_residency_ms = 30000
            switch_aging_ms = 15000
            "#,
        )
        .unwrap();
        let mut engine = AdmissionEngine::new(
            AdmissionConfig {
                budget: DualGateBudget {
                    metal_cap_bytes: 4 * gib,
                    policy_cap_bytes: 4 * gib,
                    os_reserve_bytes: 0,
                    max_active_lanes: 4,
                },
                max_queued: 8,
                max_queue_bytes: 4096,
                max_stall_ms: 60_000,
                native_working_set_bytes: None,
            },
            ModelRegistry::from_config(&config).unwrap(),
        )
        .unwrap();
        let lane_2g = Memory {
            wired: 2 * gib,
            peak: 2 * gib,
        };

        // Preload A (1 GiB), admit and suspend 2 GiB lane.
        engine.mark_preloaded("model_a", gib, gib, 1, 0, 0).unwrap();
        let (_, a_acts) = engine
            .enqueue(
                QueueRequest {
                    model_id: "model_a".into(),
                    lane_memory: lane_2g,
                    payload_bytes: 1,
                    enqueued_at_ms: 10,
                },
                10,
                avail,
            )
            .unwrap();
        let Some(Action::Admit(grant_a)) = a_acts.into_iter().next() else {
            panic!("expected model_a admit");
        };
        engine.activate_grant(grant_a.grant_id, 10, 10);
        engine
            .release_grant_for_suspend_deferred(grant_a.grant_id, 1, 50, 50)
            .unwrap();

        // t=100: B enqueues 2 GiB waiter and starts loading; t=8_000: B finishes loading (1.5 GiB).
        let (_, b_acts) = engine
            .enqueue(
                QueueRequest {
                    model_id: "model_b".into(),
                    lane_memory: lane_2g,
                    payload_bytes: 1,
                    enqueued_at_ms: 100,
                },
                100,
                avail,
            )
            .unwrap();
        let Some(Action::StartLoad {
            generation: gb,
            op_id: ob,
            ..
        }) = b_acts
            .into_iter()
            .find(|a| matches!(a, Action::StartLoad { .. }))
        else {
            panic!("expected model_b load");
        };
        let _ = engine.on_load_complete(
            "model_b",
            gb,
            ob,
            (3 * gib) / 2,
            (3 * gib) / 2,
            8_000,
            8_000,
            avail,
        );

        // t=8_500: manual_unload(A, drain=true) while A still has 1 suspended lane.
        let _ = engine
            .request_manual_unload("model_a", true, 8_500, avail)
            .unwrap();

        // t=15_100 (> 100 + 15_000 switch_aging_ms): A's draining weights must NOT count toward
        // already_draining for B and must NOT set directed_target = Some("model_b").
        let _ = engine.tick(15_100, avail, 0);
        assert_eq!(
            engine.directed_target, None,
            "draining slot with suspended lanes must not lock directed_target to model_b"
        );

        // t=18_000 (8_000 + ORPHAN_GRACE_MS): tick evicts zero-service B via EvictL2(B).
        let evict_acts = engine.tick(18_000, avail, 0);
        let Some(Action::EvictL2 {
            model_id: ev_id,
            generation: ev_gen,
            op_id: ev_op,
            ..
        }) = evict_acts
            .into_iter()
            .find(|a| matches!(a, Action::EvictL2 { .. }))
        else {
            panic!("expected EvictL2 for model_b at t=18_000");
        };
        assert_eq!(ev_id, "model_b");

        let (ok, post_evict) = engine.on_evict_complete("model_b", ev_gen, ev_op, 18_010, avail);
        assert!(ok);
        assert!(
            !post_evict
                .iter()
                .any(|a| matches!(a, Action::StartLoad { model_id, .. } if model_id == "model_b")),
            "on_evict_complete(B) must preserve A's resume window"
        );

        // A resumes cleanly and drains to Cold upon grant release.
        let resumed = engine
            .try_admit_resume("model_a", 1, lane_2g, 18_020, 18_020, avail)
            .expect("model_a must resume after B evicts");
        let drain_done = engine.release_grant(resumed.grant_id, 18_030, 18_030, avail);
        let Some(Action::EvictL2 {
            model_id: ea_id,
            generation: ea_gen,
            op_id: ea_op,
            ..
        }) = drain_done
            .into_iter()
            .find(|a| matches!(a, Action::EvictL2 { .. }))
        else {
            panic!("expected EvictL2 for model_a after draining");
        };
        assert_eq!(ea_id, "model_a");
        let (a_ok, _) = engine.on_evict_complete("model_a", ea_gen, ea_op, 18_040, avail);
        assert!(a_ok);
        assert_eq!(engine.slot("model_a").unwrap().state, SlotState::Cold);
        assert_eq!(engine.stats().active_lanes, 0);
    }

    fn write_sparse_weight(path: &std::path::Path, size: u64, header: &str) {
        use std::io::Write;
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut file = std::fs::File::create(path).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        file.write_all(header.as_bytes()).unwrap();
        file.set_len(size).unwrap();
    }

    fn te_safetensors_header(bytes: u64) -> String {
        format!(
            r#"{{"model.language_model.layers.0.weight":{{"dtype":"BF16","shape":[1],"data_offsets":[0,{bytes}]}}}}"#
        )
    }

    fn write_sparse_te_weight(path: &std::path::Path, tensor_bytes: u64) {
        let header = te_safetensors_header(tensor_bytes);
        let file_len = tensor_bytes + 8 + header.len() as u64;
        write_sparse_weight(path, file_len, &header);
    }

    fn build_h3_spec(root: &std::path::Path, dit_bytes: u64, te_bytes: u64, vae_bytes: u64) -> ModelSpec {
        write_sparse_weight(&root.join("transformer_diffusers/model.safetensors"), dit_bytes, "{}");
        write_sparse_te_weight(&root.join("text_encoder/model.safetensors"), te_bytes);
        write_sparse_weight(&root.join("vae_diffusers/model.safetensors"), vae_bytes, "{}");
        std::fs::write(root.join("tokenizer.json"), "{}").unwrap();
        let entry = crate::config::ModelEntryConfig {
            path: Some(root.to_path_buf()),
            tokenizer: Some(root.join("tokenizer.json")),
            ..Default::default()
        };
        ModelSpec::from_config_entry("h3", &entry, &crate::config::Config::default()).unwrap()
    }

    fn build_krea2_spec(root: &std::path::Path, dit_bytes: u64, te_bytes: u64, vae_bytes: u64) -> ModelSpec {
        let dit = root.join("transformer.safetensors");
        let te = root.join("text_encoder");
        let vae = root.join("vae.safetensors");
        let tok = root.join("tokenizer.json");
        write_sparse_weight(
            &dit,
            dit_bytes,
            r#"{"model.diffusion_model.txtfusion.layerwise_blocks.0.weight": {}}"#,
        );
        write_sparse_te_weight(&te.join("model.safetensors"), te_bytes);
        write_sparse_weight(&vae, vae_bytes, "{}");
        std::fs::write(&tok, "{}").unwrap();
        let entry = crate::config::ModelEntryConfig {
            path: Some(dit),
            text_encoder: Some(te),
            vae: Some(vae),
            tokenizer: Some(tok),
            ..Default::default()
        };
        ModelSpec::from_config_entry("krea2", &entry, &crate::config::Config::default()).unwrap()
    }

    fn build_moss_spec(
        root: &std::path::Path,
        dit_bytes: u64,
        te_bytes: u64,
        vae_bytes: u64,
        pin: bool,
    ) -> ModelSpec {
        write_sparse_weight(&root.join("transformer/model.safetensors"), dit_bytes, "{}");
        write_sparse_te_weight(&root.join("text_encoder/model.safetensors"), te_bytes);
        write_sparse_weight(&root.join("vae/model.safetensors"), vae_bytes, "{}");
        std::fs::create_dir_all(root.join("tokenizer")).unwrap();
        std::fs::write(root.join("tokenizer/tokenizer.json"), "{}").unwrap();
        let entry = crate::config::ModelEntryConfig {
            path: Some(root.to_path_buf()),
            kind: crate::config::ModelKindConfig::MossImage,
            pin: Some(pin),
            ..Default::default()
        };
        ModelSpec::from_config_entry("moss", &entry, &crate::config::Config::default()).unwrap()
    }

    #[test]
    fn staged_image_streaming_admits_h3_on_32g_and_krea2_moss_on_16g() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        let temp = tempfile::tempdir().unwrap();

        // 32G host admits H3 int8_convrot (22 GiB DiT + 8 GiB TE + 512 MiB VAE).
        let budget_32g = DualGateBudget::for_host_memory(32 * GIB);
        let h3_spec = build_h3_spec(&temp.path().join("h3"), 22 * GIB, 8 * GIB, 512 * MIB);
        let h3_lane = h3_spec.image_lane_memory_for_budget(ResidencyMode::StagedStreaming, Some(&budget_32g));
        let mut engine_32g = AdmissionEngine::new(
            AdmissionConfig {
                budget: budget_32g,
                max_queued: 8,
                max_queue_bytes: 4096,
                max_stall_ms: 60_000,
                native_working_set_bytes: None,
            },
            ModelRegistry::new(vec![h3_spec]).unwrap(),
        )
        .unwrap();
        let h3_snap = engine_32g.snapshots().into_iter().find(|s| s.id == "h3").unwrap();
        assert_eq!(h3_snap.estimated_wired_bytes, Some(h3_lane.wired));
        let (_, acts) = engine_32g
            .enqueue(
                QueueRequest {
                    model_id: "h3".into(),
                    lane_memory: h3_lane,
                    payload_bytes: 1,
                    enqueued_at_ms: 10,
                },
                10,
                32 * GIB,
            )
            .expect("32G host must admit staged H3");
        assert!(acts.iter().any(|a| matches!(a, Action::StartLoad { model_id, .. } if model_id == "h3")));

        // 16G host admits Krea 2 int8_convrot and MOSS-Image in StagedStreaming mode.
        let budget_16g = DualGateBudget::for_host_memory(16 * GIB);
        let krea_spec = build_krea2_spec(&temp.path().join("krea2"), 12 * GIB, 8 * GIB, 512 * MIB);
        let moss_spec = build_moss_spec(&temp.path().join("moss"), 9 * GIB, 8 * GIB, 512 * MIB, false);
        let krea_lane = krea_spec.image_lane_memory_for_budget(ResidencyMode::StagedStreaming, Some(&budget_16g));
        let moss_lane = moss_spec.image_lane_memory_for_budget(ResidencyMode::StagedStreaming, Some(&budget_16g));
        let mut engine_16g = AdmissionEngine::new(
            AdmissionConfig {
                budget: budget_16g,
                max_queued: 8,
                max_queue_bytes: 4096,
                max_stall_ms: 60_000,
                native_working_set_bytes: None,
            },
            ModelRegistry::new(vec![krea_spec, moss_spec]).unwrap(),
        )
        .unwrap();
        let snaps = engine_16g.snapshots();
        assert_eq!(
            snaps.iter().find(|s| s.id == "krea2").unwrap().estimated_wired_bytes,
            Some(krea_lane.wired)
        );
        assert_eq!(
            snaps.iter().find(|s| s.id == "moss").unwrap().estimated_wired_bytes,
            Some(moss_lane.wired)
        );
        let (_, krea_acts) = engine_16g
            .enqueue(
                QueueRequest {
                    model_id: "krea2".into(),
                    lane_memory: krea_lane,
                    payload_bytes: 1,
                    enqueued_at_ms: 10,
                },
                10,
                16 * GIB,
            )
            .expect("16G host must admit staged Krea 2");
        assert!(krea_acts.iter().any(|a| matches!(a, Action::StartLoad { model_id, .. } if model_id == "krea2")));

        let envelopes = engine_16g.request_envelopes();
        assert!(envelopes.check("moss", moss_lane).is_ok());
    }

    #[test]
    fn staged_image_streaming_rejects_tiny_host_and_pinned_conflict() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        let temp = tempfile::tempdir().unwrap();

        // 6G VM rejects H3 with model_too_large.
        let budget_6g = DualGateBudget::for_host_memory(6 * GIB);
        let h3_spec = build_h3_spec(&temp.path().join("h3-6g"), 22 * GIB, 8 * GIB, 512 * MIB);
        let h3_lane = h3_spec.image_lane_memory_for_budget(ResidencyMode::StagedStreaming, Some(&budget_6g));
        let mut engine_6g = AdmissionEngine::new(
            AdmissionConfig {
                budget: budget_6g,
                max_queued: 8,
                max_queue_bytes: 4096,
                max_stall_ms: 60_000,
                native_working_set_bytes: None,
            },
            ModelRegistry::new(vec![h3_spec]).unwrap(),
        )
        .unwrap();
        let err = engine_6g
            .enqueue(
                QueueRequest {
                    model_id: "h3".into(),
                    lane_memory: h3_lane,
                    payload_bytes: 1,
                    enqueued_at_ms: 10,
                },
                10,
                6 * GIB,
            )
            .unwrap_err();
        assert_eq!(err.code, "model_too_large");

        // 16G host with a 6 GiB pinned text model rejects staged Krea 2 (~8.175 GiB wired > 5.5 GiB left).
        let budget_16g = DualGateBudget::for_host_memory(16 * GIB);
        let krea_spec = build_krea2_spec(&temp.path().join("krea2-pin"), 12 * GIB, 8 * GIB, 512 * MIB);
        let krea_lane = krea_spec.image_lane_memory_for_budget(ResidencyMode::StagedStreaming, Some(&budget_16g));
        let text_dir = temp.path().join("pinned-text");
        write_sparse_weight(&text_dir.join("model.safetensors"), 6 * GIB, "{}");
        let text_entry = crate::config::ModelEntryConfig {
            path: Some(text_dir),
            kind: crate::config::ModelKindConfig::Text,
            pin: Some(true),
            ..Default::default()
        };
        let pinned_text =
            ModelSpec::from_config_entry("text", &text_entry, &crate::config::Config::default()).unwrap();
        let mut engine_pin = AdmissionEngine::new(
            AdmissionConfig {
                budget: budget_16g,
                max_queued: 8,
                max_queue_bytes: 4096,
                max_stall_ms: 60_000,
                native_working_set_bytes: None,
            },
            ModelRegistry::new(vec![pinned_text, krea_spec]).unwrap(),
        )
        .unwrap();
        let err = engine_pin
            .enqueue(
                QueueRequest {
                    model_id: "krea2".into(),
                    lane_memory: krea_lane,
                    payload_bytes: 1,
                    enqueued_at_ms: 10,
                },
                10,
                16 * GIB,
            )
            .unwrap_err();
        assert_eq!(err.code, "model_too_large");

        // Pinned MOSS-Image stays ResidentDit and fails static budget validation on 16G.
        let pinned_moss = build_moss_spec(&temp.path().join("moss-pin"), 9 * GIB, 8 * GIB, 512 * MIB, true);
        let err = ModelRegistry::new(vec![pinned_moss])
            .unwrap()
            .validate_static_budgets(&budget_16g)
            .unwrap_err();
        assert_eq!(err.code, "invalid_config");
    }

    #[test]
    fn staged_image_streaming_evicts_idle_text_model_when_combined_exceeds_cap() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        let temp = tempfile::tempdir().unwrap();

        let budget_16g = DualGateBudget::for_host_memory(16 * GIB);
        let krea_spec = build_krea2_spec(&temp.path().join("krea2-evict"), 12 * GIB, 8 * GIB, 512 * MIB);
        let krea_lane = krea_spec.image_lane_memory_for_budget(ResidencyMode::StagedStreaming, Some(&budget_16g));

        let text_dir = temp.path().join("idle-text");
        write_sparse_weight(&text_dir.join("model.safetensors"), 6 * GIB, "{}");
        let text_entry = crate::config::ModelEntryConfig {
            path: Some(text_dir),
            kind: crate::config::ModelKindConfig::Text,
            min_residency_ms: Some(0),
            ..Default::default()
        };
        let idle_text =
            ModelSpec::from_config_entry("text", &text_entry, &crate::config::Config::default()).unwrap();

        let mut engine = AdmissionEngine::new(
            AdmissionConfig {
                budget: budget_16g,
                max_queued: 8,
                max_queue_bytes: 4096,
                max_stall_ms: 60_000,
                native_working_set_bytes: None,
            },
            ModelRegistry::new(vec![idle_text, krea_spec]).unwrap(),
        )
        .unwrap();
        engine.mark_preloaded("text", 6 * GIB, 6 * GIB, 1, 0, 0).unwrap();

        let (_, acts) = engine
            .enqueue(
                QueueRequest {
                    model_id: "krea2".into(),
                    lane_memory: krea_lane,
                    payload_bytes: 1,
                    enqueued_at_ms: 100,
                },
                100,
                16 * GIB,
            )
            .expect("staged Krea 2 should enqueue and start staged load");
        let Some(Action::StartLoad {
            model_id: load_id,
            generation: load_gen,
            op_id: load_op,
            ..
        }) = acts.into_iter().find(|a| matches!(a, Action::StartLoad { .. }))
        else {
            panic!("expected StartLoad for staged krea2");
        };
        assert_eq!(load_id, "krea2");

        let (load_ok, load_acts) =
            engine.on_load_complete("krea2", load_gen, load_op, 0, 0, 110, 110, 16 * GIB);
        assert!(load_ok);
        let Some(Action::EvictL2 {
            model_id: ev_id,
            generation: ev_gen,
            op_id: ev_op,
            ..
        }) = load_acts.into_iter().find(|a| matches!(a, Action::EvictL2 { .. }))
        else {
            panic!("expected EvictL2 for idle text model when combined footprint exceeds 16G cap");
        };
        assert_eq!(ev_id, "text");

        let (ev_ok, post_evict) = engine.on_evict_complete("text", ev_gen, ev_op, 120, 16 * GIB);
        assert!(ev_ok);
        assert!(post_evict.iter().any(|a| matches!(a, Action::Admit(g) if g.model_id == "krea2")));
    }

    #[test]
    fn moss_file_path_generic_image_family_still_counts_coresident_vae() {
        const GIB: u64 = 1 << 30;
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("moss-generic");
        let dit = root.join("d.safetensors");
        let vae = root.join("vae.safetensors");
        let te = root.join("text_encoder");
        let tok = root.join("tokenizer.json");
        write_sparse_weight(&dit, 9 * GIB, "{}");
        write_sparse_weight(&vae, 3 * GIB, "{}");
        write_sparse_weight(&te.join("model.safetensors"), 8 * GIB, "{}");
        std::fs::write(&tok, "{}").unwrap();

        let entry = crate::config::ModelEntryConfig {
            path: Some(dit),
            kind: crate::config::ModelKindConfig::Image,
            vae: Some(vae),
            text_encoder: Some(te),
            tokenizer: Some(tok),
            ..Default::default()
        };
        let spec =
            ModelSpec::from_config_entry("moss-file", &entry, &crate::config::Config::default())
                .unwrap();
        assert_eq!(spec.family, "image");
        let profile = spec.image_profile.as_ref().expect("generic image profile");
        assert!(profile.vae_coresident_with_transformer);

        let budget_16g = DualGateBudget::for_host_memory(16 * GIB);
        let lane =
            spec.image_lane_memory_for_budget(ResidencyMode::StagedStreaming, Some(&budget_16g));
        assert!(lane.wired >= 12 * GIB);
        assert!(lane.wired > budget_16g.metal_cap_bytes);

        let mut engine = AdmissionEngine::new(
            AdmissionConfig {
                budget: budget_16g,
                max_queued: 8,
                max_queue_bytes: 4096,
                max_stall_ms: 60_000,
                native_working_set_bytes: None,
            },
            ModelRegistry::new(vec![spec]).unwrap(),
        )
        .unwrap();
        let err = engine
            .enqueue(
                QueueRequest {
                    model_id: "moss-file".into(),
                    lane_memory: lane,
                    payload_bytes: 1,
                    enqueued_at_ms: 10,
                },
                10,
                16 * GIB,
            )
            .unwrap_err();
        assert_eq!(err.code, "model_too_large");
    }

    #[test]
    fn moss_te_88_percent_budget_evicts_concurrent_text_on_16g() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        let temp = tempfile::tempdir().unwrap();
        let budget_16g = DualGateBudget::for_host_memory(16 * GIB);

        // MOSS TE 8 GiB + DiT+VAE 6.5 GiB alongside 4 GiB idle text:
        // MOSS TE uses 88% of 11.5 GiB (10.12 GiB), so 8 + 1 <= 10.12 keeps TE resident (wired 8 GiB).
        let moss_spec = build_moss_spec(
            &temp.path().join("moss-88"),
            6 * GIB,
            8 * GIB,
            512 * MIB,
            false,
        );
        let moss_lane =
            moss_spec.image_lane_memory_for_budget(ResidencyMode::StagedStreaming, Some(&budget_16g));
        assert_eq!(moss_lane.wired, 8 * GIB);

        let text_dir = temp.path().join("text-4g");
        write_sparse_weight(&text_dir.join("model.safetensors"), 4 * GIB, "{}");
        let text_entry = crate::config::ModelEntryConfig {
            path: Some(text_dir),
            kind: crate::config::ModelKindConfig::Text,
            min_residency_ms: Some(0),
            ..Default::default()
        };
        let idle_text =
            ModelSpec::from_config_entry("text", &text_entry, &crate::config::Config::default())
                .unwrap();

        let mut engine = AdmissionEngine::new(
            AdmissionConfig {
                budget: budget_16g,
                max_queued: 8,
                max_queue_bytes: 4096,
                max_stall_ms: 60_000,
                native_working_set_bytes: None,
            },
            ModelRegistry::new(vec![idle_text, moss_spec]).unwrap(),
        )
        .unwrap();
        engine.mark_preloaded("text", 4 * GIB, 4 * GIB, 1, 0, 0).unwrap();

        let (_, acts) = engine
            .enqueue(
                QueueRequest {
                    model_id: "moss".into(),
                    lane_memory: moss_lane,
                    payload_bytes: 1,
                    enqueued_at_ms: 100,
                },
                100,
                16 * GIB,
            )
            .expect("staged MOSS should start staged load");
        let Some(Action::StartLoad {
            generation: load_gen,
            op_id: load_op,
            ..
        }) = acts.into_iter().find(|a| matches!(a, Action::StartLoad { .. }))
        else {
            panic!("expected StartLoad for moss");
        };

        let (load_ok, load_acts) =
            engine.on_load_complete("moss", load_gen, load_op, 0, 0, 110, 110, 16 * GIB);
        assert!(load_ok);
        let Some(Action::EvictL2 {
            model_id: ev_id,
            generation: ev_gen,
            op_id: ev_op,
            ..
        }) = load_acts.into_iter().find(|a| matches!(a, Action::EvictL2 { .. }))
        else {
            panic!("expected EvictL2 for 4 GiB text model when 8 GiB MOSS TE + 4 GiB > 11.5 GiB");
        };
        assert_eq!(ev_id, "text");

        let (ev_ok, post_evict) = engine.on_evict_complete("text", ev_gen, ev_op, 120, 16 * GIB);
        assert!(ev_ok);
        assert!(post_evict.iter().any(|a| matches!(a, Action::Admit(g) if g.model_id == "moss")));

        // Solo MOSS on 16G (TE 7.6 GiB + DiT+VAE 9.92 GiB) still admits cleanly (9.92 / 11.92 <= 11.5 / 13.0).
        let solo_moss = build_moss_spec(
            &temp.path().join("moss-solo"),
            9 * GIB + 430 * MIB,
            7 * GIB + 614 * MIB,
            512 * MIB,
            false,
        );
        let solo_lane =
            solo_moss.image_lane_memory_for_budget(ResidencyMode::StagedStreaming, Some(&budget_16g));
        assert!(solo_lane.wired <= budget_16g.metal_cap_bytes);
        assert!(solo_lane.peak <= budget_16g.policy_cap_bytes);
    }

    #[test]
    fn custom_low_metal_cap_and_zero_working_set_fail_closed() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        let temp = tempfile::tempdir().unwrap();
        let krea_spec = build_krea2_spec(&temp.path().join("krea2-cap"), 12 * GIB, 8 * GIB, 512 * MIB);

        // Case 1: 32G host (native working set 24 GiB) with custom low metal_cap = 5 GiB.
        // C++ streams against 24 GiB so 12 GiB DiT stays resident and exceeds the 5 GiB cap.
        let low_cap_budget = DualGateBudget {
            metal_cap_bytes: 5 * GIB,
            policy_cap_bytes: 16 * GIB,
            os_reserve_bytes: 3 * GIB,
            max_active_lanes: 4,
        };
        let low_lane = krea_spec.image_lane_memory_for_budget_with_working_set(
            ResidencyMode::StagedStreaming,
            Some(&low_cap_budget),
            Some(24 * GIB),
        );
        assert_eq!(low_lane.wired, 12 * GIB);
        let mut low_engine = AdmissionEngine::new(
            AdmissionConfig {
                budget: low_cap_budget,
                max_queued: 8,
                max_queue_bytes: 4096,
                max_stall_ms: 60_000,
                native_working_set_bytes: Some(24 * GIB),
            },
            ModelRegistry::new(vec![krea_spec.clone()]).unwrap(),
        )
        .unwrap();
        let err = low_engine
            .enqueue(
                QueueRequest {
                    model_id: "krea2".into(),
                    lane_memory: low_lane,
                    payload_bytes: 1,
                    enqueued_at_ms: 10,
                },
                10,
                32 * GIB,
            )
            .unwrap_err();
        assert_eq!(err.code, "model_too_large");

        // Case 2: native_working_set_bytes = Some(0) disables streaming reduction and fails closed on 16G.
        let budget_16g = DualGateBudget::for_host_memory(16 * GIB);
        let zero_ws_lane = krea_spec.image_lane_memory_for_budget_with_working_set(
            ResidencyMode::StagedStreaming,
            Some(&budget_16g),
            Some(0),
        );
        assert_eq!(zero_ws_lane.wired, 12 * GIB);
        let mut zero_ws_engine = AdmissionEngine::new(
            AdmissionConfig {
                budget: budget_16g,
                max_queued: 8,
                max_queue_bytes: 4096,
                max_stall_ms: 60_000,
                native_working_set_bytes: Some(0),
            },
            ModelRegistry::new(vec![krea_spec]).unwrap(),
        )
        .unwrap();
        let err = zero_ws_engine
            .enqueue(
                QueueRequest {
                    model_id: "krea2".into(),
                    lane_memory: zero_ws_lane,
                    payload_bytes: 1,
                    enqueued_at_ms: 10,
                },
                10,
                16 * GIB,
            )
            .unwrap_err();
        assert_eq!(err.code, "model_too_large");
    }

    #[test]
    fn explicit_lane_base_bytes_floor_preserved() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("krea2-base");
        let dit = root.join("transformer.safetensors");
        let te = root.join("text_encoder");
        let vae = root.join("vae.safetensors");
        let tok = root.join("tokenizer.json");
        write_sparse_weight(
            &dit,
            12 * GIB,
            r#"{"model.diffusion_model.txtfusion.layerwise_blocks.0.weight": {}}"#,
        );
        write_sparse_weight(&te.join("model.safetensors"), 8 * GIB, "{}");
        write_sparse_weight(&vae, 512 * MIB, "{}");
        std::fs::write(&tok, "{}").unwrap();

        let entry = crate::config::ModelEntryConfig {
            path: Some(dit),
            text_encoder: Some(te),
            vae: Some(vae),
            tokenizer: Some(tok),
            lane_base_bytes: Some(14 * GIB),
            ..Default::default()
        };
        let spec =
            ModelSpec::from_config_entry("krea2", &entry, &crate::config::Config::default())
                .unwrap();
        assert!(spec.image_profile.as_ref().expect("profile").explicit_lane_base);

        let budget_16g = DualGateBudget::for_host_memory(16 * GIB);
        let lane =
            spec.image_lane_memory_for_budget(ResidencyMode::StagedStreaming, Some(&budget_16g));
        assert!(lane.peak >= 14 * GIB);
        assert!(lane.peak > budget_16g.policy_cap_bytes);

        let mut engine = AdmissionEngine::new(
            AdmissionConfig {
                budget: budget_16g,
                max_queued: 8,
                max_queue_bytes: 4096,
                max_stall_ms: 60_000,
                native_working_set_bytes: None,
            },
            ModelRegistry::new(vec![spec]).unwrap(),
        )
        .unwrap();
        let err = engine
            .enqueue(
                QueueRequest {
                    model_id: "krea2".into(),
                    lane_memory: lane,
                    payload_bytes: 1,
                    enqueued_at_ms: 10,
                },
                10,
                16 * GIB,
            )
            .unwrap_err();
        assert_eq!(err.code, "model_too_large");
    }

    #[test]
    fn low_policy_cap_does_not_trigger_false_te_streaming_on_32g() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        let temp = tempfile::tempdir().unwrap();

        // 32G host (native working set 24 GiB) with tight TOML caps (metal=11.5G, policy=13G).
        // C++ compares 16 GiB MOSS TE against 88% of 24 GiB (21.12 GiB), keeping TE resident.
        let moss_spec = build_moss_spec(
            &temp.path().join("moss-32g-low-policy"),
            6 * GIB,
            16 * GIB,
            512 * MIB,
            false,
        );
        let tight_budget = DualGateBudget {
            metal_cap_bytes: 11 * GIB + 512 * MIB,
            policy_cap_bytes: 13 * GIB,
            os_reserve_bytes: 3 * GIB,
            max_active_lanes: 4,
        };
        let lane = moss_spec.image_lane_memory_for_budget_with_working_set(
            ResidencyMode::StagedStreaming,
            Some(&tight_budget),
            Some(24 * GIB),
        );
        assert_eq!(lane.wired, 16 * GIB);

        let mut engine = AdmissionEngine::new(
            AdmissionConfig {
                budget: tight_budget,
                max_queued: 8,
                max_queue_bytes: 4096,
                max_stall_ms: 60_000,
                native_working_set_bytes: Some(24 * GIB),
            },
            ModelRegistry::new(vec![moss_spec]).unwrap(),
        )
        .unwrap();
        let err = engine
            .enqueue(
                QueueRequest {
                    model_id: "moss".into(),
                    lane_memory: lane,
                    payload_bytes: 1,
                    enqueued_at_ms: 10,
                },
                10,
                32 * GIB,
            )
            .unwrap_err();
        assert_eq!(err.code, "model_too_large");
    }

    #[test]
    fn moss_te_ignores_non_language_tensors_for_streaming_decision() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("moss-vision-te");

        // MOSS TE file has 8 GiB model.language_model.* weights + 2 GiB model.layers.0.extra.weight.
        // Native MOSS loader only keeps model.language_model.* tensors, so 8 + 1 <= 10.12 GiB stays resident.
        let lm_end = 8 * GIB;
        let extra_end = 10 * GIB;
        let te_header = format!(
            r#"{{"model.language_model.layers.0.weight":{{"dtype":"BF16","shape":[1],"data_offsets":[0,{lm_end}]}},"model.layers.0.extra.weight":{{"dtype":"BF16","shape":[1],"data_offsets":[{lm_end},{extra_end}]}}}}"#
        );
        let te_file = root.join("text_encoder/model.safetensors");
        write_sparse_weight(&root.join("transformer/model.safetensors"), 6 * GIB, "{}");
        write_sparse_weight(&root.join("vae/model.safetensors"), 512 * MIB, "{}");
        write_sparse_weight(
            &te_file,
            extra_end + 8 + te_header.len() as u64,
            &te_header,
        );
        std::fs::create_dir_all(root.join("tokenizer")).unwrap();
        std::fs::write(root.join("tokenizer/tokenizer.json"), "{}").unwrap();

        let entry = crate::config::ModelEntryConfig {
            path: Some(root.clone()),
            kind: crate::config::ModelKindConfig::MossImage,
            ..Default::default()
        };
        let moss_spec =
            ModelSpec::from_config_entry("moss", &entry, &crate::config::Config::default())
                .unwrap();
        let moss_profile = moss_spec.image_profile.as_ref().expect("moss profile");
        assert!(moss_profile.text_encoder_streamable);
        assert_eq!(moss_profile.text_encoder_bytes, 8 * GIB);

        // Extensionless symlink to the same 8G + 2G file inspects by content and still counts 8 GiB.
        let symlink_te = temp.path().join("te_blob_link");
        std::os::unix::fs::symlink(&te_file, &symlink_te).unwrap();
        let symlink_entry = crate::config::ModelEntryConfig {
            path: Some(root.clone()),
            kind: crate::config::ModelKindConfig::MossImage,
            text_encoder: Some(symlink_te),
            ..Default::default()
        };
        let symlink_spec =
            ModelSpec::from_config_entry("moss-link", &symlink_entry, &crate::config::Config::default())
                .unwrap();
        let symlink_profile = symlink_spec.image_profile.expect("symlink profile");
        assert!(symlink_profile.text_encoder_streamable);
        assert_eq!(symlink_profile.text_encoder_bytes, 8 * GIB);

        // Empty header "{}" fails header verification: text_encoder_streamable == false and no TE streaming.
        let unverified_root = temp.path().join("moss-unverified-te");
        write_sparse_weight(&unverified_root.join("transformer/model.safetensors"), 6 * GIB, "{}");
        write_sparse_weight(&unverified_root.join("vae/model.safetensors"), 512 * MIB, "{}");
        write_sparse_weight(&unverified_root.join("text_encoder/model.safetensors"), 12 * GIB, "{}");
        std::fs::create_dir_all(unverified_root.join("tokenizer")).unwrap();
        std::fs::write(unverified_root.join("tokenizer/tokenizer.json"), "{}").unwrap();
        let unverified_entry = crate::config::ModelEntryConfig {
            path: Some(unverified_root),
            kind: crate::config::ModelKindConfig::MossImage,
            ..Default::default()
        };
        let unverified_spec = ModelSpec::from_config_entry(
            "moss-unverified",
            &unverified_entry,
            &crate::config::Config::default(),
        )
        .unwrap();
        let unverified_profile = unverified_spec.image_profile.as_ref().expect("unverified profile");
        assert!(!unverified_profile.text_encoder_streamable);
        assert_eq!(unverified_profile.text_encoder_bytes, 12 * GIB);
        let budget_16g = DualGateBudget::for_host_memory(16 * GIB);
        let unverified_lane = unverified_spec.image_lane_memory_for_budget(
            ResidencyMode::StagedStreaming,
            Some(&budget_16g),
        );
        assert_eq!(unverified_lane.wired, 12 * GIB);
        assert!(unverified_lane.wired > budget_16g.metal_cap_bytes);

        let moss_lane = moss_spec.image_lane_memory_for_budget_with_working_set(
            ResidencyMode::StagedStreaming,
            Some(&budget_16g),
            Some(budget_16g.metal_cap_bytes),
        );
        assert_eq!(moss_lane.wired, 8 * GIB);

        let text_dir = temp.path().join("text-4g-vis");
        write_sparse_weight(&text_dir.join("model.safetensors"), 4 * GIB, "{}");
        let text_entry = crate::config::ModelEntryConfig {
            path: Some(text_dir),
            kind: crate::config::ModelKindConfig::Text,
            min_residency_ms: Some(0),
            ..Default::default()
        };
        let idle_text =
            ModelSpec::from_config_entry("text", &text_entry, &crate::config::Config::default())
                .unwrap();

        let mut engine = AdmissionEngine::new(
            AdmissionConfig {
                budget: budget_16g,
                max_queued: 8,
                max_queue_bytes: 4096,
                max_stall_ms: 60_000,
                native_working_set_bytes: Some(budget_16g.metal_cap_bytes),
            },
            ModelRegistry::new(vec![idle_text, moss_spec]).unwrap(),
        )
        .unwrap();
        engine.mark_preloaded("text", 4 * GIB, 4 * GIB, 1, 0, 0).unwrap();

        let (_, acts) = engine
            .enqueue(
                QueueRequest {
                    model_id: "moss".into(),
                    lane_memory: moss_lane,
                    payload_bytes: 1,
                    enqueued_at_ms: 100,
                },
                100,
                16 * GIB,
            )
            .expect("staged MOSS should start staged load");
        let Some(Action::StartLoad {
            generation: load_gen,
            op_id: load_op,
            ..
        }) = acts.into_iter().find(|a| matches!(a, Action::StartLoad { .. }))
        else {
            panic!("expected StartLoad for moss");
        };

        let (load_ok, load_acts) =
            engine.on_load_complete("moss", load_gen, load_op, 0, 0, 110, 110, 16 * GIB);
        assert!(load_ok);
        let Some(Action::EvictL2 {
            model_id: ev_id,
            generation: ev_gen,
            op_id: ev_op,
            ..
        }) = load_acts.into_iter().find(|a| matches!(a, Action::EvictL2 { .. }))
        else {
            panic!("expected EvictL2 for 4 GiB text model when 8 GiB language TE + 4 GiB > 11.5 GiB");
        };
        assert_eq!(ev_id, "text");

        let (ev_ok, post_evict) = engine.on_evict_complete("text", ev_gen, ev_op, 120, 16 * GIB);
        assert!(ev_ok);
        assert!(post_evict.iter().any(|a| matches!(a, Action::Admit(g) if g.model_id == "moss")));
    }

    #[test]
    fn embed_admission_keeps_idle_text_resident_when_image_embed_streams() {
        use crate::registry::{
            StreamingEnvOverrides, staged_image_streaming_memory_with_overrides,
        };

        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("moss");
        let encoder = root.join("text_encoder/model.safetensors");
        let embed_end = 2 * GIB;
        let encoder_end = 8 * GIB;
        let norm_start = encoder_end - 8192;
        let header = format!(
            r#"{{"model.language_model.embed_tokens.weight":{{"dtype":"BF16","shape":[262144,4096],"data_offsets":[0,{embed_end}]}},"model.language_model.layers.0.weight":{{"dtype":"BF16","shape":[786431,4096],"data_offsets":[{embed_end},{norm_start}]}},"model.language_model.norm.weight":{{"dtype":"BF16","shape":[4096],"data_offsets":[{norm_start},{encoder_end}]}}}}"#
        );
        write_sparse_weight(&encoder, encoder_end + 8 + header.len() as u64, &header);
        write_sparse_weight(&root.join("transformer/model.safetensors"), 4 * GIB, "{}");
        write_sparse_weight(&root.join("vae/model.safetensors"), 512 * MIB, "{}");
        std::fs::create_dir_all(root.join("tokenizer")).unwrap();
        std::fs::write(root.join("tokenizer/tokenizer.json"), "{}").unwrap();
        let config = crate::config::Config::default();
        let image = ModelSpec::from_config_entry(
            "moss",
            &crate::config::ModelEntryConfig {
                path: Some(root),
                kind: crate::config::ModelKindConfig::MossImage,
                text_encoder: Some(encoder),
                ..Default::default()
            },
            &config,
        )
        .unwrap();
        let profile = image.image_profile.as_ref().unwrap();
        assert_eq!(profile.text_encoder_bytes, 8 * GIB);
        assert_eq!(profile.text_encoder_embed_bytes, 2 * GIB);

        let text_dir = temp.path().join("text");
        write_sparse_weight(&text_dir.join("model.safetensors"), 4 * GIB, "{}");
        let text = ModelSpec::from_config_entry(
            "text",
            &crate::config::ModelEntryConfig {
                path: Some(text_dir),
                kind: crate::config::ModelKindConfig::Text,
                min_residency_ms: Some(0),
                ..Default::default()
            },
            &config,
        )
        .unwrap();

        let budget = DualGateBudget::for_host_memory(16 * GIB);
        for force_resident in [false, true] {
            let working_set = Some(budget.metal_cap_bytes);
            let lane_memory = staged_image_streaming_memory_with_overrides(
                &profile,
                &budget,
                working_set,
                StreamingEnvOverrides {
                    te_embed_force_resident: force_resident,
                    ..Default::default()
                },
            );
            assert_eq!(
                lane_memory.wired,
                if force_resident { 8 * GIB } else { 6 * GIB }
            );
            let mut engine = AdmissionEngine::new(
                AdmissionConfig {
                    budget,
                    max_queued: 8,
                    max_queue_bytes: 4096,
                    max_stall_ms: 60_000,
                    native_working_set_bytes: working_set,
                },
                ModelRegistry::new(vec![text.clone(), image.clone()]).unwrap(),
            )
            .unwrap();
            engine
                .mark_preloaded("text", 4 * GIB, 4 * GIB, 1, 0, 0)
                .unwrap();
            let (_, actions) = engine
                .enqueue(
                    QueueRequest {
                        model_id: "moss".into(),
                        lane_memory,
                        payload_bytes: 1,
                        enqueued_at_ms: 100,
                    },
                    100,
                    16 * GIB,
                )
                .unwrap();
            assert!(!actions.iter().any(|a| matches!(a, Action::EvictL2 { .. })));
            let Some(Action::StartLoad {
                generation, op_id, ..
            }) = actions
                .into_iter()
                .find(|a| matches!(a, Action::StartLoad { .. }))
            else {
                panic!("expected staged load");
            };
            let (ok, actions) =
                engine.on_load_complete("moss", generation, op_id, 0, 0, 110, 110, 16 * GIB);
            assert!(ok);
            assert_eq!(
                actions
                    .iter()
                    .any(|a| matches!(a, Action::EvictL2 { model_id, .. } if model_id == "text")),
                force_resident,
            );
            assert_eq!(
                actions
                    .iter()
                    .any(|a| matches!(a, Action::Admit(grant) if grant.model_id == "moss")),
                !force_resident,
            );
        }
    }

    #[test]
    fn moss_convrot_admits_with_idle_text_but_exact_requires_eviction() {
        use crate::backend::{GenerationOptions, ImageEngineBackend, ImageJob, PreparedImage};
        use crate::config::ModelEntryConfig;
        use crate::native::{CatalogImageEntry, NativeImages};
        use crate::registry::{
            StreamingEnvOverrides, staged_image_streaming_memory_with_overrides,
        };
        use vesperforge::precision::PrecisionMode;
        use vesperforge::protocol::ImageSizeSpec;

        const GIB: u64 = 1 << 30;
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("moss");
        let mut image = build_moss_spec(&root, 8 * GIB, GIB, GIB, false);
        image.residency_mode = ResidencyMode::StagedStreaming;
        image.precision = PrecisionMode::Auto;
        let profile = image.image_profile.as_mut().unwrap();
        profile.transformer_convrot_savings_bytes = 3 * GIB;
        profile.transformer_convrot_max_block_bytes = GIB / 8;
        let profile = profile.clone();
        let budget = DualGateBudget {
            metal_cap_bytes: 12 * GIB,
            policy_cap_bytes: 16 * GIB,
            os_reserve_bytes: 0,
            max_active_lanes: 2,
        };
        let lane = staged_image_streaming_memory_with_overrides(
            &profile, &budget, None, StreamingEnvOverrides::default(),
        );
        assert_eq!(lane.wired, 6 * GIB);

        let tokenizer = root.join("tokenizer/tokenizer.json");
        std::fs::write(&tokenizer, r#"{
            "version":"1.0", "truncation":null, "padding":null, "added_tokens":[],
            "normalizer":null, "pre_tokenizer":null, "post_processor":null, "decoder":null,
            "model":{"type":"WordLevel","vocab":{"hello":0},"unk_token":"hello"}
        }"#).unwrap();
        let mut config = ModelEntryConfig {
            path: Some(root),
            tokenizer: Some(tokenizer),
            ..Default::default()
        }.to_image_model_config("moss").unwrap();
        config.lane_wired_bytes = image.full_wired_bytes;
        config.lane_peak_bytes = image.full_peak_bytes;
        let backend = NativeImages::from_catalog(
            BTreeMap::from([("moss".into(), CatalogImageEntry {
                config,
                precision: PrecisionMode::Auto,
                residency: ResidencyMode::StagedStreaming,
                lane_memory: lane,
            })]),
            BTreeMap::new(), None, None,
        ).unwrap();
        backend.configure_budget(budget, [&image]);
        let PreparedImage::Device(exact) = backend.prepare_on_device(ImageJob::Generate {
            model: "moss".into(),
            prompt: "hello".into(),
            negative_prompt: None,
            size: ImageSizeSpec::Exact { width: 512, height: 512 },
            base: None,
            mask: None,
            controls: Vec::new(),
            references: Vec::new(),
            strength: None,
            loras: Vec::new(),
            post_processors: Vec::new(),
            seed: Some(0),
            options: GenerationOptions {
                precision: Some(vesperforge::precision::ImagePrecision::Exact),
                ..Default::default()
            },
        }).unwrap() else {
            panic!("expected a prepared MOSS device stage");
        };
        assert_eq!(exact.memory, Memory { wired: 9 * GIB, peak: 11 * GIB });

        let text_dir = temp.path().join("text");
        write_sparse_weight(&text_dir.join("model.safetensors"), 4 * GIB, "{}");
        let text = ModelSpec::from_config_entry(
            "text",
            &ModelEntryConfig { path: Some(text_dir), min_residency_ms: Some(0), ..Default::default() },
            &crate::config::Config::default(),
        ).unwrap();
        // Disable hardware detection for the engine's model-level checks.
        // The per-request budgets still exercise both projection paths.
        image.precision = PrecisionMode::Exact;
        for (memory, needs_eviction) in [(lane, false), (exact.memory, true)] {
            let mut engine = AdmissionEngine::new(
                AdmissionConfig {
                    budget,
                    max_queued: 8,
                    max_queue_bytes: 4096,
                    max_stall_ms: 60_000,
                    native_working_set_bytes: None,
                },
                ModelRegistry::new(vec![text.clone(), image.clone()]).unwrap(),
            ).unwrap();
            engine.mark_preloaded("text", 4 * GIB, 4 * GIB, 1, 0, 0).unwrap();
            let (_, actions) = engine.enqueue(
                QueueRequest {
                    model_id: "moss".into(),
                    lane_memory: memory,
                    payload_bytes: 1,
                    enqueued_at_ms: 100,
                },
                100, 16 * GIB,
            ).unwrap();
            let (generation, op_id) = actions.iter().find_map(|action| match action {
                Action::StartLoad { generation, op_id, .. } => Some((*generation, *op_id)),
                _ => None,
            }).expect("expected staged load");
            let (loaded, actions) =
                engine.on_load_complete("moss", generation, op_id, 0, 0, 110, 110, 16 * GIB);
            assert!(loaded);
            assert_eq!(actions.iter().any(|a| matches!(a, Action::EvictL2 { model_id, .. } if model_id == "text")), needs_eviction);
            assert_eq!(actions.iter().any(|a| matches!(a, Action::Admit(grant) if grant.model_id == "moss")), !needs_eviction);
        }
    }

    #[test]
    fn forced_resident_env_disables_streaming_reduction() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;

        let temp = tempfile::tempdir().unwrap();
        let budget_16g = DualGateBudget::for_host_memory(16 * GIB);
        let krea_spec = build_krea2_spec(&temp.path().join("krea2-env"), 12 * GIB, 8 * GIB, 512 * MIB);
        let profile = krea_spec.image_profile.as_ref().expect("krea2 profile");

        // Forced resident DiT override disables DiT streaming without mutating process env.
        let dit_forced = crate::registry::staged_image_streaming_memory_with_overrides(
            &profile,
            &budget_16g,
            None,
            crate::registry::StreamingEnvOverrides {
                te_force_resident: false,
                te_embed_force_resident: false,
                dit_force_resident: true,
                ..Default::default()
            },
        );
        assert!(dit_forced.wired >= 12 * GIB);
        assert!(dit_forced.wired > budget_16g.metal_cap_bytes);

        // Forced resident TE override disables TE streaming for 12 GiB TE on 16G.
        let te_heavy_profile = crate::registry::ImageComponentProfile {
            text_encoder_bytes: 12 * GIB,
            text_encoder_layer_bytes: 12 * GIB,
            ..profile.clone()
        };
        let te_forced = crate::registry::staged_image_streaming_memory_with_overrides(
            &te_heavy_profile,
            &budget_16g,
            None,
            crate::registry::StreamingEnvOverrides {
                te_force_resident: true,
                te_embed_force_resident: false,
                dit_force_resident: false,
                ..Default::default()
            },
        );
        assert!(te_forced.wired >= 12 * GIB);
        assert!(te_forced.wired > budget_16g.metal_cap_bytes);
    }

    #[test]
    fn anima_te_never_streams_even_with_36_layers() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("anima-36l");
        let dit = root.join("transformer.safetensors");
        let te = root.join("text_encoder");
        let vae = root.join("vae.safetensors");
        let tok = root.join("tokenizer.json");
        let t5 = root.join("t5_tokenizer.json");

        // Anima TE with 36 layers (7 GiB total) + 4 GiB DiT.
        let te_hdr = format!(
            r#"{{"model.layers.35.weight":{{"dtype":"BF16","shape":[1],"data_offsets":[0,{}]}}}}"#,
            7 * GIB
        );
        write_sparse_weight(&dit, 4 * GIB, r#"{"net.llm_adapter.weight": {}}"#);
        write_sparse_weight(
            &te.join("model.safetensors"),
            7 * GIB + 8 + te_hdr.len() as u64,
            &te_hdr,
        );
        write_sparse_weight(&vae, 512 * MIB, "{}");
        std::fs::write(&tok, "{}").unwrap();
        std::fs::write(&t5, "{}").unwrap();

        let entry = crate::config::ModelEntryConfig {
            path: Some(dit),
            text_encoder: Some(te),
            vae: Some(vae),
            tokenizer: Some(tok),
            t5_tokenizer: Some(t5),
            ..Default::default()
        };
        let anima_spec =
            ModelSpec::from_config_entry("anima", &entry, &crate::config::Config::default())
                .unwrap();
        let profile = anima_spec.image_profile.as_ref().expect("anima profile");
        assert!(!profile.text_encoder_streamable);
        assert!(profile.text_encoder_bytes >= 7 * GIB);

        let budget_16g = DualGateBudget::for_host_memory(16 * GIB);
        let anima_lane = anima_spec
            .image_lane_memory_for_budget(ResidencyMode::StagedStreaming, Some(&budget_16g));
        assert!(anima_lane.wired >= 7 * GIB);

        // Alongside 5 GiB idle text on 16G (5 + 7 = 12 > 11.5), Anima triggers EvictL2.
        let text_dir = temp.path().join("text-5g-anima");
        write_sparse_weight(&text_dir.join("model.safetensors"), 5 * GIB, "{}");
        let text_entry = crate::config::ModelEntryConfig {
            path: Some(text_dir),
            kind: crate::config::ModelKindConfig::Text,
            min_residency_ms: Some(0),
            ..Default::default()
        };
        let idle_text =
            ModelSpec::from_config_entry("text", &text_entry, &crate::config::Config::default())
                .unwrap();

        let mut engine = AdmissionEngine::new(
            AdmissionConfig {
                budget: budget_16g,
                max_queued: 8,
                max_queue_bytes: 4096,
                max_stall_ms: 60_000,
                native_working_set_bytes: None,
            },
            ModelRegistry::new(vec![idle_text, anima_spec]).unwrap(),
        )
        .unwrap();
        engine.mark_preloaded("text", 5 * GIB, 5 * GIB, 1, 0, 0).unwrap();

        let (_, acts) = engine
            .enqueue(
                QueueRequest {
                    model_id: "anima".into(),
                    lane_memory: anima_lane,
                    payload_bytes: 1,
                    enqueued_at_ms: 100,
                },
                100,
                16 * GIB,
            )
            .expect("staged Anima should start staged load");
        let Some(Action::StartLoad {
            generation: load_gen,
            op_id: load_op,
            ..
        }) = acts.into_iter().find(|a| matches!(a, Action::StartLoad { .. }))
        else {
            panic!("expected StartLoad for anima");
        };
        let (load_ok, load_acts) =
            engine.on_load_complete("anima", load_gen, load_op, 0, 0, 110, 110, 16 * GIB);
        assert!(load_ok);
        assert!(
            load_acts.iter().any(|a| matches!(a, Action::EvictL2 { model_id, .. } if model_id == "text")),
            "expected EvictL2 for 5 GiB text model when unstreamed 7 GiB Anima TE + 5 GiB > 11.5 GiB"
        );
    }

    #[test]
    fn te_index_json_ignores_unreferenced_stale_shard() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("krea2-index");
        let dit = root.join("transformer.safetensors");
        let te = root.join("text_encoder");
        let vae = root.join("vae.safetensors");
        let tok = root.join("tokenizer.json");

        // Active shard holds 7 GiB language weights; stale unreferenced shard holds 2 GiB.
        write_sparse_weight(
            &dit,
            4 * GIB,
            r#"{"model.diffusion_model.txtfusion.layerwise_blocks.0.weight": {}}"#,
        );
        write_sparse_te_weight(&te.join("model-00001.safetensors"), 7 * GIB);
        write_sparse_te_weight(&te.join("stale-unused.safetensors"), 2 * GIB);
        std::fs::write(
            te.join("model.safetensors.index.json"),
            r#"{"weight_map":{"model.language_model.layers.0.weight":"model-00001.safetensors"}}"#,
        )
        .unwrap();
        write_sparse_weight(&vae, 512 * MIB, "{}");
        std::fs::write(&tok, "{}").unwrap();

        let entry = crate::config::ModelEntryConfig {
            path: Some(dit),
            text_encoder: Some(te),
            vae: Some(vae),
            tokenizer: Some(tok),
            ..Default::default()
        };
        let krea_spec =
            ModelSpec::from_config_entry("krea2", &entry, &crate::config::Config::default())
                .unwrap();
        let profile = krea_spec.image_profile.as_ref().expect("krea2 profile");
        assert!(profile.text_encoder_streamable);
        assert_eq!(profile.text_encoder_bytes, 7 * GIB);

        // On 16G (stream_budget 8.175 GiB), 7 + 1 = 8 <= 8.175 keeps TE resident at 7 GiB.
        // With 5 GiB idle text (5 + 7 = 12 > 11.5), Krea 2 triggers EvictL2 instead of false streaming.
        let budget_16g = DualGateBudget::for_host_memory(16 * GIB);
        let krea_lane = krea_spec
            .image_lane_memory_for_budget(ResidencyMode::StagedStreaming, Some(&budget_16g));
        assert_eq!(krea_lane.wired, 7 * GIB);

        let text_dir = temp.path().join("text-5g-idx");
        write_sparse_weight(&text_dir.join("model.safetensors"), 5 * GIB, "{}");
        let text_entry = crate::config::ModelEntryConfig {
            path: Some(text_dir),
            kind: crate::config::ModelKindConfig::Text,
            min_residency_ms: Some(0),
            ..Default::default()
        };
        let idle_text =
            ModelSpec::from_config_entry("text", &text_entry, &crate::config::Config::default())
                .unwrap();

        let mut engine = AdmissionEngine::new(
            AdmissionConfig {
                budget: budget_16g,
                max_queued: 8,
                max_queue_bytes: 4096,
                max_stall_ms: 60_000,
                native_working_set_bytes: None,
            },
            ModelRegistry::new(vec![idle_text, krea_spec]).unwrap(),
        )
        .unwrap();
        engine.mark_preloaded("text", 5 * GIB, 5 * GIB, 1, 0, 0).unwrap();

        let (_, acts) = engine
            .enqueue(
                QueueRequest {
                    model_id: "krea2".into(),
                    lane_memory: krea_lane,
                    payload_bytes: 1,
                    enqueued_at_ms: 100,
                },
                100,
                16 * GIB,
            )
            .expect("staged Krea 2 should start staged load");
        let Some(Action::StartLoad {
            generation: load_gen,
            op_id: load_op,
            ..
        }) = acts.into_iter().find(|a| matches!(a, Action::StartLoad { .. }))
        else {
            panic!("expected StartLoad for krea2");
        };
        let (load_ok, load_acts) =
            engine.on_load_complete("krea2", load_gen, load_op, 0, 0, 110, 110, 16 * GIB);
        assert!(load_ok);
        assert!(
            load_acts.iter().any(|a| matches!(a, Action::EvictL2 { model_id, .. } if model_id == "text")),
            "expected EvictL2 for 5 GiB text model when 7 GiB indexed TE + 5 GiB > 11.5 GiB"
        );
    }

    #[test]
    fn moss_streamable_exact_admits_lower_wired_and_env_override_restores_full() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;

        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("moss-stream-exact");
        let transformer = root.join("transformer.safetensors");
        let vae = root.join("vae.safetensors");
        let mut entries = serde_json::Map::new();
        let mut offset = 0u64;
        let hidden = 3072u64;
        let ffn = 8192u64;
        for layer in 0..42usize {
            for (proj, shape) in [
                ("qkv", [3 * hidden, hidden]),
                ("o", [hidden, hidden]),
                ("ffn_up_gate", [2 * ffn, hidden]),
                ("ffn_down", [hidden, ffn]),
            ] {
                let end = offset + shape[0] * shape[1] * 2;
                entries.insert(
                    format!("layers.{layer}.proj.{proj}.weight"),
                    serde_json::json!({"dtype": "BF16", "shape": shape, "data_offsets": [offset, end]}),
                );
                offset = end;
            }
        }
        for (name, shape) in [
            ("layers.0.q_norm.weight", vec![128u64]),
            ("video_embedder.weight", vec![hidden, 128]),
            ("time_embedding.0.weight", vec![hidden, 256]),
        ] {
            let end = offset + shape.iter().product::<u64>() * 2;
            entries.insert(
                name.into(),
                serde_json::json!({"dtype": "BF16", "shape": shape, "data_offsets": [offset, end]}),
            );
            offset = end;
        }
        let header = serde_json::Value::Object(entries).to_string();
        let transformer_bytes = 8 + header.len() as u64 + offset;
        write_sparse_weight(&transformer, transformer_bytes, &header);
        write_sparse_weight(&vae, 512 * MIB, "{}");

        let entry = crate::config::ModelEntryConfig {
            path: Some(root),
            transformer: Some(transformer),
            vae: Some(vae),
            kind: crate::config::ModelKindConfig::MossImage,
            precision: vesperforge::precision::PrecisionMode::Exact,
            ..Default::default()
        };
        let spec =
            ModelSpec::from_config_entry("moss", &entry, &crate::config::Config::default())
                .unwrap();
        let profile = spec.image_profile.as_ref().expect("moss profile");
        assert!(profile.transformer_streamable);
        assert!(profile.transformer_stream_floor_bytes > 0);

        // On 12 GiB host (metal_cap ~ 8.5 GiB), unstreamed 9.5 GiB DiT+VAE would not fit,
        // whereas streamed Exact MOSS lowers wired below unstreamed and still includes +vae_bytes.
        let budget_12g = DualGateBudget::for_host_memory(12 * GIB);
        let streamed = crate::registry::staged_image_streaming_memory_with_overrides(
            &profile,
            &budget_12g,
            None,
            crate::registry::StreamingEnvOverrides {
                dit_convrot_force_bf16: true,
                dit_force_resident: false,
                ..Default::default()
            },
        );
        let forced_full = crate::registry::staged_image_streaming_memory_with_overrides(
            &profile,
            &budget_12g,
            None,
            crate::registry::StreamingEnvOverrides {
                dit_convrot_force_bf16: true,
                dit_force_resident: true,
                ..Default::default()
            },
        );
        assert_eq!(forced_full.wired, transformer_bytes + 512 * MIB);
        assert!(streamed.wired < forced_full.wired);
        assert!(streamed.wired >= profile.transformer_stream_floor_bytes + 512 * MIB);
        assert!(streamed.wired <= budget_12g.metal_cap_bytes);
        assert!(forced_full.wired > budget_12g.metal_cap_bytes);

        let mut engine = AdmissionEngine::new(
            AdmissionConfig {
                budget: budget_12g,
                max_queued: 4,
                max_queue_bytes: 4096,
                max_stall_ms: 60_000,
                native_working_set_bytes: None,
            },
            ModelRegistry::new(vec![spec]).unwrap(),
        )
        .unwrap();
        let admitted = engine.enqueue(
            QueueRequest {
                model_id: "moss".into(),
                lane_memory: streamed,
                payload_bytes: 1,
                enqueued_at_ms: 100,
            },
            100,
            12 * GIB,
        );
        assert!(admitted.is_ok(), "streamed Exact MOSS should be admitted on 12G: {admitted:?}");

        let rejected = engine.enqueue(
            QueueRequest {
                model_id: "moss".into(),
                lane_memory: forced_full,
                payload_bytes: 1,
                enqueued_at_ms: 101,
            },
            101,
            12 * GIB,
        );
        assert!(rejected.is_err(), "forced-resident Exact MOSS must fail admission on 12G");
    }

    #[test]
    fn anima_40l_streaming_admission_on_12g_and_eviction_on_16g() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;

        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("anima-40l");
        let dit = root.join("transformer.safetensors");
        let te = root.join("text_encoder");
        let vae = root.join("vae.safetensors");
        let tok = root.join("tokenizer.json");
        let t5 = root.join("t5_tokenizer.json");

        // Build a sparse 40-layer BF16 Anima DiT (~10.3 GiB on disk):
        // hidden=3072, q_out=3072, head_dim=128, text_dim=1024, ffn=12288, adaln_rank=256, out_dim=64.
        let mut cursor = 0u64;
        let mut parts = Vec::new();
        let mut add = |name: String, dtype: &str, shape: &[u64]| {
            let width = match dtype { "BF16" => 2u64, _ => 4u64 };
            let bytes = shape.iter().fold(width, |a, &d| a * d);
            let s = shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
            parts.push(format!(
                r#""{name}":{{"dtype":"{dtype}","shape":[{s}],"data_offsets":[{cursor},{}]}}"#,
                cursor + bytes
            ));
            cursor += bytes;
        };
        add("net.x_embedder.proj.1.weight".into(), "BF16", &[3072, 64]);
        add("net.final_layer.linear.weight".into(), "BF16", &[64, 3072]);
        add("net.llm_adapter.embed.weight".into(), "BF16", &[1024, 256]);
        for i in 0..40usize {
            add(format!("net.blocks.{i}.self_attn.q_proj.weight"), "BF16", &[3072, 3072]);
            add(format!("net.blocks.{i}.self_attn.k_proj.weight"), "BF16", &[3072, 3072]);
            add(format!("net.blocks.{i}.self_attn.v_proj.weight"), "BF16", &[3072, 3072]);
            add(format!("net.blocks.{i}.self_attn.output_proj.weight"), "BF16", &[3072, 3072]);
            add(format!("net.blocks.{i}.self_attn.q_norm.weight"), "BF16", &[128]);
            add(format!("net.blocks.{i}.cross_attn.q_proj.weight"), "BF16", &[3072, 3072]);
            add(format!("net.blocks.{i}.cross_attn.k_proj.weight"), "BF16", &[3072, 1024]);
            add(format!("net.blocks.{i}.cross_attn.v_proj.weight"), "BF16", &[3072, 1024]);
            add(format!("net.blocks.{i}.cross_attn.output_proj.weight"), "BF16", &[3072, 3072]);
            add(format!("net.blocks.{i}.mlp.layer1.weight"), "BF16", &[12288, 3072]);
            add(format!("net.blocks.{i}.mlp.layer2.weight"), "BF16", &[3072, 12288]);
            add(format!("net.blocks.{i}.adaln_modulation_self_attn.1.weight"), "BF16", &[256, 3072]);
        }
        let header = format!("{{{}}}", parts.join(","));
        write_sparse_weight(&dit, 8 + header.len() as u64 + cursor, &header);
        write_sparse_weight(&te.join("model.safetensors"), 1126 * MIB, "{}");
        write_sparse_weight(&vae, 512 * MIB, "{}");
        std::fs::write(&tok, "{}").unwrap();
        std::fs::write(&t5, "{}").unwrap();

        let entry = crate::config::ModelEntryConfig {
            path: Some(dit),
            text_encoder: Some(te),
            vae: Some(vae),
            tokenizer: Some(tok),
            t5_tokenizer: Some(t5),
            ..Default::default()
        };
        let spec = ModelSpec::from_config_entry("anima", &entry, &crate::config::Config::default()).unwrap();
        let profile = spec.image_profile.as_ref().expect("anima 40l profile");
        assert!(profile.transformer_streamable);
        assert!(!profile.text_encoder_streamable);
        assert!(profile.transformer_bytes >= 10 * GIB);

        // 12G budget: streamed Anima admits, while forced-resident and working_set=Some(0) fail.
        let budget_12g = DualGateBudget::for_host_memory(12 * GIB);
        let streamed_12g = crate::registry::staged_image_streaming_memory_with_overrides(
            &profile, &budget_12g, None, crate::registry::StreamingEnvOverrides::default(),
        );
        let forced_12g = crate::registry::staged_image_streaming_memory_with_overrides(
            &profile,
            &budget_12g,
            None,
            crate::registry::StreamingEnvOverrides { dit_force_resident: true, ..Default::default() },
        );
        let no_ws_12g = crate::registry::staged_image_streaming_memory_with_overrides(
            &profile, &budget_12g, Some(0), crate::registry::StreamingEnvOverrides::default(),
        );
        assert!(streamed_12g.wired <= budget_12g.metal_cap_bytes);
        assert!(forced_12g.wired > budget_12g.metal_cap_bytes);
        assert!(no_ws_12g.wired > budget_12g.metal_cap_bytes);

        let mut engine_12g = AdmissionEngine::new(
            AdmissionConfig {
                budget: budget_12g,
                max_queued: 4,
                max_queue_bytes: 4096,
                max_stall_ms: 60_000,
                native_working_set_bytes: None,
            },
            ModelRegistry::new(vec![spec.clone()]).unwrap(),
        )
        .unwrap();
        assert!(engine_12g.enqueue(
            QueueRequest { model_id: "anima".into(), lane_memory: streamed_12g, payload_bytes: 1, enqueued_at_ms: 100 },
            100, 12 * GIB,
        ).is_ok());
        assert!(engine_12g.enqueue(
            QueueRequest { model_id: "anima".into(), lane_memory: forced_12g, payload_bytes: 1, enqueued_at_ms: 101 },
            101, 12 * GIB,
        ).is_err());
        assert!(engine_12g.enqueue(
            QueueRequest { model_id: "anima".into(), lane_memory: no_ws_12g, payload_bytes: 1, enqueued_at_ms: 102 },
            102, 12 * GIB,
        ).is_err());

        // 16G budget with 4 GiB idle text model triggers EvictL2 and admits Anima.
        let budget_16g = DualGateBudget::for_host_memory(16 * GIB);
        let anima_16g = spec.image_lane_memory_for_budget(ResidencyMode::StagedStreaming, Some(&budget_16g));
        let text_dir = temp.path().join("text-4g-anima");
        write_sparse_weight(&text_dir.join("model.safetensors"), 4 * GIB, "{}");
        let text_entry = crate::config::ModelEntryConfig {
            path: Some(text_dir),
            kind: crate::config::ModelKindConfig::Text,
            min_residency_ms: Some(0),
            ..Default::default()
        };
        let idle_text = ModelSpec::from_config_entry("text", &text_entry, &crate::config::Config::default()).unwrap();

        let mut engine_16g = AdmissionEngine::new(
            AdmissionConfig {
                budget: budget_16g,
                max_queued: 4,
                max_queue_bytes: 4096,
                max_stall_ms: 60_000,
                native_working_set_bytes: None,
            },
            ModelRegistry::new(vec![idle_text, spec]).unwrap(),
        )
        .unwrap();
        engine_16g.mark_preloaded("text", 4 * GIB, 4 * GIB, 1, 0, 0).unwrap();
        let (_, acts) = engine_16g.enqueue(
            QueueRequest { model_id: "anima".into(), lane_memory: anima_16g, payload_bytes: 1, enqueued_at_ms: 100 },
            100, 16 * GIB,
        ).unwrap();
        let Some(Action::StartLoad { generation: load_gen, op_id: load_op, .. }) =
            acts.into_iter().find(|a| matches!(a, Action::StartLoad { .. }))
        else {
            panic!("expected StartLoad for anima");
        };
        let (load_ok, load_acts) =
            engine_16g.on_load_complete("anima", load_gen, load_op, 0, 0, 110, 110, 16 * GIB);
        assert!(load_ok);
        let Some(Action::EvictL2 { generation: evict_gen, op_id: evict_op, .. }) = load_acts
            .into_iter()
            .find(|a| matches!(a, Action::EvictL2 { model_id, .. } if model_id == "text"))
        else {
            panic!("expected EvictL2 for 4 GiB idle text model");
        };
        let (evict_ok, after_evict) =
            engine_16g.on_evict_complete("text", evict_gen, evict_op, 120, 16 * GIB);
        assert!(evict_ok);
        assert!(after_evict.iter().any(|a| matches!(a, Action::Admit(g) if g.model_id == "anima")));
    }

    #[test]
    fn same_model_pressure_suspend_enforces_500ms_wait_2s_cooldown_and_5s_escape() {
        let gib = 1024_u64 * 1024 * 1024;
        let config = crate::config::Config::parse_toml(
            r#"
            [models.alpha]
            path = "/example/alpha"
            kind = "text"
            lane_wired_bytes = 1073741824
            idle_ttl_seconds = 0
            min_residency_ms = 0
            "#,
        )
        .unwrap();
        let registry = ModelRegistry::from_config(&config).unwrap();
        let avail = 3 * gib;
        let mut engine = AdmissionEngine::new(
            AdmissionConfig {
                budget: DualGateBudget {
                    metal_cap_bytes: 2 * gib,
                    policy_cap_bytes: 2 * gib,
                    os_reserve_bytes: 0,
                    max_active_lanes: 4,
                },
                max_queued: 8,
                max_queue_bytes: 4096,
                max_stall_ms: 60_000,
                native_working_set_bytes: None,
            },
            registry,
        )
        .unwrap();
        engine.mark_preloaded("alpha", gib, gib, 1, 0, 0).unwrap();

        let lane_1g = Memory {
            wired: gib,
            peak: gib,
        };
        let (_, acts1) = engine
            .enqueue(
                QueueRequest {
                    model_id: "alpha".to_owned(),
                    lane_memory: lane_1g,
                    payload_bytes: 1,
                    enqueued_at_ms: 0,
                },
                0,
                avail,
            )
            .unwrap();
        let grant1 = acts1
            .into_iter()
            .find_map(|a| match a {
                Action::Admit(g) => Some(g),
                _ => None,
            })
            .expect("first lane admitted");
        engine.activate_grant(grant1.grant_id, 0, 0);

        // Second request queues at t=0 blocked by memory shortfall.
        let _ = engine
            .enqueue(
                QueueRequest {
                    model_id: "alpha".to_owned(),
                    lane_memory: lane_1g,
                    payload_bytes: 1,
                    enqueued_at_ms: 0,
                },
                0,
                avail,
            )
            .unwrap();

        // Wait times under 500ms do not trigger same-model spill.
        assert!(!engine.has_same_model_pressured_waiter("alpha", 50, 500));
        assert!(!engine.has_same_model_pressured_waiter("alpha", 499, 500));
        assert!(engine.has_same_model_pressured_waiter("alpha", 500, 500));

        // First same-model spill succeeds at t=500 and records last_same_model_spill_ms.
        engine
            .release_grant_for_suspend_deferred(grant1.grant_id, 10, 500, 500)
            .unwrap();
        let (admitted, acts2) = engine.schedule_after_same_model_suspend("alpha", 500, avail);
        assert!(admitted);
        assert_eq!(engine.slots["alpha"].last_same_model_spill_ms, Some(500));
        let grant2 = acts2
            .into_iter()
            .find_map(|a| match a {
                Action::Admit(g) => Some(g),
                _ => None,
            })
            .expect("second lane admitted");
        engine.activate_grant(grant2.grant_id, 500, 500);
        // Clear the suspended lane so the third waiter is blocked strictly by memory shortfall.
        let _ = engine.drop_suspended_lanes("alpha", &[10], 500, 500, avail);

        // Third request queues at t=1000. At t=1500 it has waited 500ms, but only 1000ms elapsed
        // since the previous spill, so the 2000ms cooldown blocks it.
        let _ = engine
            .enqueue(
                QueueRequest {
                    model_id: "alpha".to_owned(),
                    lane_memory: lane_1g,
                    payload_bytes: 1,
                    enqueued_at_ms: 1_000,
                },
                1_000,
                avail,
            )
            .unwrap();
        assert!(!engine.has_same_model_pressured_waiter("alpha", 1_500, 500));
        // min_wait_ms == 0 remains exact for in-flight checks.
        assert!(engine.has_same_model_pressured_waiter("alpha", 1_500, 0));
        assert!(!engine.has_same_model_pressured_waiter("alpha", 2_499, 500));
        // Cooldown expires at t=2500 (2000ms after t=500).
        assert!(engine.has_same_model_pressured_waiter("alpha", 2_500, 500));

        // Escape hatch: a waiter waiting >= 5000ms bypasses cooldown even right after a spill.
        engine.slots.get_mut("alpha").unwrap().last_same_model_spill_ms = Some(5_500);
        assert!(!engine.has_same_model_pressured_waiter("alpha", 5_999, 500));
        assert!(engine.has_same_model_pressured_waiter("alpha", 6_000, 500));

        // Escape hatch: when active_lanes == 0, cooldown does not block admission recovery.
        engine.slots.get_mut("alpha").unwrap().active_lanes = 0;
        assert!(engine.has_same_model_pressured_waiter("alpha", 5_600, 500));
    }
}
