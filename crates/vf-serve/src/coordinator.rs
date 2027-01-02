use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock, Weak, mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use tokio::sync::{OwnedSemaphorePermit, Semaphore, oneshot};
use tokio_util::sync::CancellationToken;
use vesperforge::text_engine::Device;

use crate::admission::{
    Action, AdmissionConfig, AdmissionEngine, AdmittedGrant, HostMemory, ModelSlot, QueueRequest,
    RequestEnvelopes, Shortfall, SlotState,
};
use crate::backend::{Fault, ImageDevice, Memory, Result};
use crate::governor::{DualGateBudget, WorkClass};
use crate::registry::{ModelRegistry, ModelSnapshot, ModelSpec};
use crate::text_api::{BatchEvent, TextBatch, TextLane};

const DEFAULT_MODEL_KEY: &str = "__default__";

pub(crate) trait Work {
    fn class(&self) -> WorkClass;
    fn runnable(&self) -> bool;
    fn waiting_io(&self) -> bool {
        false
    }
    fn set_wake(&mut self, _wake: Arc<dyn Fn() + Send + Sync>) {}
    fn cancelled(&self) -> bool;
    /// Returns true when the lease can be released.
    fn advance(&mut self) -> bool;
    fn advance_with(&mut self, _images: &mut BTreeMap<String, Box<dyn ImageDevice>>) -> bool {
        self.advance()
    }
    fn l1_sync_model(&self) -> Option<&str> {
        None
    }
    fn abort_with(&mut self, _fault: Fault) {}
}

/// Incremental step emitted by a model shard loader on `vf-device`.
pub enum LoadStep {
    /// Progress percentage in `0..=100`. Yields back to higher-priority decode ticks.
    Progress(u8),
    /// Progress while the load waits for a CPU worker.
    WaitingIo(u8),
    /// Load completed with the initialized text device and measured resident memory.
    Ready {
        device: Box<dyn Device>,
        resident_wired: u64,
        resident_peak: u64,
    },
    /// Load completed with the initialized image or upscale device and measured resident memory.
    ReadyImage {
        device: Box<dyn ImageDevice>,
        resident_wired: u64,
        resident_peak: u64,
    },
}

/// Minimum queue wait before triggering cross-model pressure suspend.
pub(crate) const CROSS_MODEL_PRESSURE_SUSPEND_WAIT_MS: u64 = 50;
/// Minimum queue wait before triggering same-model pressure suspend.
pub(crate) const SAME_MODEL_PRESSURE_SUSPEND_WAIT_MS: u64 = 500;

/// Single-threaded loader executed in `WorkClass::ModelLoadShard` slices on `vf-device`.
pub trait ShardLoader {
    fn advance(&mut self) -> Result<LoadStep>;
    fn abort(&mut self) {}
}

/// Factory invoked on `vf-device` to begin loading a model's weights.
pub trait ModelLoader: Send + Sync + 'static {
    fn start_load(&self, spec: &ModelSpec) -> Result<Box<dyn ShardLoader>>;
    fn start_load_with_budget(
        &self,
        spec: &ModelSpec,
        _budget: &DualGateBudget,
    ) -> Result<Box<dyn ShardLoader>> {
        self.start_load(spec)
    }
    fn refresh_spec(&self, _spec: &mut ModelSpec, _budget: &DualGateBudget) -> Result<()> {
        Ok(())
    }
    fn sync_spec(&self, _spec: &ModelSpec) {}
}

type Factory = Box<dyn FnOnce() -> Box<dyn Work> + Send>;

enum Submission {
    Work(Factory, Lease),
    Text {
        model_id: String,
        lane: Box<TextLane>,
        lease: Lease,
    },
    DrainRetired(oneshot::Sender<()>),
    Enqueue {
        request: QueueRequest,
        vision_bytes: u64,
        aging_at_ms: Option<u64>,
        cancel: CancellationToken,
        grant_tx: oneshot::Sender<Result<AdmittedGrant>>,
        reply: oneshot::Sender<Result<u64>>,
    },
    RefreshCheckpoint {
        model_id: String,
        permit: OwnedSemaphorePermit,
        reply: oneshot::Sender<Result<()>>,
    },
    ValidateEnvelope {
        model_id: String,
        lane_memory: Memory,
        permit: OwnedSemaphorePermit,
        reply: oneshot::Sender<Result<()>>,
    },
    CancelTicket {
        ticket_id: u64,
    },
    ActivateGrant {
        grant_id: u64,
    },
    ReleaseGrant {
        grant_id: u64,
    },
    GrowGrant {
        grant_id: u64,
        more: Memory,
        reply: oneshot::Sender<Result<()>>,
    },
    ControlLoad {
        model_id: String,
        reply: oneshot::Sender<Result<ModelSnapshot>>,
    },
    ControlUnload {
        model_id: String,
        drain: bool,
        reply: oneshot::Sender<Result<ModelSnapshot>>,
    },
    TickAdmission {
        pressure_level: u64,
        reply: oneshot::Sender<()>,
    },
    SetSuspendMinTokens {
        min_tokens: u64,
    },
    SetResumeTimeout {
        timeout: Duration,
    },
    SuspendAndReserve {
        memory: Memory,
        reply: oneshot::Sender<Result<Lease>>,
    },
    Wake,
}

impl Submission {
    /// Whether someone waits for the device thread to take this submission.
    fn awaited(&self) -> bool {
        !matches!(
            self,
            Self::CancelTicket { .. }
                | Self::ActivateGrant { .. }
                | Self::ReleaseGrant { .. }
                | Self::Wake
        )
    }
}

/// Sends submissions to the device thread and counts the awaited ones that it has not taken.
#[derive(Clone)]
struct Outbox {
    tx: mpsc::Sender<Submission>,
    awaited: Arc<AtomicUsize>,
}

/// The device thread's end of an [`Outbox`].
struct Inbox {
    rx: mpsc::Receiver<Submission>,
    awaited: Arc<AtomicUsize>,
}

fn mailbox() -> (Outbox, Inbox) {
    let (tx, rx) = mpsc::channel();
    let awaited = Arc::new(AtomicUsize::new(0));
    (Outbox { tx, awaited: awaited.clone() }, Inbox { rx, awaited })
}

impl Outbox {
    fn send(&self, submission: Submission) -> std::result::Result<(), mpsc::SendError<Submission>> {
        if submission.awaited() {
            self.awaited.fetch_add(1, Ordering::Relaxed);
        }
        self.tx.send(submission)
    }
}

impl Inbox {
    /// Whether an awaited submission is in the queue.
    fn waiting(&self) -> bool {
        self.awaited.load(Ordering::Relaxed) > 0
    }

    fn take(&self, submission: Submission) -> Submission {
        if submission.awaited() {
            self.awaited.fetch_sub(1, Ordering::Relaxed);
        }
        submission
    }

    fn try_recv(&self) -> std::result::Result<Submission, mpsc::TryRecvError> {
        self.rx.try_recv().map(|submission| self.take(submission))
    }

    fn recv(&self) -> std::result::Result<Submission, mpsc::RecvError> {
        self.rx.recv().map(|submission| self.take(submission))
    }

    fn recv_timeout(&self, timeout: Duration) -> std::result::Result<Submission, mpsc::RecvTimeoutError> {
        self.rx.recv_timeout(timeout).map(|submission| self.take(submission))
    }
}

// Declare `lease` before `work` so `Entry::drop` releases reservations before `work::drop` notifies callers.
struct Entry {
    lease: Lease,
    work: Box<dyn Work>,
    admitted: Instant,
    ready_at: Instant,
}

#[derive(Default)]
struct Reserved {
    resident: Memory,
    image_residents: BTreeMap<String, Memory>,
    host_cache_allocated: u64,
    wired: u64,
    peak: u64,
    active_peak: u64,
    baseline_process_memory: Option<[u64; 2]>,
    lanes: usize,
    suspended_lanes: usize,
    multi_wired: u64,
    multi_peak: u64,
    multi_lanes: usize,
    /// The engine's latest OS available sample and what memory blocks in its latest
    /// scheduling round.
    os_available: u64,
    shortfall: Option<Shortfall>,
}

struct Shared {
    budget: DualGateBudget,
    available: Box<dyn Fn() -> u64 + Send + Sync>,
    memory_pressure: RwLock<MemoryPressureFn>,
    process_memory: fn() -> Option<[u64; 2]>,
    reserved: Mutex<Reserved>,
    retired_leases: AtomicUsize,
    submitted_text_lanes: AtomicIsize,
    device_failed: AtomicBool,
    spillable_paused_lanes: AtomicBool,
    multi_model: bool,
    snapshots: RwLock<Vec<ModelSnapshot>>,
    /// `None` without an admission engine.
    envelopes: RwLock<Option<Arc<RequestEnvelopes>>>,
    pub ticks: [AtomicUsize; 4],
}

impl Shared {
    /// Reserve `memory` on top of the current reservations and `lanes` more lanes.
    fn reserve(&self, memory: Memory, lanes: usize, active: bool) -> Result<()> {
        let mut reserved = self.reserved.lock().unwrap();
        if !active && reserved.suspended_lanes > 0 {
            return Err(memory_fault());
        }
        if reserved.lanes + reserved.multi_lanes + lanes > self.budget.max_active_lanes {
            return Err(Fault::new("lane_limit", "All execution lanes are occupied"));
        }
        let wired = reserved
            .wired
            .checked_add(memory.wired)
            .ok_or_else(memory_fault)?;
        let peak = reserved
            .peak
            .checked_add(memory.peak)
            .ok_or_else(memory_fault)?;
        // Live OS headroom already reflects active device allocations charged to this
        // process. Keep queued leases and the unspent part of active leases pending.
        let materialized = reserved
            .baseline_process_memory
            .filter(|_| reserved.active_peak > 0)
            .and_then(|baseline| (self.process_memory)().map(|now| (baseline, now)))
            .map_or(0, |([footprint, active], [now_footprint, now_active])| {
                now_footprint
                    .saturating_sub(footprint)
                    .min(now_active.saturating_sub(active))
            })
            .min(reserved.active_peak);
        let pending_cache = reserved
            .resident
            .peak
            .saturating_sub(reserved.resident.wired)
            .saturating_sub(reserved.host_cache_allocated);
        let total_wired = reserved
            .resident
            .wired
            .checked_add(reserved.multi_wired)
            .and_then(|n| n.checked_add(wired))
            .ok_or_else(memory_fault)?;
        let total_peak = reserved
            .resident
            .peak
            .checked_add(reserved.multi_peak)
            .and_then(|n| n.checked_add(peak))
            .ok_or_else(memory_fault)?;
        check_admission_reclaiming(
            &self.budget,
            total_wired,
            total_peak,
            // Retired leases count in `materialized` and no longer in `peak`.
            peak.saturating_sub(materialized)
                .checked_add(pending_cache)
                .ok_or_else(memory_fault)?,
            &*self.available,
        )
        .map_err(|_| memory_fault())?;
        reserved.wired = wired;
        reserved.peak = peak;
        if active {
            if reserved.active_peak == 0 {
                reserved.baseline_process_memory = (self.process_memory)();
            }
            reserved.active_peak += memory.peak;
        }
        reserved.lanes += lanes;
        Ok(())
    }

    fn sample_memory_pressure(&self) -> u64 {
        let sampler = self.memory_pressure.read().unwrap().clone();
        sampler()
    }

    fn has_suspended_lanes(&self) -> bool {
        self.reserved.lock().unwrap().suspended_lanes > 0
    }

    fn has_spillable_paused_lanes(&self) -> bool {
        self.spillable_paused_lanes.load(Ordering::Acquire)
    }

    fn set_spillable_paused_lanes(&self, value: bool) {
        self.spillable_paused_lanes.store(value, Ordering::Release);
    }

    fn dec_suspended_lanes(&self, count: usize) {
        let mut reserved = self.reserved.lock().unwrap();
        reserved.suspended_lanes = reserved.suspended_lanes.saturating_sub(count);
    }

    /// Atomically reserve memory for a resuming suspended single-model lane and decrement
    /// `suspended_lanes` under one lock so new arrivals cannot steal freed headroom.
    fn reserve_for_resume(&self, memory: Memory) -> Result<()> {
        let mut reserved = self.reserved.lock().unwrap();
        if reserved.lanes + reserved.multi_lanes + 1 > self.budget.max_active_lanes {
            return Err(Fault::new("lane_limit", "All execution lanes are occupied"));
        }
        let wired = reserved
            .wired
            .checked_add(memory.wired)
            .ok_or_else(memory_fault)?;
        let peak = reserved
            .peak
            .checked_add(memory.peak)
            .ok_or_else(memory_fault)?;
        let materialized = reserved
            .baseline_process_memory
            .filter(|_| reserved.active_peak > 0)
            .and_then(|baseline| (self.process_memory)().map(|now| (baseline, now)))
            .map_or(0, |([footprint, active], [now_footprint, now_active])| {
                now_footprint
                    .saturating_sub(footprint)
                    .min(now_active.saturating_sub(active))
            })
            .min(reserved.active_peak);
        let pending_cache = reserved
            .resident
            .peak
            .saturating_sub(reserved.resident.wired)
            .saturating_sub(reserved.host_cache_allocated);
        let total_wired = reserved
            .resident
            .wired
            .checked_add(reserved.multi_wired)
            .and_then(|n| n.checked_add(wired))
            .ok_or_else(memory_fault)?;
        let total_peak = reserved
            .resident
            .peak
            .checked_add(reserved.multi_peak)
            .and_then(|n| n.checked_add(peak))
            .ok_or_else(memory_fault)?;
        check_admission_reclaiming(
            &self.budget,
            total_wired,
            total_peak,
            peak.saturating_sub(materialized)
                .checked_add(pending_cache)
                .ok_or_else(memory_fault)?,
            &*self.available,
        )
        .map_err(|_| memory_fault())?;
        reserved.wired = wired;
        reserved.peak = peak;
        if reserved.active_peak == 0 {
            reserved.baseline_process_memory = (self.process_memory)();
        }
        reserved.active_peak += memory.peak;
        reserved.lanes += 1;
        reserved.suspended_lanes = reserved.suspended_lanes.saturating_sub(1);
        Ok(())
    }

    /// Atomically release detached single-model lane reservation(s), record the newly suspended
    /// lane(s), and attempt to reserve `needed` under one lock.
    fn release_and_reserve(
        &self,
        released: &[(Memory, bool)],
        needed: Memory,
        needed_lanes: usize,
        needed_active: bool,
    ) -> Result<()> {
        let mut reserved = self.reserved.lock().unwrap();
        for &(mem, was_active) in released {
            reserved.wired = reserved.wired.saturating_sub(mem.wired);
            reserved.peak = reserved.peak.saturating_sub(mem.peak);
            reserved.lanes = reserved.lanes.saturating_sub(1);
            reserved.suspended_lanes += 1;
            if was_active {
                reserved.active_peak = reserved.active_peak.saturating_sub(mem.peak);
            }
        }
        if reserved.lanes + reserved.multi_lanes + needed_lanes > self.budget.max_active_lanes {
            return Err(Fault::new(
                "lane_limit",
                "The maximum number of active lanes has been reached",
            ));
        }
        let wired = reserved
            .wired
            .checked_add(needed.wired)
            .ok_or_else(memory_fault)?;
        let peak = reserved
            .peak
            .checked_add(needed.peak)
            .ok_or_else(memory_fault)?;
        let materialized = reserved
            .baseline_process_memory
            .filter(|_| reserved.active_peak > 0)
            .and_then(|baseline| (self.process_memory)().map(|now| (baseline, now)))
            .map_or(0, |([footprint, active], [now_footprint, now_active])| {
                now_footprint
                    .saturating_sub(footprint)
                    .min(now_active.saturating_sub(active))
            })
            .min(reserved.active_peak);
        let pending_cache = reserved
            .resident
            .peak
            .saturating_sub(reserved.resident.wired)
            .saturating_sub(reserved.host_cache_allocated);
        let total_wired = reserved
            .resident
            .wired
            .checked_add(reserved.multi_wired)
            .and_then(|n| n.checked_add(wired))
            .ok_or_else(memory_fault)?;
        let total_peak = reserved
            .resident
            .peak
            .checked_add(reserved.multi_peak)
            .and_then(|n| n.checked_add(peak))
            .ok_or_else(memory_fault)?;
        check_admission_reclaiming(
            &self.budget,
            total_wired,
            total_peak,
            peak.saturating_sub(materialized)
                .checked_add(pending_cache)
                .ok_or_else(memory_fault)?,
            &*self.available,
        )
        .map_err(|_| memory_fault())?;
        reserved.wired = wired;
        reserved.peak = peak;
        if needed_active {
            if reserved.active_peak == 0 {
                reserved.baseline_process_memory = (self.process_memory)();
            }
            reserved.active_peak += needed.peak;
        }
        reserved.lanes += needed_lanes;
        Ok(())
    }

    fn set_resident(&self, bytes: u64) {
        let mut reserved = self.reserved.lock().unwrap();
        let host_cache = reserved.resident.peak.saturating_sub(reserved.resident.wired);
        reserved.resident = Memory {
            wired: bytes,
            peak: bytes.saturating_add(host_cache),
        };
    }

    fn sync_multi_model_totals(&self, stats: &crate::admission::AdmissionStats) {
        let mut reserved = self.reserved.lock().unwrap();
        reserved.resident = Memory {
            wired: stats.reserved_model_wired,
            peak: stats.reserved_model_peak,
        };
        reserved.multi_wired = stats.reserved_lane_wired;
        reserved.multi_peak = stats.reserved_lane_peak;
        reserved.multi_lanes = stats.active_lanes;
        reserved.os_available = stats.os_available_bytes;
        reserved.shortfall = stats.last_shortfall;
    }

    fn external_usage(&self) -> (usize, u64, u64) {
        let reserved = self.reserved.lock().unwrap();
        (reserved.lanes, reserved.wired, reserved.peak)
    }

    fn set_host_cache_memory(&self, (limit, allocated): (u64, u64)) -> bool {
        let mut reserved = self.reserved.lock().unwrap();
        let peak = reserved.resident.wired.saturating_add(limit);
        let reclaimed = peak < reserved.resident.peak;
        reserved.resident.peak = peak;
        reserved.host_cache_allocated = allocated;
        reclaimed
    }

    fn release_resident(&self, bytes: u64) {
        if bytes == 0 {
            return;
        }
        let mut reserved = self.reserved.lock().unwrap();
        reserved.resident.wired = reserved.resident.wired.saturating_sub(bytes);
        reserved.resident.peak = reserved.resident.peak.saturating_sub(bytes);
        if let Some(baseline) = reserved.baseline_process_memory.as_mut() {
            *baseline = baseline.map(|amount| amount.saturating_sub(bytes));
        }
    }

    fn available_image_l1_headroom(&self, existing_l1: u64) -> u64 {
        let reserved = self.reserved.lock().unwrap();
        let total_wired = reserved
            .resident
            .wired
            .saturating_add(reserved.multi_wired)
            .saturating_add(reserved.wired);
        let total_peak = reserved
            .resident
            .peak
            .saturating_add(reserved.multi_peak)
            .saturating_add(reserved.peak);
        let metal_head = self.budget.metal_cap_bytes.saturating_sub(total_wired);
        let policy_head = self.budget.policy_cap_bytes.saturating_sub(total_peak);
        let os_head = (self.available)().saturating_sub(self.budget.os_reserve_bytes);
        metal_head.min(policy_head).min(os_head).saturating_add(existing_l1)
    }

    fn try_sync_image_resident(&self, model_id: &str, new_mem: Memory) -> Result<()> {
        let mut reserved = self.reserved.lock().unwrap();
        let prev = reserved
            .image_residents
            .get(model_id)
            .copied()
            .unwrap_or_default();
        if new_mem == prev {
            return Ok(());
        }
        let next_res_wired = reserved
            .resident
            .wired
            .saturating_sub(prev.wired)
            .checked_add(new_mem.wired)
            .ok_or_else(memory_fault)?;
        let next_res_peak = reserved
            .resident
            .peak
            .saturating_sub(prev.peak)
            .checked_add(new_mem.peak)
            .ok_or_else(memory_fault)?;
        if new_mem.wired > prev.wired || new_mem.peak > prev.peak {
            let add_os = new_mem.peak.saturating_sub(prev.peak);
            let total_wired = next_res_wired
                .checked_add(reserved.multi_wired)
                .and_then(|n| n.checked_add(reserved.wired))
                .ok_or_else(memory_fault)?;
            let total_peak = next_res_peak
                .checked_add(reserved.multi_peak)
                .and_then(|n| n.checked_add(reserved.peak))
                .ok_or_else(memory_fault)?;
            check_admission_reclaiming(&self.budget, total_wired, total_peak, add_os, &*self.available)
                .map_err(|_| memory_fault())?;
        }
        reserved.resident.wired = next_res_wired;
        reserved.resident.peak = next_res_peak;
        if new_mem == Memory::default() {
            reserved.image_residents.remove(model_id);
        } else {
            reserved.image_residents.insert(model_id.to_owned(), new_mem);
        }
        Ok(())
    }

    fn clear_image_residents(&self) {
        let mut reserved = self.reserved.lock().unwrap();
        let mut freed_w = 0u64;
        let mut freed_p = 0u64;
        for (_, mem) in std::mem::take(&mut reserved.image_residents) {
            freed_w = freed_w.saturating_add(mem.wired);
            freed_p = freed_p.saturating_add(mem.peak);
        }
        reserved.resident.wired = reserved.resident.wired.saturating_sub(freed_w);
        reserved.resident.peak = reserved.resident.peak.saturating_sub(freed_p);
    }
}

pub(crate) struct PendingAdmission {
    shared: Arc<Shared>,
    tx: Outbox,
    ticket_id: u64,
    cancel: CancellationToken,
    grant_rx: Option<oneshot::Receiver<Result<AdmittedGrant>>>,
    disarmed: bool,
}

impl PendingAdmission {
    pub(crate) async fn wait(mut self) -> Result<Lease> {
        let outcome = tokio::select! {
            _ = self.cancel.cancelled() => {
                drop(self);
                return Err(request_cancelled());
            }
            res = self.grant_rx.as_mut().unwrap() => {
                self.disarmed = true;
                res.map_err(|_| device_unavailable())??
            }
        };
        let shared = self.shared.clone();
        let tx = self.tx.clone();
        drop(self);
        Ok(Lease {
            shared,
            memory: outcome.lane_memory,
            active: false,
            retired: false,
            handed_off: false,
            submitted_text: false,
            is_multi: true,
            multi_grant: Some((outcome.grant_id, tx)),
        })
    }
}

impl Drop for PendingAdmission {
    fn drop(&mut self) {
        if self.disarmed {
            return;
        }
        if let Some(mut rx) = self.grant_rx.take() {
            rx.close();
            if let Ok(Ok(grant)) = rx.try_recv() {
                let _ = self.tx.send(Submission::ReleaseGrant {
                    grant_id: grant.grant_id,
                });
                return;
            }
        }
        let _ = self.tx.send(Submission::CancelTicket {
            ticket_id: self.ticket_id,
        });
    }
}

/// The memory and the lane slot that one admitted request holds.
pub(crate) struct Lease {
    shared: Arc<Shared>,
    memory: Memory,
    active: bool,
    /// The lane ended and gave back its reservation. The device still keeps its state.
    retired: bool,
    /// True when a single-model lease's reservation was detached for atomic handoff.
    handed_off: bool,
    /// True after the lane enters the device text submission channel until retire or drop.
    submitted_text: bool,
    /// True when this lease is governed by multi-model `AdmissionEngine` rather than `Shared`.
    is_multi: bool,
    /// Present while the multi-model grant has not yet been returned to `AdmissionEngine`.
    multi_grant: Option<(u64, Outbox)>,
}

impl Lease {
    /// Mark a lease as eligible to use process memory once work starts.
    pub(crate) fn activate(&mut self) {
        debug_assert!(!self.active);
        if let Some((grant_id, tx)) = &self.multi_grant {
            let _ = tx.send(Submission::ActivateGrant {
                grant_id: *grant_id,
            });
            self.active = true;
            return;
        }
        let mut reserved = self.shared.reserved.lock().unwrap();
        if reserved.active_peak == 0 {
            reserved.baseline_process_memory = (self.shared.process_memory)();
        }
        reserved.active_peak += self.memory.peak;
        self.active = true;
    }

    fn release_submitted_text(&mut self) {
        if std::mem::replace(&mut self.submitted_text, false) {
            self.shared
                .submitted_text_lanes
                .fetch_sub(1, Ordering::AcqRel);
        }
    }

    /// Give back the reservation of a lane whose device state waits for its release. The device
    /// frees that state before it runs new work, so new requests can reserve the memory now.
    /// The lease still counts as active, because live headroom lacks the memory until then.
    pub(crate) fn retire(&mut self) {
        self.release_submitted_text();
        if !std::mem::replace(&mut self.retired, true) {
            self.shared.retired_leases.fetch_add(1, Ordering::Release);
            if self.is_multi {
                if let Some((grant_id, tx)) = self.multi_grant.take() {
                    let _ = tx.send(Submission::ReleaseGrant { grant_id });
                }
                return;
            }
            let mut reserved = self.shared.reserved.lock().unwrap();
            self.release_reservation(&mut reserved);
        }
    }

    fn release_reservation(&self, reserved: &mut Reserved) {
        reserved.wired -= self.memory.wired;
        reserved.peak -= self.memory.peak;
        reserved.lanes -= 1;
    }

    /// Multi-model grant identifier when backed by `AdmissionEngine`.
    pub(crate) fn multi_grant_id(&self) -> Option<u64> {
        self.multi_grant.as_ref().map(|(grant_id, _)| *grant_id)
    }

    /// Reserved memory currently covered by this lease.
    pub(crate) fn memory(&self) -> Memory {
        self.memory
    }

    /// Detach the multi-model grant id so the caller can release it synchronously.
    pub(crate) fn take_multi_grant(&mut self) -> Option<u64> {
        self.multi_grant.take().map(|(grant_id, _)| grant_id)
    }

    /// Detach a single-model lease so the caller can release and re-reserve atomically.
    pub(crate) fn detach_for_handoff(&mut self) -> Option<(Memory, bool)> {
        if self.is_multi || self.retired || self.handed_off {
            return None;
        }
        self.handed_off = true;
        Some((self.memory, self.active))
    }

    fn from_single_resume(shared: Arc<Shared>, memory: Memory) -> Self {
        shared.submitted_text_lanes.fetch_add(1, Ordering::Release);
        Self {
            shared,
            memory,
            active: true,
            retired: false,
            handed_off: false,
            submitted_text: true,
            is_multi: false,
            multi_grant: None,
        }
    }

    fn from_multi_resume(shared: Arc<Shared>, grant: &AdmittedGrant, tx: Outbox) -> Self {
        shared.submitted_text_lanes.fetch_add(1, Ordering::Release);
        Self {
            shared,
            memory: grant.lane_memory,
            active: true,
            retired: false,
            handed_off: false,
            submitted_text: true,
            is_multi: true,
            multi_grant: Some((grant.grant_id, tx)),
        }
    }

    /// Reserve `more` for a lane that grows (single-model path).
    pub(crate) fn grow(&mut self, more: Memory) -> Result<()> {
        self.shared.reserve(more, 0, self.active)?;
        self.memory.wired += more.wired;
        self.memory.peak += more.peak;
        Ok(())
    }

    /// Reserve `more` through an external synchronous callback (multi-model path).
    pub(crate) fn grow_via(
        &mut self,
        more: Memory,
        reserve: impl FnOnce(Memory) -> Result<()>,
    ) -> Result<()> {
        reserve(more)?;
        self.memory.wired += more.wired;
        self.memory.peak += more.peak;
        Ok(())
    }

    /// Atomically release detached single-model victim reservation(s), record them as suspended,
    /// and grow this single-model lease by `more` under one `Shared.reserved` lock.
    pub(crate) fn grow_with_single_handoff(
        &mut self,
        more: Memory,
        released: &[(Memory, bool)],
    ) -> Result<()> {
        self.shared
            .release_and_reserve(released, more, 0, self.active)?;
        self.memory.wired += more.wired;
        self.memory.peak += more.peak;
        Ok(())
    }

    pub(crate) fn settle_vision(&mut self, released: u64, resident: u64) {
        if released == 0 && resident == 0 {
            return;
        }
        self.memory.wired -= released;
        self.memory.peak -= released;
        if !self.is_multi {
            let mut reserved = self.shared.reserved.lock().unwrap();
            reserved.wired -= released;
            reserved.peak -= released;
            reserved.active_peak -= released;
            reserved.resident.wired = reserved.resident.wired.saturating_add(resident);
            reserved.resident.peak = reserved.resident.peak.saturating_add(resident);
            if let Some(baseline) = &mut reserved.baseline_process_memory {
                *baseline = baseline.map(|bytes| bytes.saturating_add(resident));
            }
        }
    }

    pub(crate) fn update_host_cache_memory(&self, memory: Option<(u64, u64)>) -> bool {
        memory.is_some_and(|memory| self.shared.set_host_cache_memory(memory))
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        self.release_submitted_text();
        if self.handed_off {
            return;
        }
        if self.is_multi {
            if let Some((grant_id, tx)) = self.multi_grant.take() {
                let _ = tx.send(Submission::ReleaseGrant { grant_id });
            }
            if self.retired {
                self.shared.retired_leases.fetch_sub(1, Ordering::Release);
            }
            return;
        }
        let mut reserved = self.shared.reserved.lock().unwrap();
        if !self.retired {
            self.release_reservation(&mut reserved);
        } else {
            self.shared.retired_leases.fetch_sub(1, Ordering::Release);
        }
        if self.active {
            reserved.active_peak -= self.memory.peak;
        }
    }
}

/// How the device thread runs text lanes.
#[derive(Clone, Copy)]
pub struct TextOptions {
    /// A lane whose client reads no event for this long is cancelled.
    pub stall_limit: Duration,
}

/// Virtual or real monotonic millisecond clock injected into `Coordinator`.
pub type MonotonicMsFn = Arc<dyn Fn() -> u64 + Send + Sync>;

/// Memory pressure level sampler injected into `Coordinator`.
pub type MemoryPressureFn = Arc<dyn Fn() -> u64 + Send + Sync>;

pub struct Coordinator {
    preload_models: Vec<String>,
    shared: Arc<Shared>,
    tx: Option<Arc<Outbox>>,
    handle: Option<std::thread::JoinHandle<()>>,
    clock: MonotonicMsFn,
    /// Bounds the checkpoint and envelope checks sent to the device thread. A message keeps its
    /// permit until the device takes or drops it, so clients that leave cannot grow the queue.
    checks: Arc<Semaphore>,
}

impl Drop for Coordinator {
    fn drop(&mut self) {
        drop(self.tx.take());
        if let Some(handle) = self.handle.take()
            && handle.thread().id() != std::thread::current().id()
        {
            let _ = handle.join();
        }
    }
}

impl Coordinator {
    /// A coordinator without a text model.
    pub fn new(
        budget: DualGateBudget,
        max_wait: Duration,
        available: impl Fn() -> u64 + Send + Sync + 'static,
    ) -> std::io::Result<Self> {
        Self::start_single(
            budget,
            max_wait,
            available,
            Memory::default(),
            Memory::default(),
            || Ok(None),
        )
    }

    /// Load a single text model on the device thread. Startup checks the estimated load
    /// footprint against current headroom before loading weights, then checks the measured
    /// resident footprint.
    pub fn with_text(
        budget: DualGateBudget,
        max_wait: Duration,
        available: impl Fn() -> u64 + Send + Sync + 'static,
        resident: Memory,
        preflight: Memory,
        options: TextOptions,
        startup: impl FnOnce() -> Result<Box<dyn Device>> + Send + 'static,
    ) -> std::io::Result<Self> {
        Self::start_single(budget, max_wait, available, resident, preflight, move || {
            startup().map(|device| Some(TextBatch::new(device, options.stall_limit)))
        })
    }

    /// Start the single-writer multi-model coordinator backed by `AdmissionEngine` and
    /// sharded `WorkClass::ModelLoadShard` loading.
    pub fn with_multi_model(
        admission_config: AdmissionConfig,
        max_wait: Duration,
        available: impl Fn() -> u64 + Send + Sync + 'static,
        options: TextOptions,
        registry: ModelRegistry,
        loader: Arc<dyn ModelLoader>,
    ) -> std::io::Result<Self> {
        let started_at = Instant::now();
        let clock: MonotonicMsFn = Arc::new(move || started_at.elapsed().as_millis() as u64);
        Self::with_multi_model_and_clock(
            admission_config,
            max_wait,
            available,
            options,
            registry,
            loader,
            clock,
        )
    }

    /// Start the single-writer multi-model coordinator with an explicit monotonic millisecond clock.
    pub fn with_multi_model_and_clock(
        admission_config: AdmissionConfig,
        max_wait: Duration,
        available: impl Fn() -> u64 + Send + Sync + 'static,
        options: TextOptions,
        registry: ModelRegistry,
        loader: Arc<dyn ModelLoader>,
        clock: MonotonicMsFn,
    ) -> std::io::Result<Self> {
        let budget = admission_config.budget;
        let checks = Arc::new(Semaphore::new(admission_config.max_queued.clamp(1, Semaphore::MAX_PERMITS)));
        let mut engine = AdmissionEngine::new(admission_config, registry)
            .map_err(|fault| std::io::Error::other(format!("{}: {}", fault.code, fault.message)))?;
        let available: Arc<dyn Fn() -> u64 + Send + Sync> = Arc::new(available);
        engine.set_host_memory(Box::new(DeviceHostMemory { available: available.clone() }));
        let initial_snapshots = engine.snapshots();
        let initial_envelopes = Arc::new(engine.request_envelopes());
        let preload_models = engine.registry().specs().filter(|spec| spec.preload)
            .map(|spec| spec.id.clone()).collect();
        let shared = Arc::new(Shared {
            budget,
            available: Box::new(move || available()),
            memory_pressure: RwLock::new(Arc::new(sample_memory_pressure_level)),
            process_memory: vesperforge::bench_memory::live_process_memory,
            reserved: Mutex::new(Reserved::default()),
            retired_leases: AtomicUsize::new(0),
            submitted_text_lanes: AtomicIsize::new(0),
            device_failed: AtomicBool::new(false),
            spillable_paused_lanes: AtomicBool::new(false),
            multi_model: true,
            snapshots: RwLock::new(initial_snapshots),
            envelopes: RwLock::new(Some(initial_envelopes)),
            ticks: Default::default(),
        });
        let (tx, rx) = mailbox();
        let tx = Arc::new(tx);
        let resume_tx = Arc::downgrade(&tx);
        let health = shared.clone();
        let thread_clock = clock.clone();
        let handle = std::thread::Builder::new()
            .name("vf-device".into())
            .spawn(move || {
                struct ClearStreamsOnExit;
                impl Drop for ClearStreamsOnExit {
                    fn drop(&mut self) {
                        vesperforge::governor::clear_thread_streams();
                    }
                }
                let _clear_streams = ClearStreamsOnExit;
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    run_multi(rx, resume_tx, &health, max_wait, options, thread_clock, engine, loader);
                }));
                if outcome.is_err() {
                    health.device_failed.store(true, Ordering::Release);
                }
            })?;
        Ok(Self {
            preload_models,
            shared,
            tx: Some(tx),
            handle: Some(handle),
            clock,
            checks,
        })
    }

    fn start_single(
        budget: DualGateBudget,
        max_wait: Duration,
        available: impl Fn() -> u64 + Send + Sync + 'static,
        resident: Memory,
        preflight: Memory,
        startup: impl FnOnce() -> Result<Option<TextBatch>> + Send + 'static,
    ) -> std::io::Result<Self> {
        if preflight.wired > 0 || preflight.peak > 0 {
            budget
                .check_admission(preflight.wired, preflight.peak, preflight.peak, available())
                .map_err(|_| {
                    std::io::Error::other("The model load exceeds current memory headroom")
                })?;
        }
        let shared = Arc::new(Shared {
            budget,
            available: Box::new(available),
            memory_pressure: RwLock::new(Arc::new(sample_memory_pressure_level)),
            process_memory: vesperforge::bench_memory::live_process_memory,
            reserved: Mutex::new(Reserved {
                resident,
                ..Reserved::default()
            }),
            retired_leases: AtomicUsize::new(0),
            submitted_text_lanes: AtomicIsize::new(0),
            device_failed: AtomicBool::new(false),
            spillable_paused_lanes: AtomicBool::new(false),
            multi_model: false,
            snapshots: RwLock::new(Vec::new()),
            envelopes: RwLock::new(None),
            ticks: Default::default(),
        });
        let (tx, rx) = mailbox();
        let tx = Arc::new(tx);
        let wake_tx = Arc::downgrade(&tx);
        let health = shared.clone();
        let (started, ready) = mpsc::sync_channel(1);
        let handle = std::thread::Builder::new()
            .name("vf-device".into())
            .spawn(move || {
                struct ClearStreamsOnExit;
                impl Drop for ClearStreamsOnExit {
                    fn drop(&mut self) {
                        vesperforge::governor::clear_thread_streams();
                    }
                }
                let _clear_streams = ClearStreamsOnExit;
                let outcome =
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match startup() {
                        Ok(text) => {
                            if let Some(calibrated) =
                                text.as_ref().and_then(TextBatch::resident_weight_bytes)
                            {
                                health.set_resident(calibrated);
                            } else {
                                let streamed =
                                    text.as_ref().map_or(0, TextBatch::streamed_table_bytes);
                                health.release_resident(streamed);
                            }
                            if let Some(memory) =
                                text.as_ref().and_then(TextBatch::host_cache_memory)
                            {
                                health.set_host_cache_memory(memory);
                            }
                            let admission = {
                                let state = health.reserved.lock().unwrap();
                                let pending_cache = state
                                    .resident
                                    .peak
                                    .saturating_sub(state.resident.wired)
                                    .saturating_sub(state.host_cache_allocated);
                                if state.resident.wired > 0
                                    || state.resident.peak > 0
                                    || pending_cache > 0
                                {
                                    check_admission_reclaiming(
                                        &budget,
                                        state.resident.wired,
                                        state.resident.peak,
                                        pending_cache,
                                        &*health.available,
                                    )
                                    .map(|_| ())
                                    .map_err(|_| memory_fault())
                                } else {
                                    Ok(())
                                }
                            };
                            let ready = admission.is_ok();
                            if started.send(admission).is_ok() && ready {
                                let mut batches = BTreeMap::new();
                                if let Some(mut batch) = text {
                                    let wake_outbox = wake_tx.clone();
                                    batch.set_wake(Arc::new(move || {
                                        if let Some(tx) = wake_outbox.upgrade() {
                                            let _ = tx.send(Submission::Wake);
                                        }
                                    }));
                                    batches.insert(DEFAULT_MODEL_KEY.to_owned(), batch);
                                }
                                run_single(rx, wake_tx, &health, max_wait, batches);
                            }
                        }
                        Err(fault) => {
                            let _ = started.send(Err(fault));
                        }
                    }));
                if outcome.is_err() {
                    health.device_failed.store(true, Ordering::Release);
                }
            })?;
        match ready.recv() {
            Ok(Ok(())) => {
                let started_at = Instant::now();
                Ok(Self {
                    preload_models: Vec::new(),
                    shared,
                    tx: Some(tx),
                    handle: Some(handle),
                    clock: Arc::new(move || started_at.elapsed().as_millis() as u64),
                    // A single-model device takes no checks.
                    checks: Arc::new(Semaphore::new(0)),
                })
            }
            Ok(Err(fault)) => {
                drop(tx);
                let _ = handle.join();
                Err(std::io::Error::other(fault.message))
            }
            Err(_) => {
                drop(tx);
                let _ = handle.join();
                Err(std::io::Error::other("Device startup stopped"))
            }
        }
    }

    pub fn is_multi_model(&self) -> bool {
        self.shared.multi_model
    }

    /// Replace the host memory pressure sampler used by admission ticks.
    pub fn with_memory_pressure_sampler(
        self,
        sampler: impl Fn() -> u64 + Send + Sync + 'static,
    ) -> Self {
        self.set_memory_pressure_sampler(sampler);
        self
    }

    /// Update the host memory pressure sampler used by admission ticks.
    pub fn set_memory_pressure_sampler(
        &self,
        sampler: impl Fn() -> u64 + Send + Sync + 'static,
    ) {
        *self.shared.memory_pressure.write().unwrap() = Arc::new(sampler);
    }

    pub fn model_snapshots(&self) -> Vec<ModelSnapshot> {
        self.shared.snapshots.read().unwrap().clone()
    }

    /// The published request envelopes, or `None` in single-model mode. Reading them never waits
    /// for the device thread. Admission checks the envelope again with its own state.
    pub(crate) fn request_envelopes(&self) -> Result<Option<Arc<RequestEnvelopes>>> {
        if self.shared.multi_model && !self.ready() {
            return Err(device_unavailable());
        }
        Ok(self.shared.envelopes.read().unwrap().clone())
    }

    pub(crate) fn models_ready(&self) -> bool {
        let snapshots = self.shared.snapshots.read().unwrap();
        snapshots.iter().any(|snapshot| snapshot.state != "failed_permanent")
            && self.preload_models.iter().all(|id| {
                snapshots.iter().any(|snapshot| {
                    snapshot.id == *id && snapshot.load_count > 0 && snapshot.state != "failed_permanent"
                })
            })
    }

    pub fn resident_memory(&self) -> Memory {
        self.shared.reserved.lock().unwrap().resident
    }

    pub fn weights_digest(&self, model_id: &str) -> Option<String> {
        self.shared
            .snapshots
            .read()
            .unwrap()
            .iter()
            .find(|snap| snap.id == model_id)
            .map(|snap| snap.weights_digest.clone())
    }

    pub fn active_lanes(&self) -> usize {
        let reserved = self.shared.reserved.lock().unwrap();
        reserved.lanes + reserved.multi_lanes
    }

    /// Number of active text lanes already submitted to the device channel.
    pub fn submitted_text_lanes(&self) -> usize {
        self.shared
            .submitted_text_lanes
            .load(Ordering::Acquire)
            .max(0) as usize
    }

    pub fn reserved_lane_wired(&self) -> u64 {
        let reserved = self.shared.reserved.lock().unwrap();
        reserved.wired + reserved.multi_wired
    }

    pub fn ready(&self) -> bool {
        !self.shared.device_failed.load(Ordering::Acquire)
    }

    /// The latest OS available sample of the admission engine and what memory blocks in
    /// its latest scheduling round.
    pub fn host_memory(&self) -> (u64, Option<Shortfall>) {
        let reserved = self.shared.reserved.lock().unwrap();
        (reserved.os_available, reserved.shortfall)
    }

    pub fn ticks(&self) -> [usize; 4] {
        self.shared
            .ticks
            .each_ref()
            .map(|counter| counter.load(Ordering::Relaxed))
    }

    fn lease(&self, memory: Memory) -> Result<Lease> {
        self.shared.reserve(memory, 1, false)?;
        Ok(Lease {
            shared: self.shared.clone(),
            memory,
            active: false,
            retired: false,
            handed_off: false,
            submitted_text: false,
            is_multi: false,
            multi_grant: None,
        })
    }

    pub(crate) fn elapsed_ms(&self) -> u64 {
        (self.clock)()
    }

    pub(crate) fn submit_with_lease(
        &self,
        lease: Lease,
        factory: impl FnOnce() -> Box<dyn Work> + Send + 'static,
    ) -> Result<()> {
        self.send(Submission::Work(Box::new(factory), lease))
    }

    /// Send a check to the device thread and wait for its answer. Cancellation ends every wait.
    async fn check_on_device(
        &self,
        cancel: &CancellationToken,
        submission: impl FnOnce(OwnedSemaphorePermit, oneshot::Sender<Result<()>>) -> Submission,
    ) -> Result<()> {
        if !self.shared.multi_model {
            return Ok(());
        }
        let answer = async {
            let permit = self.checks.clone().acquire_owned().await.map_err(|_| device_unavailable())?;
            let (reply, result) = oneshot::channel();
            self.send(submission(permit, reply))?;
            result.await.map_err(|_| device_unavailable())?
        };
        tokio::select! {
            biased;
            _ = cancel.cancelled() => Err(request_cancelled()),
            answer = answer => answer,
        }
    }

    pub(crate) async fn refresh_image_checkpoint(
        &self,
        model_id: String,
        cancel: &CancellationToken,
    ) -> Result<()> {
        self.check_on_device(cancel, |permit, reply| Submission::RefreshCheckpoint {
            model_id, permit, reply,
        }).await
    }

    pub(crate) async fn validate_model_request(
        &self,
        model_id: String,
        lane_memory: Memory,
        cancel: &CancellationToken,
    ) -> Result<()> {
        self.check_on_device(cancel, |permit, reply| Submission::ValidateEnvelope {
            model_id, lane_memory, permit, reply,
        }).await
    }

    /// Awaited submissions that the device has not taken, and free check permits.
    #[cfg(test)]
    pub(crate) fn device_queue(&self) -> (usize, usize) {
        let queued = self.tx.as_ref().unwrap().awaited.load(Ordering::Relaxed);
        (queued, self.checks.available_permits())
    }

    /// Reserve a text lane slot and initial memory budget in single-model mode.
    pub(crate) async fn grow_text_grant(&self, lease: &mut Lease, more: Memory) -> Result<()> {
        if more == Memory::default() {
            return Ok(());
        }
        let Some(grant_id) = lease.multi_grant_id() else {
            return lease.grow(more);
        };
        let (reply, result) = oneshot::channel();
        self.send(Submission::GrowGrant {
            grant_id,
            more,
            reply,
        })?;
        result.await.map_err(|_| device_unavailable())??;
        lease.grow_via(more, |_| Ok(()))
    }

    /// Configure the minimum prefilled tokens required before a paused prefill may spill to disk.
    pub fn set_suspend_min_tokens(&self, min_tokens: u64) {
        let _ = self.send(Submission::SetSuspendMinTokens { min_tokens });
    }

    /// Configure the bounded timeout before a suspended lane fails with `memory_pressure`.
    pub fn set_resume_timeout(&self, timeout: Duration) {
        let _ = self.send(Submission::SetResumeTimeout { timeout });
    }

    pub(crate) fn reserve_text(&self, memory: Memory) -> Result<Lease> {
        self.lease(memory)
    }

    #[cfg(test)]
    pub(crate) fn reserve_text_for_resume(&self, memory: Memory) -> Result<Lease> {
        self.shared.reserve_for_resume(memory)?;
        Ok(Lease::from_single_resume(self.shared.clone(), memory))
    }

    #[cfg(test)]
    pub(crate) fn test_multi_lease(&self, grant: &AdmittedGrant) -> Lease {
        let tx = self.tx.as_ref().expect("coordinator outbox").as_ref().clone();
        Lease {
            shared: self.shared.clone(),
            memory: grant.lane_memory,
            active: false,
            retired: false,
            handed_off: false,
            submitted_text: false,
            is_multi: true,
            multi_grant: Some((grant.grant_id, tx)),
        }
    }

    #[cfg(test)]
    pub(crate) fn test_multi_resume_lease(&self, grant: &AdmittedGrant) -> Lease {
        let tx = self.tx.as_ref().expect("coordinator outbox").as_ref().clone();
        Lease::from_multi_resume(self.shared.clone(), grant, tx)
    }

    #[cfg(test)]
    pub(crate) fn test_external_usage(&self) -> (usize, u64, u64) {
        self.shared.external_usage()
    }

    pub(crate) async fn reserve_text_async(&self, memory: Memory) -> Result<Lease> {
        match self.lease(memory) {
            Ok(lease) => Ok(lease),
            Err(err) => {
                if err.code == "memory_pressure"
                    && !self.shared.multi_model
                    && !self.shared.has_suspended_lanes()
                    && self.shared.has_spillable_paused_lanes()
                {
                    let (reply, rx) = oneshot::channel();
                    if self
                        .send(Submission::SuspendAndReserve { memory, reply })
                        .is_ok()
                        && let Ok(res) = rx.await
                    {
                        return res;
                    }
                }
                Err(err)
            }
        }
    }

    /// Phase B atomic multi-model admission: waits in `AdmissionEngine` queue until the
    /// model is resident and both residency and lane memory are granted together.
    pub(crate) async fn admit_text(
        &self,
        model_id: String,
        memory: Memory,
        vision_bytes: u64,
        payload_bytes: usize,
        cancel: CancellationToken,
    ) -> Result<Lease> {
        if !self.shared.multi_model {
            return self.reserve_text_async(memory).await;
        }
        self.enqueue_model_with_vision(model_id, memory, vision_bytes, payload_bytes, None, cancel)
            .await?.wait().await
    }

    pub(crate) async fn enqueue_model(
        &self,
        model_id: String,
        memory: Memory,
        payload_bytes: usize,
        aging_at_ms: Option<u64>,
        cancel: CancellationToken,
    ) -> Result<PendingAdmission> {
        self.enqueue_model_with_vision(model_id, memory, 0, payload_bytes, aging_at_ms, cancel).await
    }

    pub(crate) async fn enqueue_model_with_vision(
        &self,
        model_id: String,
        memory: Memory,
        vision_bytes: u64,
        payload_bytes: usize,
        aging_at_ms: Option<u64>,
        cancel: CancellationToken,
    ) -> Result<PendingAdmission> {
        let (reply_tx, reply_rx) = oneshot::channel();
        let (grant_tx, grant_rx) = oneshot::channel();
        let tx = self.tx.as_deref().cloned().ok_or_else(device_unavailable)?;
        struct EnqueueReplyGuard {
            tx: Option<Outbox>,
            reply_rx: Option<oneshot::Receiver<Result<u64>>>,
            grant_rx: Option<oneshot::Receiver<Result<AdmittedGrant>>>,
        }
        impl Drop for EnqueueReplyGuard {
            fn drop(&mut self) {
                let Some(tx) = self.tx.take() else {
                    return;
                };
                let mut ticket_id = None;
                if let Some(mut reply_rx) = self.reply_rx.take() {
                    reply_rx.close();
                    if let Ok(Ok(id)) = reply_rx.try_recv() {
                        ticket_id = Some(id);
                    }
                }
                if let Some(mut grant_rx) = self.grant_rx.take() {
                    grant_rx.close();
                    if let Ok(Ok(grant)) = grant_rx.try_recv() {
                        let _ = tx.send(Submission::ReleaseGrant {
                            grant_id: grant.grant_id,
                        });
                        return;
                    }
                }
                if let Some(ticket_id) = ticket_id {
                    let _ = tx.send(Submission::CancelTicket { ticket_id });
                }
            }
        }
        let mut guard = EnqueueReplyGuard {
            tx: Some(tx),
            reply_rx: Some(reply_rx),
            grant_rx: Some(grant_rx),
        };
        let enqueued_at_ms = self.elapsed_ms();
        self.send(Submission::Enqueue {
            request: QueueRequest {
                model_id,
                lane_memory: memory,
                payload_bytes,
                enqueued_at_ms,
            },
            vision_bytes,
            aging_at_ms,
            cancel: cancel.clone(),
            grant_tx,
            reply: reply_tx,
        })?;
        let ticket_id = guard
            .reply_rx
            .as_mut()
            .unwrap()
            .await
            .map_err(|_| device_unavailable())??;
        let _ = guard.reply_rx.take();
        let grant_rx = guard.grant_rx.take().unwrap();
        let tx = guard.tx.take().unwrap();
        Ok(PendingAdmission {
            shared: self.shared.clone(),
            tx,
            ticket_id,
            cancel,
            grant_rx: Some(grant_rx),
            disarmed: false,
        })
    }

    /// Phase B atomic multi-model admission with optional inherited aging origin for multi-stage jobs.
    pub(crate) async fn admit_model(
        &self,
        model_id: String,
        memory: Memory,
        payload_bytes: usize,
        aging_at_ms: Option<u64>,
        cancel: CancellationToken,
    ) -> Result<Lease> {
        if !self.shared.multi_model {
            return self.reserve_text_async(memory).await;
        }
        self.enqueue_model(model_id, memory, payload_bytes, aging_at_ms, cancel)
            .await?
            .wait()
            .await
    }

    pub(crate) fn enqueue_text(&self, model_id: String, mut lease: Lease, lane: TextLane) -> Result<()> {
        let key = if self.shared.multi_model {
            model_id
        } else {
            DEFAULT_MODEL_KEY.to_owned()
        };
        lease.submitted_text = true;
        let result = self.send(Submission::Text {
            model_id: key,
            lane: Box::new(lane),
            lease,
        });
        self.shared
            .submitted_text_lanes
            .fetch_add(1, Ordering::Release);
        result
    }

    /// Control-plane `POST /vf/v1/models/{id}/load`.
    pub async fn control_load(&self, model_id: String) -> Result<ModelSnapshot> {
        if !self.shared.multi_model {
            return Err(Fault::new(
                "unsupported_capability",
                "Multi-model lifecycle control requires a [models.<id>] catalog",
            ));
        }
        let (tx, rx) = oneshot::channel();
        self.send(Submission::ControlLoad {
            model_id,
            reply: tx,
        })?;
        rx.await.map_err(|_| device_unavailable())?
    }

    /// Control-plane `POST /vf/v1/models/{id}/unload`.
    pub async fn control_unload(&self, model_id: String, drain: bool) -> Result<ModelSnapshot> {
        if !self.shared.multi_model {
            return Err(Fault::new(
                "unsupported_capability",
                "Multi-model lifecycle control requires a [models.<id>] catalog",
            ));
        }
        let (tx, rx) = oneshot::channel();
        self.send(Submission::ControlUnload {
            model_id,
            drain,
            reply: tx,
        })?;
        rx.await.map_err(|_| device_unavailable())?
    }

    /// Release retired device state before loading a snapshot when retired lanes exist.
    pub async fn drain_retired(&self) -> Result<()> {
        if self.shared.retired_leases.load(Ordering::Acquire) == 0 {
            return Ok(());
        }
        let (tx, rx) = oneshot::channel();
        self.send(Submission::DrainRetired(tx))?;
        rx.await.map_err(|_| device_unavailable())
    }

    #[cfg(test)]
    pub(crate) async fn device_barrier(&self) {
        let (tx, rx) = oneshot::channel();
        self.send(Submission::DrainRetired(tx)).unwrap();
        rx.await.unwrap();
    }

    /// Drive one deterministic admission tick on the device thread for tests.
    pub async fn tick_admission_for_test(&self, pressure_level: u64) -> Result<()> {
        if !self.shared.multi_model {
            return Ok(());
        }
        let (reply, rx) = oneshot::channel();
        self.send(Submission::TickAdmission {
            pressure_level,
            reply,
        })?;
        rx.await.map_err(|_| device_unavailable())
    }

    /// Enqueue one multi-model request without awaiting its grant so integration tests can drop
    /// the enqueue future after the grant is already queued on `grant_rx`.
    pub async fn enqueue_model_for_test(&self, model_id: String, memory: Memory) -> Result<()> {
        let _pending = self
            .enqueue_model_with_vision(model_id, memory, 0, 64, None, CancellationToken::new())
            .await?;
        Ok(())
    }

    fn send(&self, submission: Submission) -> Result<()> {
        let Some(tx) = &self.tx else {
            return Err(device_unavailable());
        };
        tx.send(submission).map_err(|_| device_unavailable())
    }
}

fn request_cancelled() -> Fault {
    Fault::new("request_cancelled", "The request was cancelled")
}

thread_local! {
    static MULTI_DEVICE_BATCHES: std::cell::RefCell<BTreeMap<String, TextBatch>> =
        const { std::cell::RefCell::new(BTreeMap::new()) };
}

fn release_retired_multi_batches() {
    MULTI_DEVICE_BATCHES.with(|cell| {
        if let Ok(mut batches) = cell.try_borrow_mut() {
            for batch in batches.values_mut() {
                if batch.holds_retired() {
                    batch.release_retired("admission");
                }
            }
        }
    });
}

/// Host memory of the serving process: the MLX allocator cache of the device thread, then
/// the in-memory snapshot stores.
struct DeviceHostMemory {
    available: Arc<dyn Fn() -> u64 + Send + Sync>,
}

impl HostMemory for DeviceHostMemory {
    fn release_device_cache(&mut self) -> Option<u64> {
        // Release retired lane state only when L0a actually reclaims under memory shortfall,
        // then synchronize current-thread Metal streams and clear idle MLX allocator buffers
        // without purging active text-lane TLS readout caches.
        release_retired_multi_batches();
        vesperforge::governor::sync_and_clear_device_cache();
        Some((self.available)())
    }

    fn reclaim_snapshots(&mut self, need: u64) -> (u64, Option<u64>) {
        let (freed, _) = crate::admission::Snapshots.reclaim_snapshots(need);
        let sample = (freed > 0).then(|| (self.available)());
        (freed, sample)
    }

    fn clear_snapshots(&mut self) -> (u64, Option<u64>) {
        let (freed, _) = crate::admission::Snapshots.clear_snapshots();
        let sample = (freed > 0).then(|| (self.available)());
        (freed, sample)
    }

    fn pause_snapshots(&mut self, paused: bool) {
        crate::admission::Snapshots.pause_snapshots(paused);
    }
}

fn device_unavailable() -> Fault {
    Fault::new(
        "device_unavailable",
        "The device coordinator is unavailable",
    )
}

/// Check admission and, when only the host reserve blocks it, free in-memory snapshots by the
/// shortfall first and resample live OS headroom. Snapshots are the cheapest memory, so they go
/// before a `memory_pressure` reply.
fn check_admission_reclaiming(
    budget: &DualGateBudget,
    wired: u64,
    peak: u64,
    pending: u64,
    available: &dyn Fn() -> u64,
) -> std::result::Result<vesperforge::governor::DualGateHeadroom, vesperforge::governor::AdmissionDeny> {
    check_admission_freeing(
        budget,
        wired,
        peak,
        pending,
        available(),
        vesperforge::context_store::memory::reclaim_all,
        || Some(available()),
    )
}

fn check_admission_freeing(
    budget: &DualGateBudget,
    wired: u64,
    peak: u64,
    pending: u64,
    available: u64,
    reclaim: impl FnOnce(u64) -> u64,
    resample: impl FnOnce() -> Option<u64>,
) -> std::result::Result<vesperforge::governor::DualGateHeadroom, vesperforge::governor::AdmissionDeny> {
    let denied = match budget.check_admission(wired, peak, pending, available) {
        Err(denied @ vesperforge::governor::AdmissionDeny::OsReserveExceeded { .. }) => denied,
        other => return other,
    };
    let need = budget.os_reserve_bytes.saturating_add(pending).saturating_sub(available);
    let freed = reclaim(need);
    if freed == 0 {
        return Err(denied);
    }
    let after = resample().unwrap_or_else(|| available.saturating_add(freed));
    budget.check_admission(wired, peak, pending, after)
}

fn memory_fault() -> Fault {
    Fault::new(
        "memory_pressure",
        "The request exceeds current device or host memory headroom",
    )
}

fn unix_ms_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

/// Extract the XNU memory-pressure level (`limits[2]`) from `wired_limits()`
/// tuple `[recommended_wired, available_bytes, pressure_level, override_bytes]`.
pub fn pressure_level_from_wired_limits(limits: [u64; 4]) -> u64 {
    limits[2]
}

fn sample_memory_pressure_level() -> u64 {
    vesperforge::bench_memory::wired_limits().map_or(0, pressure_level_from_wired_limits)
}

/// Select the next runnable `TextBatch` in 1:1 round-robin order after `cursor`.
fn pick_round_robin_batch(
    batches: &BTreeMap<String, TextBatch>,
    cursor: &Option<String>,
) -> Option<String> {
    if batches.is_empty() {
        return None;
    }
    if let Some(after) = cursor {
        for (id, batch) in batches.range::<String, _>((
            std::ops::Bound::Excluded(after),
            std::ops::Bound::Unbounded,
        )) {
            if batch.runnable() {
                return Some(id.clone());
            }
        }
    }
    for (id, batch) in batches {
        if batch.runnable() {
            return Some(id.clone());
        }
    }
    None
}

fn run_single(
    rx: Inbox,
    wake_tx: Weak<Outbox>,
    shared: &Arc<Shared>,
    max_wait: Duration,
    mut batches: BTreeMap<String, TextBatch>,
) {
    let mut entries: Vec<Entry> = Vec::new();
    let mut image_devices: BTreeMap<String, Box<dyn ImageDevice>> = BTreeMap::new();
    let mut text_since = Instant::now();
    let mut closed = false;
    let vision_idle = vision_idle_timeout();
    let vision_poll = Duration::from_secs(1);
    let mut last_vision_poll = Instant::now();
    let accept = |submission, entries: &mut Vec<Entry>, batches: &mut BTreeMap<String, TextBatch>| {
        match submission {
            Submission::Work(factory, lease) => {
                let mut work = factory();
                let wake_outbox = wake_tx.clone();
                work.set_wake(Arc::new(move || {
                    if let Some(tx) = wake_outbox.upgrade() {
                        let _ = tx.send(Submission::Wake);
                    }
                }));
                let now = Instant::now();
                entries.push(Entry {
                    lease,
                    work,
                    admitted: now,
                    ready_at: now,
                });
            }
            Submission::Text {
                model_id,
                lane,
                mut lease,
            } => match batches.get_mut(&model_id) {
                Some(batch) => {
                    if lane.cancelled() {
                        lane.reject(request_cancelled());
                        return;
                    }
                    let vision = batch.unloaded_vision_bytes(&lane);
                    if vision > 0 && let Err(fault) = lease.grow(Memory { wired: vision, peak: vision }) {
                        lane.reject(fault);
                        return;
                    }
                    let (evicted, _, _) = batch.join(*lane, lease, vision);
                    shared.release_resident(evicted);
                    if let Some(memory) = batch.host_cache_memory() {
                        shared.set_host_cache_memory(memory);
                    }
                }
                None => lane.reject(Fault::new("device_unavailable", "No text model is loaded")),
            },
            Submission::DrainRetired(done) => {
                for batch in batches.values_mut() {
                    batch.release_retired("admission");
                }
                let _ = done.send(());
            }
            Submission::SetSuspendMinTokens { min_tokens } => {
                for batch in batches.values_mut() {
                    batch.set_suspend_min_tokens(min_tokens);
                }
            }
            Submission::SetResumeTimeout { timeout } => {
                for batch in batches.values_mut() {
                    batch.set_resume_timeout(timeout);
                }
            }
            Submission::SuspendAndReserve { memory, reply } => {
                let res = match shared.reserve(memory, 1, false) {
                    Ok(()) => Ok(Lease {
                        shared: shared.clone(),
                        memory,
                        active: false,
                        retired: false,
                        handed_off: false,
                        submitted_text: false,
                        is_multi: false,
                        multi_grant: None,
                    }),
                    Err(err) => {
                        if err.code == "memory_pressure" && !shared.has_suspended_lanes() {
                            let deadline = Instant::now()
                                + vesperforge::text_engine::SUSPEND_DURABLE_TIMEOUT;
                            let mut last_err = err;
                            let mut acquired = None;
                            while Instant::now() < deadline {
                                let mut handoffs = Vec::new();
                                let mut spilled = 0;
                                for batch in batches.values_mut() {
                                    if batch.has_active_hosts() {
                                        spilled = batch.suspend_paused_for_single_handoff(
                                            deadline,
                                            &mut |ev| {
                                                if let BatchEvent::LaneSuspended {
                                                    single_handoff: Some(pair),
                                                    ..
                                                } = ev
                                                {
                                                    handoffs.push(pair);
                                                }
                                                Ok(())
                                            },
                                        );
                                        if spilled > 0 {
                                            break;
                                        }
                                    }
                                }
                                if spilled == 0 {
                                    break;
                                }
                                match shared.release_and_reserve(&handoffs, memory, 1, false) {
                                    Ok(()) => {
                                        acquired = Some(Lease {
                                            shared: shared.clone(),
                                            memory,
                                            active: false,
                                            retired: false,
                                            handed_off: false,
                                            submitted_text: false,
                                            is_multi: false,
                                            multi_grant: None,
                                        });
                                        break;
                                    }
                                    Err(reserve_err) => {
                                        last_err = reserve_err;
                                        if last_err.code != "memory_pressure" {
                                            break;
                                        }
                                    }
                                }
                            }
                            acquired.ok_or(last_err)
                        } else {
                            Err(err)
                        }
                    }
                };
                let _ = reply.send(res);
            }
            _ => {}
        }
        shared.set_spillable_paused_lanes(batches.values().any(TextBatch::has_spillable_paused_lane));
    };
    loop {
        if let Some(timeout) = vision_idle && last_vision_poll.elapsed() >= vision_poll {
            last_vision_poll = Instant::now();
            for batch in batches.values_mut() {
                shared.release_resident(batch.evict_idle_vision(timeout));
            }
        }
        loop {
            match rx.try_recv() {
                Ok(submission) => accept(submission, &mut entries, &mut batches),
                Err(mpsc::TryRecvError::Disconnected) => {
                    closed = true;
                    break;
                }
                Err(mpsc::TryRecvError::Empty) => break,
            }
        }
        if closed {
            for batch in batches.values_mut() {
                let dropped = batch.shutdown();
                if !dropped.is_empty() {
                    shared.dec_suspended_lanes(dropped.len());
                }
            }
        }
        let text_idle = batches.values().all(TextBatch::idle);
        if closed && entries.is_empty() && text_idle {
            shared.set_spillable_paused_lanes(false);
            image_devices.clear();
            shared.clear_image_residents();
            batches.clear();
            return;
        }
        let now = Instant::now();
        let rank = |cancelled: bool, class: WorkClass, admitted: Instant| {
            let overdue = now.duration_since(admitted) >= max_wait;
            (
                if cancelled {
                    0
                } else if overdue {
                    1
                } else {
                    2 + class as u8
                },
                admitted,
            )
        };
        let runnable_batch = batches
            .iter()
            .find(|(_, batch)| batch.runnable())
            .map(|(id, batch)| (id.clone(), rank(batch.cancelled(), batch.class(), text_since)));
        let next_work = entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| {
                entry.work.runnable()
                    && (entry.work.cancelled() || !entry.work.waiting_io() || now >= entry.ready_at)
            })
            .map(|(i, entry)| (rank(entry.work.cancelled(), entry.work.class(), entry.admitted), i))
            .min_by_key(|(rank, _)| *rank);

        let pick_text = match (&next_work, &runnable_batch) {
            (Some((w_rank, _)), Some((_, t_rank))) => t_rank < w_rank,
            (None, Some(_)) => true,
            _ => false,
        };
        if pick_text {
            let (id, _) = runnable_batch.unwrap();
            let batch = batches.get_mut(&id).unwrap();
            shared.ticks[batch.class() as usize].fetch_add(1, Ordering::Relaxed);
            batch.tick(|| rx.waiting(), |event| match event {
                BatchEvent::ReleaseResident { wired, vision, .. } => {
                    shared.release_resident(wired.saturating_add(vision));
                    Ok(())
                }
                BatchEvent::TryGrow { .. } => Err(memory_fault()),
                BatchEvent::LaneSuspended { .. } | BatchEvent::LaneSuspendAborted { .. } => Ok(()),
                BatchEvent::SuspendedDropped { .. } => {
                    shared.dec_suspended_lanes(1);
                    Ok(())
                }
                BatchEvent::TryAcquireResume { memory, out, .. } => {
                    shared.reserve_for_resume(memory)?;
                    *out = Some(Lease::from_single_resume(shared.clone(), memory));
                    Ok(())
                }
                BatchEvent::GrantReleased { .. } => Ok(()),
            });
            if let Some(memory) = batch.host_cache_memory() {
                shared.set_host_cache_memory(memory);
            }
            shared.set_spillable_paused_lanes(
                batches.values().any(TextBatch::has_spillable_paused_lane),
            );
            text_since = Instant::now();
        } else if let Some((_, i)) = next_work {
            let mut entry = entries.remove(i);
            let work_class = entry.work.class();
            for batch in batches.values_mut() {
                batch.release_retired("work");
            }
            if !entry.lease.active {
                entry.lease.activate();
            }
            let sync_model = entry.work.l1_sync_model().map(str::to_owned);
            let had_device = sync_model
                .as_ref()
                .is_some_and(|id| image_devices.contains_key(id));
            if let Some(model_id) = sync_model.as_deref()
                && let Some(dev) = image_devices.get_mut(model_id)
            {
                let allowed = shared.available_image_l1_headroom(dev.l1_resident_bytes());
                dev.set_l1_budget_bytes(allowed);
            }
            let mut done = entry.work.advance_with(&mut image_devices);
            if let Some(model_id) = sync_model.as_deref()
                && let Some(dev) = image_devices.get_mut(model_id)
            {
                let mem = dev.resident_memory();
                if let Err(fault) = shared.try_sync_image_resident(model_id, mem) {
                    if !had_device {
                        drop(image_devices.remove(model_id));
                        entry.work.abort_with(fault);
                        done = true;
                    } else {
                        dev.set_l1_budget_bytes(0);
                        let trimmed = dev.resident_memory();
                        if shared.try_sync_image_resident(model_id, trimmed).is_err() {
                            drop(image_devices.remove(model_id));
                            let _ = shared.try_sync_image_resident(model_id, Memory::default());
                            entry.work.abort_with(fault);
                            done = true;
                        }
                    }
                }
            }
            let still_waiting_io = !done && entry.work.waiting_io();
            if !still_waiting_io {
                shared.ticks[work_class as usize].fetch_add(1, Ordering::Relaxed);
            }
            if !done {
                let now = Instant::now();
                entry.admitted = now;
                entry.ready_at = if still_waiting_io {
                    now + LOAD_IO_POLL_INTERVAL
                } else {
                    now
                };
                entries.push(entry);
            }
        } else if closed {
            image_devices.clear();
            shared.clear_image_residents();
            batches.clear();
            return;
        } else {
            let message = if entries.is_empty() && text_idle {
                if vision_idle.is_some() && batches.values().any(|batch| batch.vision_resident_bytes() > 0) {
                    rx.recv_timeout(vision_poll.saturating_sub(last_vision_poll.elapsed()))
                } else {
                    rx.recv().map_err(|_| mpsc::RecvTimeoutError::Disconnected)
                }
            } else {
                rx.recv_timeout(Duration::from_millis(2))
            };
            match message {
                Ok(submission) => accept(submission, &mut entries, &mut batches),
                Err(mpsc::RecvTimeoutError::Disconnected) => closed = true,
                Err(mpsc::RecvTimeoutError::Timeout) => {}
            }
        }
    }
}

const LOAD_IO_POLL_INTERVAL: Duration = Duration::from_millis(2);

struct ActiveLoadFlight {
    spec: Arc<ModelSpec>,
    generation: u64,
    op_id: u64,
    loader: Box<dyn ShardLoader>,
    admitted: Instant,
    ready_at: Instant,
}

fn unload_text_batch(
    batches: &mut BTreeMap<String, TextBatch>,
    model_id: &str,
) -> std::result::Result<bool, String> {
    let Some(batch) = batches.get_mut(model_id) else {
        return Ok(false);
    };
    batch.release_retired("evict");
    if !batch.idle() {
        return Err(format!(
            "text model `{model_id}` still has active or suspended lanes"
        ));
    }
    batch.unload()?;
    batches.remove(model_id);
    Ok(true)
}

fn sweep_idle_text_batches(
    batches: &mut BTreeMap<String, TextBatch>,
    engine: &mut AdmissionEngine,
    timeout: Duration,
) -> bool {
    let mut reclaimed = false;
    for (id, batch) in batches {
        if matches!(engine.slot(id).map(|slot| &slot.state), Some(SlotState::Loaded { .. }))
            && batch.evict_idle_vision(timeout) > 0
        {
            engine.sync_vision_bytes(id, 0);
            reclaimed = true;
        }
    }
    reclaimed
}

fn vision_idle_timeout() -> Option<Duration> {
    let seconds = std::env::var("VESPERFORGE_VISION_IDLE_SECS")
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .unwrap_or(60);
    (seconds > 0).then(|| Duration::from_secs(seconds))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ActiveSpillKind {
    SameModel {
        model_id: String,
    },
    CrossModel {
        target_id: String,
        head_ticket_id: u64,
    },
}

pub(crate) struct ActivePressureSpill {
    pub(crate) kind: ActiveSpillKind,
    pub(crate) deadline: Instant,
    pub(crate) spilled_records: Vec<(String, u64)>,
    pub(crate) tried_failed: std::collections::BTreeSet<(String, vesperforge::text_engine::LaneId)>,
    pub(crate) inflight_model: Option<String>,
}

impl ActivePressureSpill {
    pub(crate) fn new(kind: ActiveSpillKind, deadline: Instant) -> Self {
        Self {
            kind,
            deadline,
            spilled_records: Vec::new(),
            tried_failed: std::collections::BTreeSet::new(),
            inflight_model: None,
        }
    }

    pub(crate) fn is_inflight(&self) -> bool {
        self.inflight_model.is_some()
    }

    pub(crate) fn blocks_resume(&self, model_id: &str, suspended_id: u64) -> bool {
        self.spilled_records
            .iter()
            .any(|(m, sid)| m == model_id && *sid == suspended_id)
    }

    pub(crate) fn record_aborted(
        &mut self,
        model_id: &str,
        lane_ids: &[vesperforge::text_engine::LaneId],
    ) {
        for &lane_id in lane_ids {
            self.tried_failed.insert((model_id.to_owned(), lane_id));
        }
        if self.inflight_model.as_deref() == Some(model_id) {
            self.inflight_model = None;
        }
    }

    pub(crate) fn remove_dropped(&mut self, model_id: &str, dropped_ids: &[u64]) {
        self.spilled_records
            .retain(|(m, sid)| !(m == model_id && dropped_ids.contains(sid)));
    }

    pub(crate) fn skip_lanes_for(
        &self,
        model_id: &str,
    ) -> std::collections::BTreeSet<vesperforge::text_engine::LaneId> {
        self.tried_failed
            .iter()
            .filter_map(|(m, lid)| (m == model_id).then_some(*lid))
            .collect()
    }

    pub(crate) fn on_suspended(
        &mut self,
        model_id: &str,
        suspended_ids: &[u64],
        engine: &mut AdmissionEngine,
        now_ms: u64,
        os_available: u64,
    ) -> (bool, Vec<Action>) {
        if self.inflight_model.as_deref() == Some(model_id) {
            self.inflight_model = None;
        }
        for &sid in suspended_ids {
            self.spilled_records.push((model_id.to_owned(), sid));
        }
        match &self.kind {
            ActiveSpillKind::SameModel { model_id } => {
                engine.schedule_after_same_model_suspend(model_id, now_ms, os_available)
            }
            ActiveSpillKind::CrossModel { target_id, .. } => {
                engine.schedule_after_cross_model_suspend(target_id, now_ms, os_available)
            }
        }
    }

    pub(crate) fn still_needed(&self, engine: &AdmissionEngine, now_ms: u64) -> bool {
        match &self.kind {
            ActiveSpillKind::SameModel { model_id } => {
                engine.has_same_model_pressured_waiter(model_id, now_ms, 0)
            }
            ActiveSpillKind::CrossModel {
                target_id,
                head_ticket_id,
            } => engine
                .cross_model_pressured_target(now_ms, 0)
                .is_some_and(|(t, tid)| t == *target_id && tid == *head_ticket_id),
        }
    }

    pub(crate) fn victim_models(&self, engine: &AdmissionEngine) -> Vec<String> {
        match &self.kind {
            ActiveSpillKind::SameModel { model_id } => vec![model_id.clone()],
            ActiveSpillKind::CrossModel { target_id, .. } => {
                engine.cross_model_spill_victims(target_id)
            }
        }
    }

    pub(crate) fn mark_unsatisfied(self, engine: &mut AdmissionEngine) {
        match self.kind {
            ActiveSpillKind::SameModel { model_id } => {
                engine.mark_unsatisfied_same_model_spill(&model_id);
            }
            ActiveSpillKind::CrossModel {
                target_id,
                head_ticket_id,
            } => {
                engine.mark_unsatisfied_cross_model_spill(&target_id, head_ticket_id);
            }
        }
    }
}

pub(crate) fn advance_active_pressure_spill<C>(
    active_spill: &mut Option<ActivePressureSpill>,
    engine: &mut AdmissionEngine,
    ctx: &mut C,
    now_ms: u64,
    os_available: u64,
    mut try_spill: impl FnMut(
        &mut C,
        &str,
        &std::collections::BTreeSet<vesperforge::text_engine::LaneId>,
        Instant,
        &mut AdmissionEngine,
    ) -> (crate::text_api::SuspendAttempt, Option<u64>),
    mut on_actions: impl FnMut(&mut C, Vec<Action>, &mut AdmissionEngine),
    mut on_rollback: impl FnMut(&mut C, &str, u64, &mut AdmissionEngine),
) {
    loop {
        let Some(spill) = active_spill.as_mut() else {
            break;
        };
        if spill.is_inflight() {
            break;
        }
        if Instant::now() >= spill.deadline {
            let finished = active_spill.take().unwrap();
            for (victim_id, suspended_id) in finished.spilled_records.into_iter().rev() {
                on_rollback(ctx, &victim_id, suspended_id, engine);
            }
            break;
        }
        if !spill.still_needed(engine, now_ms) {
            let finished = active_spill.take().unwrap();
            for (victim_id, suspended_id) in finished.spilled_records.into_iter().rev() {
                on_rollback(ctx, &victim_id, suspended_id, engine);
            }
            break;
        }
        let victim_models = spill.victim_models(engine);
        let mut launched_or_spilled = false;
        let mut satisfied = false;
        for victim_id in victim_models {
            if Instant::now() >= spill.deadline {
                break;
            }
            let skip_lanes = spill.skip_lanes_for(&victim_id);
            let (attempt, spilled_sid) =
                try_spill(ctx, &victim_id, &skip_lanes, spill.deadline, engine);
            match attempt {
                crate::text_api::SuspendAttempt::PendingAsync => {
                    spill.inflight_model = Some(victim_id);
                    launched_or_spilled = true;
                    break;
                }
                crate::text_api::SuspendAttempt::Suspended => {
                    launched_or_spilled = true;
                    if let Some(sid) = spilled_sid {
                        let (ok, actions) =
                            spill.on_suspended(&victim_id, &[sid], engine, now_ms, os_available);
                        on_actions(ctx, actions, engine);
                        if ok {
                            satisfied = true;
                        }
                    }
                    break;
                }
                crate::text_api::SuspendAttempt::None => continue,
            }
        }
        if satisfied {
            *active_spill = None;
            break;
        }
        if !launched_or_spilled {
            let timed_out = Instant::now() >= spill.deadline;
            let finished = active_spill.take().unwrap();
            let had_spills = !finished.spilled_records.is_empty();
            for (victim_id, suspended_id) in finished.spilled_records.iter().rev() {
                on_rollback(ctx, victim_id, *suspended_id, engine);
            }
            if !timed_out && had_spills {
                finished.mark_unsatisfied(engine);
            }
            break;
        }
    }
}

fn run_multi(
    rx: Inbox,
    resume_tx: Weak<Outbox>,
    shared: &Arc<Shared>,
    max_wait: Duration,
    options: TextOptions,
    clock: MonotonicMsFn,
    mut engine: AdmissionEngine,
    model_loader: Arc<dyn ModelLoader>,
) {
    struct ClearMultiBatches;
    impl Drop for ClearMultiBatches {
        fn drop(&mut self) {
            MULTI_DEVICE_BATCHES.with(|cell| cell.borrow_mut().clear());
        }
    }
    let _clear_batches = ClearMultiBatches;

    struct Waiter {
        tx: oneshot::Sender<Result<AdmittedGrant>>,
        cancel: CancellationToken,
    }
    struct DeviceState {
        image_devices: BTreeMap<String, Box<dyn ImageDevice>>,
        loads: BTreeMap<String, ActiveLoadFlight>,
        waiters: HashMap<u64, Waiter>,
        suspend_min_tokens: Option<u64>,
        resume_timeout: Option<Duration>,
        ticking_text: Option<String>,
        deferred_l1: Vec<Action>,
    }

    let mut entries: Vec<Entry> = Vec::new();
    let mut state = DeviceState {
        image_devices: BTreeMap::new(),
        loads: BTreeMap::new(),
        waiters: HashMap::new(),
        suspend_min_tokens: None,
        resume_timeout: None,
        ticking_text: None,
        deferred_l1: Vec::new(),
    };
    let mut rr_cursor: Option<String> = None;
    let mut text_since = Instant::now();
    let mut last_pressure_poll = Instant::now();
    let vision_idle = vision_idle_timeout();
    let mut last_pressure_suspend_ms: Option<u64> = None;
    let mut active_spill: Option<ActivePressureSpill> = None;
    let mut closed = false;

    let refresh_shared = |engine: &AdmissionEngine| {
        shared.sync_multi_model_totals(&engine.stats());
        *shared.snapshots.write().unwrap() = engine.snapshots();
        *shared.envelopes.write().unwrap() = Some(Arc::new(engine.request_envelopes()));
    };

    let refresh_checkpoint = |engine: &mut AdmissionEngine, state: &mut DeviceState, id: &str| -> Result<Arc<ModelSpec>> {
        if let Some(mut spec) = engine.registry_mut().inspect_disk_change(id)? {
            model_loader.refresh_spec(&mut spec, &engine.budget())?;
            let spec = Arc::new(spec);
            if engine.update_spec(spec.clone()) {
                state.image_devices.remove(id);
            }
            model_loader.sync_spec(&spec);
            refresh_shared(engine);
            return Ok(spec);
        }
        engine
            .slot(id)
            .map(|slot| slot.spec.clone())
            .ok_or_else(device_unavailable)
    };

    let refresh_unloaded = |engine: &mut AdmissionEngine, state: &mut DeviceState, id: &str| -> Result<()> {
        if engine.slot(id).is_some_and(ModelSlot::checkpoint_refreshable) {
            refresh_checkpoint(engine, state, id)?;
        }
        Ok(())
    };

    let process_actions = |actions: Vec<Action>,
                           engine: &mut AdmissionEngine,
                           state: &mut DeviceState| {
        let mut queue = std::collections::VecDeque::from(actions);
        while let Some(action) = queue.pop_front() {
            match action {
                Action::Admit(grant) => {
                    let grant_id = grant.grant_id;
                    let mut released = false;
                    let delivered = match state.waiters.remove(&grant.ticket_id) {
                        Some(waiter) if waiter.cancel.is_cancelled() => {
                            let now_ms = (clock)();
                            let follow = engine.release_grant(
                                grant_id,
                                now_ms,
                                unix_ms_now(),
                                (shared.available)(),
                            );
                            queue.extend(follow);
                            released = true;
                            refresh_shared(engine);
                            let _ = waiter.tx.send(Err(request_cancelled()));
                            false
                        }
                        Some(waiter) => {
                            refresh_shared(engine);
                            waiter.tx.send(Ok(grant)).is_ok()
                        }
                        None => false,
                    };
                    if !delivered && !released {
                        let now_ms = (clock)();
                        let follow = engine.release_grant(
                            grant_id,
                            now_ms,
                            unix_ms_now(),
                            (shared.available)(),
                        );
                        queue.extend(follow);
                    }
                }
                Action::Reject {
                    ticket_id,
                    code,
                    message,
                    retryable,
                    retry_after_seconds,
                    stage,
                } => {
                    if let Some(waiter) = state.waiters.remove(&ticket_id) {
                        refresh_shared(engine);
                        let _ = waiter.tx.send(Err(
                            Fault::new(code, message).with_retry(
                                retryable,
                                retry_after_seconds,
                                stage,
                            ),
                        ));
                    }
                }
                Action::StartLoad {
                    model_id,
                    generation,
                    op_id,
                    ..
                } => {
                    if !engine.is_current_load(&model_id, generation, op_id) {
                        continue;
                    }
                    let load_now_ms = (clock)();
                    let load = refresh_checkpoint(engine, state, &model_id).and_then(|spec| {
                        queue.extend(engine.reject_unfit_requests(
                            &model_id,
                            load_now_ms,
                            (shared.available)(),
                        )?);
                        if !engine.is_current_load(&model_id, generation, op_id) {
                            return Ok(None);
                        }
                        engine.refresh_load_reservation(
                            &model_id,
                            load_now_ms,
                            (shared.available)(),
                        )?;
                        let loader =
                            model_loader.start_load_with_budget(&spec, &engine.budget())?;
                        Ok(Some((spec, loader)))
                    });
                    match load {
                        Ok(None) => {}
                        Ok(Some((spec, loader))) => {
                            let now = Instant::now();
                            state.loads.insert(
                                model_id.clone(),
                                ActiveLoadFlight {
                                    spec,
                                    generation,
                                    op_id,
                                    loader,
                                    admitted: now,
                                    ready_at: now,
                                },
                            );
                        }
                        Err(fault) => {
                            let now_ms = (clock)();
                            let permanent = fault.code == "model_too_large";
                            let (_, follow) = engine.on_load_failed(
                                &model_id,
                                generation,
                                op_id,
                                permanent,
                                fault.message,
                                now_ms,
                                (shared.available)(),
                            );
                            queue.extend(follow);
                        }
                    }
                }
                Action::AbortLoad {
                    model_id,
                    generation,
                    op_id,
                } => {
                    if state.loads.get(&model_id).is_some_and(|flight| {
                        flight.generation == generation && flight.op_id == op_id
                    }) {
                        state.loads.remove(&model_id).unwrap().loader.abort();
                    }
                }
                Action::EvictL1 {
                    model_id,
                    generation,
                    op_id,
                    preserve_vision,
                } => {
                    if state.ticking_text.as_deref() == Some(&model_id) {
                        state.deferred_l1.push(Action::EvictL1 { model_id, generation, op_id, preserve_vision });
                        continue;
                    }
                    let reclaimed = MULTI_DEVICE_BATCHES.with(|cell| {
                        let mut batches = cell.borrow_mut();
                        if let Some(batch) = batches.get_mut(&model_id) {
                            let before_cache =
                                batch.host_cache_memory().map_or(0, |(limit, _)| limit);
                            let (evicted, retained_vision) = if preserve_vision {
                                (batch.evict_tables_only(), false)
                            } else {
                                let before_vision = batch.vision_resident_bytes();
                                let evicted = batch.evict_streamable();
                                let vision = batch.vision_resident_bytes();
                                engine.sync_vision_bytes(&model_id, vision);
                                let evicted = evicted.saturating_sub(before_vision.saturating_sub(vision));
                                (evicted, vision > 0 && evicted == 0)
                            };
                            let after_cache =
                                batch.host_cache_memory().map_or(0, |(limit, _)| limit);
                            Some((evicted, after_cache.saturating_sub(before_cache), retained_vision))
                        } else {
                            None
                        }
                    });
                    let (reclaimed, added_host_cache, retained_vision) = if let Some(measurement) = reclaimed {
                        measurement
                    } else if let Some(img_dev) = state.image_devices.get_mut(&model_id) {
                        (img_dev.evict_l1(), 0, false)
                    } else {
                        engine.cancel_l1(&model_id, generation, op_id);
                        continue;
                    };
                    if retained_vision && added_host_cache == 0 {
                        engine.cancel_l1(&model_id, generation, op_id);
                        continue;
                    }
                    if reclaimed > 0 {
                        vesperforge::context_store::memory::relief_host_allocator();
                    }
                    let now_ms = (clock)();
                    let (_, follow) = engine.on_l1_complete_with_host_cache(
                        &model_id,
                        generation,
                        op_id,
                        reclaimed,
                        added_host_cache,
                        now_ms,
                        (shared.available)(),
                    );
                    queue.extend(follow);
                }
                Action::EvictL2 {
                    model_id,
                    generation,
                    op_id,
                    target_model,
                } => {
                    if state.ticking_text.as_deref() == Some(&model_id) {
                        state.deferred_l1.push(Action::EvictL2 {
                            model_id,
                            generation,
                            op_id,
                            target_model,
                        });
                        continue;
                    }
                    let is_text = engine
                        .slot(&model_id)
                        .is_some_and(|slot| slot.spec.kind == crate::registry::ModelKind::Text);
                    let unload = MULTI_DEVICE_BATCHES
                        .with(|cell| unload_text_batch(&mut cell.borrow_mut(), &model_id))
                        .and_then(|text| {
                            if text {
                                return Ok(());
                            }
                            if let Some(device) = state.image_devices.get_mut(&model_id) {
                                device.unload()?;
                                state.image_devices.remove(&model_id);
                                return Ok(());
                            }
                            if is_text {
                                return Err(format!(
                                    "text model `{model_id}` batch missing during unload"
                                ));
                            }
                            Ok(())
                        });
                    if let Err(error) = unload {
                        eprintln!("vesperforge: model {model_id} unload barrier failed: {error}");
                        queue.extend(engine.on_evict_failed(
                            &model_id, generation, op_id, error, (clock)(),
                            (shared.available)(),
                        ));
                        continue;
                    }
                    let now_ms = (clock)();
                    let (_, follow) = engine.on_evict_complete(
                        &model_id,
                        generation,
                        op_id,
                        now_ms,
                        (shared.available)(),
                    );
                    queue.extend(follow);
                }
                Action::TightenStallLimit {
                    model_id,
                    stall_limit_ms,
                } => {
                    if state.ticking_text.as_deref() == Some(&model_id) {
                        state.deferred_l1.push(Action::TightenStallLimit {
                            model_id,
                            stall_limit_ms,
                        });
                        continue;
                    }
                    MULTI_DEVICE_BATCHES.with(|cell| {
                        if let Some(batch) = cell.borrow_mut().get_mut(&model_id) {
                            batch.set_stall_limit(Duration::from_millis(stall_limit_ms));
                        }
                    });
                }
                Action::RestoreStallLimit {
                    model_id,
                    stall_limit_ms,
                } => {
                    if state.ticking_text.as_deref() == Some(&model_id) {
                        state.deferred_l1.push(Action::RestoreStallLimit {
                            model_id,
                            stall_limit_ms,
                        });
                        continue;
                    }
                    MULTI_DEVICE_BATCHES.with(|cell| {
                        if let Some(batch) = cell.borrow_mut().get_mut(&model_id) {
                            batch.set_stall_limit(Duration::from_millis(stall_limit_ms));
                        }
                    });
                }
            }
        }
        refresh_shared(engine);
    };

    // Kick off any models marked `preload = true`.
    let preload_ids: Vec<String> = engine
        .registry()
        .specs()
        .filter(|spec| spec.preload)
        .map(|spec| spec.id.clone())
        .collect();
    for id in preload_ids {
        let now_ms = (clock)();
        if let Ok(actions) = engine.request_manual_load(&id, now_ms, (shared.available)()) {
            process_actions(actions, &mut engine, &mut state);
        }
    }

    let load_deadline_actions = |engine: &mut AdmissionEngine, state: &mut DeviceState, now_ms| {
        let mut actions = engine.poll_load_deadlines(now_ms, shared.available.as_ref());
        let cancelled: Vec<_> = state
            .waiters
            .iter()
            .filter_map(|(ticket, waiter)| {
                (waiter.tx.is_closed() || waiter.cancel.is_cancelled()).then_some(*ticket)
            })
            .collect();
        for ticket in cancelled {
            let waiter = state.waiters.remove(&ticket).unwrap();
            actions.extend(engine.cancel_ticket(ticket, now_ms, (shared.available)()));
            refresh_shared(engine);
            let _ = waiter.tx.send(Err(request_cancelled()));
        }
        actions
    };

    let handle_submission = |submission: Submission,
                             entries: &mut Vec<Entry>,
                             state: &mut DeviceState,
                             engine: &mut AdmissionEngine| {
        let (el, ew, ep) = shared.external_usage();
        engine.set_external_usage(el, ew, ep);
        let now_ms = (clock)();
        match submission {
            Submission::Work(factory, lease) => {
                let mut work = factory();
                let wake_outbox = resume_tx.clone();
                work.set_wake(Arc::new(move || {
                    if let Some(tx) = wake_outbox.upgrade() {
                        let _ = tx.send(Submission::Wake);
                    }
                }));
                let now = Instant::now();
                entries.push(Entry {
                    lease,
                    work,
                    admitted: now,
                    ready_at: now,
                });
            }
            Submission::Text { model_id, lane, mut lease } => {
                let finish_grant = |id, engine: &mut AdmissionEngine, state: &mut DeviceState| {
                    let actions = engine.release_grant(id, now_ms, unix_ms_now(), (shared.available)());
                    process_actions(actions, engine, state);
                };
                let grant_id = lease.multi_grant_id().expect("multi-model text grant");
                if lane.cancelled() {
                    lease.take_multi_grant();
                    finish_grant(grant_id, engine, state);
                    lane.reject(request_cancelled());
                    return;
                }
                let needed = MULTI_DEVICE_BATCHES.with(|cell| {
                    cell.borrow().get(&model_id).map(|batch| batch.unloaded_vision_bytes(&lane))
                });
                let Some(needed) = needed else {
                    lease.take_multi_grant();
                    finish_grant(grant_id, engine, state);
                    lane.reject(Fault::new("device_unavailable", "Text model is not resident"));
                    return;
                };
                let reservation = engine.vision_reservation(grant_id, needed > 0);
                let extra = needed.saturating_sub(reservation.map_or(0, |(_, bytes)| bytes));
                if extra > 0 {
                    let more = Memory { wired: extra, peak: extra };
                    let (mut result, actions) = engine.try_grow_lane(grant_id, more, now_ms, (shared.available)());
                    if !actions.is_empty() {
                        process_actions(actions, engine, state);
                        let (retry, actions) = engine.try_grow_lane(grant_id, more, now_ms, (shared.available)());
                        process_actions(actions, engine, state);
                        result = retry;
                    }
                    if let Err(fault) = result {
                        lease.take_multi_grant();
                        finish_grant(grant_id, engine, state);
                        lane.reject(fault);
                        return;
                    }
                    refresh_shared(engine);
                }
                let (evicted, added_host_cache, before, vision, failed_join) = MULTI_DEVICE_BATCHES.with(|cell| {
                    let mut batches = cell.borrow_mut();
                    let batch = batches.get_mut(&model_id).expect("granted text model");
                    let before = batch.vision_resident_bytes();
                    let (evicted, cache, failed_join) = batch.join(*lane, lease, 0);
                    (evicted, cache, before, batch.vision_resident_bytes(), failed_join)
                });
                engine.record_internal_l1_eviction_with_host_cache(&model_id, evicted, added_host_cache);
                engine.sync_vision_bytes(&model_id, vision);
                engine.settle_grant_vision(grant_id, reservation, extra, vision > 0);
                if let Some(failed) = failed_join {
                    finish_grant(failed.grant_id, engine, state);
                    failed.finish();
                } else if evicted > 0 || added_host_cache > 0 || before != vision || reservation.is_some() || extra > 0 {
                    refresh_shared(engine);
                }
            }
            Submission::DrainRetired(done) => {
                MULTI_DEVICE_BATCHES.with(|cell| {
                    for batch in cell.borrow_mut().values_mut() {
                        batch.release_retired("admission");
                    }
                });
                let _ = done.send(());
            }
            Submission::Enqueue {
                request,
                vision_bytes,
                aging_at_ms,
                cancel,
                grant_tx,
                reply,
            } => {
                if reply.is_closed() {
                    return;
                }
                if cancel.is_cancelled() {
                    let _ = reply.send(Err(request_cancelled()));
                    return;
                }
                let aging = aging_at_ms.unwrap_or(request.enqueued_at_ms);
                let result = refresh_unloaded(engine, state, &request.model_id).and_then(|()| {
                    engine.enqueue_with_vision(request, vision_bytes, aging, now_ms, (shared.available)())
                });
                match result {
                    Ok((ticket_id, actions)) => {
                        state.waiters.insert(
                            ticket_id,
                            Waiter {
                                tx: grant_tx,
                                cancel,
                            },
                        );
                        refresh_shared(engine);
                        let sent = reply.send(Ok(ticket_id)).is_ok();
                        process_actions(actions, engine, state);
                        if !sent {
                            state.waiters.remove(&ticket_id);
                            let rollback =
                                engine.cancel_ticket(ticket_id, now_ms, (shared.available)());
                            process_actions(rollback, engine, state);
                        }
                    }
                    Err(fault) => {
                        refresh_shared(engine);
                        let _ = reply.send(Err(fault));
                    }
                }
            }
            Submission::RefreshCheckpoint { model_id, permit: _permit, reply } => {
                if reply.is_closed() {
                    return;
                }
                let _ = reply.send(refresh_unloaded(engine, state, &model_id));
            }
            Submission::ValidateEnvelope {
                model_id,
                lane_memory,
                permit: _permit,
                reply,
            } => {
                if reply.is_closed() {
                    return;
                }
                let res = refresh_unloaded(engine, state, &model_id)
                    .and_then(|()| engine.validate_envelope(&model_id, lane_memory));
                refresh_shared(engine);
                let _ = reply.send(res);
            }
            Submission::CancelTicket { ticket_id } => {
                state.waiters.remove(&ticket_id);
                let actions = engine.cancel_ticket(ticket_id, now_ms, (shared.available)());
                process_actions(actions, engine, state);
            }
            Submission::GrowGrant {
                grant_id,
                more,
                reply,
            } => {
                let (mut result, actions) =
                    engine.try_grow_lane(grant_id, more, now_ms, (shared.available)());
                if !actions.is_empty() {
                    process_actions(actions, engine, state);
                    if result.is_err() {
                        let (retry, actions) =
                            engine.try_grow_lane(grant_id, more, now_ms, (shared.available)());
                        process_actions(actions, engine, state);
                        result = retry;
                    }
                }
                refresh_shared(engine);
                let _ = reply.send(result);
            }
            Submission::ActivateGrant { grant_id } => {
                engine.activate_grant(grant_id, now_ms, unix_ms_now());
                refresh_shared(engine);
            }
            Submission::ReleaseGrant { grant_id } => {
                let actions =
                    engine.release_grant(grant_id, now_ms, unix_ms_now(), (shared.available)());
                process_actions(actions, engine, state);
            }
            Submission::ControlLoad { model_id, reply } => {
                let result = refresh_unloaded(engine, state, &model_id).and_then(|()| {
                    engine.request_manual_load(&model_id, now_ms, (shared.available)())
                });
                match result {
                    Ok(actions) => {
                        process_actions(actions, engine, state);
                        let snap = engine
                            .snapshots()
                            .into_iter()
                            .find(|s| s.id == model_id)
                            .ok_or_else(|| Fault::new("model_not_found", "Model not found"));
                        let _ = reply.send(snap);
                    }
                    Err(fault) => {
                        refresh_shared(engine);
                        let _ = reply.send(Err(fault));
                    }
                }
            }
            Submission::ControlUnload {
                model_id,
                drain,
                reply,
            } => match engine.request_manual_unload(&model_id, drain, now_ms, (shared.available)())
            {
                Ok(actions) => {
                    process_actions(actions, engine, state);
                    if let Some(fault) = engine.eviction_error(&model_id) {
                        let _ = reply.send(Err(fault));
                        return;
                    }
                    let snap = engine
                        .snapshots()
                        .into_iter()
                        .find(|s| s.id == model_id)
                        .ok_or_else(|| Fault::new("model_not_found", "Model not found"));
                    let _ = reply.send(snap);
                }
                Err(fault) => {
                    refresh_shared(engine);
                    let _ = reply.send(Err(fault));
                }
            },
            Submission::TickAdmission {
                pressure_level,
                reply,
            } => {
                let actions = engine.tick(now_ms, (shared.available)(), pressure_level);
                if !actions.is_empty() {
                    process_actions(actions, engine, state);
                } else {
                    refresh_shared(engine);
                }
                let _ = reply.send(());
            }
            Submission::SetSuspendMinTokens { min_tokens } => {
                state.suspend_min_tokens = Some(min_tokens);
                MULTI_DEVICE_BATCHES.with(|cell| {
                    for batch in cell.borrow_mut().values_mut() {
                        batch.set_suspend_min_tokens(min_tokens);
                    }
                });
            }
            Submission::SetResumeTimeout { timeout } => {
                state.resume_timeout = Some(timeout);
                MULTI_DEVICE_BATCHES.with(|cell| {
                    for batch in cell.borrow_mut().values_mut() {
                        batch.set_resume_timeout(timeout);
                    }
                });
            }
            Submission::SuspendAndReserve { reply, .. } => {
                let _ = reply.send(Err(memory_fault()));
            }
            Submission::Wake => {}
        }
    };

    let rollback_spilled_ids = |model_id: &str,
                                spilled_ids: &[u64],
                                engine: &mut AdmissionEngine,
                                state: &mut DeviceState| {
        let Some(mut batch) = MULTI_DEVICE_BATCHES.with(|cell| cell.borrow_mut().remove(model_id))
        else {
            return;
        };
        let mut dropped_suspended = Vec::new();
        let mut released_grants = Vec::new();
        let mut resume_failed = false;
        batch.poll_suspended_ids_now(spilled_ids, &mut |event| match event {
            BatchEvent::ReleaseResident {
                wired,
                vision,
                added_host_cache,
            } => {
                if wired > 0 || vision > 0 || added_host_cache > 0 {
                    if vision > 0 { engine.sync_vision_bytes(model_id, 0); }
                    engine.record_internal_l1_eviction_with_host_cache(
                        model_id,
                        wired,
                        added_host_cache,
                    );
                    refresh_shared(engine);
                }
                Ok(())
            }
            BatchEvent::SuspendedDropped { suspended_id } => {
                dropped_suspended.push(suspended_id);
                Ok(())
            }
            BatchEvent::TryAcquireResume {
                suspended_id,
                memory,
                out,
            } => {
                let (el, ew, ep) = shared.external_usage();
                engine.set_external_usage(el, ew, ep);
                let Some(tx) = resume_tx.upgrade() else {
                    resume_failed = true;
                    return Err(device_unavailable());
                };
                if let Some(grant) = engine.try_admit_resume_bypassing_pressure(
                    model_id,
                    suspended_id,
                    memory,
                    (clock)(),
                    unix_ms_now(),
                    (shared.available)(),
                ) {
                    refresh_shared(engine);
                    *out = Some(Lease::from_multi_resume(
                        shared.clone(),
                        &grant,
                        (*tx).clone(),
                    ));
                    Ok(())
                } else {
                    resume_failed = true;
                    Err(memory_fault())
                }
            }
            BatchEvent::GrantReleased { grant_id } => {
                released_grants.push(grant_id);
                Ok(())
            }
            _ => Ok(()),
        });
        if resume_failed {
            eprintln!(
                "vesperforge: spill rollback for model `{model_id}` deferred re-admission of {spilled_ids:?}"
            );
        }
        MULTI_DEVICE_BATCHES.with(|cell| {
            cell.borrow_mut().insert(model_id.to_owned(), batch);
        });
        if !released_grants.is_empty() || !dropped_suspended.is_empty() {
            let (el, ew, ep) = shared.external_usage();
            engine.set_external_usage(el, ew, ep);
        }
        for grant_id in released_grants {
            let actions = engine.release_grant(
                grant_id,
                (clock)(),
                unix_ms_now(),
                (shared.available)(),
            );
            if !actions.is_empty() {
                process_actions(actions, engine, state);
            } else {
                refresh_shared(engine);
            }
        }
        if !dropped_suspended.is_empty() {
            let actions = engine.drop_suspended_lanes(
                model_id,
                &dropped_suspended,
                (clock)(),
                unix_ms_now(),
                (shared.available)(),
            );
            if !actions.is_empty() {
                process_actions(actions, engine, state);
            } else {
                refresh_shared(engine);
            }
        }
    };

    let advance_spill = |active_spill: &mut Option<ActivePressureSpill>,
                         engine: &mut AdmissionEngine,
                         state: &mut DeviceState| {
        advance_active_pressure_spill(
            active_spill,
            engine,
            state,
            (clock)(),
            (shared.available)(),
            |_, victim_id, skip_lanes, deadline, engine| {
                let Some(mut batch) =
                    MULTI_DEVICE_BATCHES.with(|cell| cell.borrow_mut().remove(victim_id))
                else {
                    return (crate::text_api::SuspendAttempt::None, None);
                };
                let mut spilled_sid = None;
                let attempt = batch.suspend_paused_for_pressure_skipping(
                    skip_lanes,
                    deadline,
                    &mut |event| {
                        if let BatchEvent::LaneSuspended {
                            grant_id: Some(grant_id),
                            suspended_id,
                            ..
                        } = event
                            && engine
                                .release_grant_for_suspend_deferred(
                                    grant_id,
                                    suspended_id,
                                    (clock)(),
                                    unix_ms_now(),
                                )
                                .is_some()
                        {
                            spilled_sid = Some(suspended_id);
                            refresh_shared(engine);
                        }
                        Ok(())
                    },
                );
                MULTI_DEVICE_BATCHES.with(|cell| {
                    cell.borrow_mut().insert(victim_id.to_owned(), batch);
                });
                (attempt, spilled_sid)
            },
            |state, actions, engine| {
                if !actions.is_empty() {
                    process_actions(actions, engine, state);
                } else {
                    refresh_shared(engine);
                }
            },
            |state, victim_id, suspended_id, engine| {
                rollback_spilled_ids(victim_id, &[suspended_id], engine, state);
                refresh_shared(engine);
            },
        );
    };

    loop {
        loop {
            match rx.try_recv() {
                Ok(submission) => handle_submission(
                    submission,
                    &mut entries,
                    &mut state,
                    &mut engine,
                ),
                Err(mpsc::TryRecvError::Disconnected) => {
                    closed = true;
                    break;
                }
                Err(mpsc::TryRecvError::Empty) => break,
            }
        }
        let poll_interval = if engine.stats().queued_requests > 0 {
            Duration::from_millis(250)
        } else {
            Duration::from_secs(1)
        };
        if last_pressure_poll.elapsed() >= poll_interval {
            last_pressure_poll = Instant::now();
            if let Some(timeout) = vision_idle
                && MULTI_DEVICE_BATCHES.with(|cell| sweep_idle_text_batches(&mut cell.borrow_mut(), &mut engine, timeout))
            {
                refresh_shared(&engine);
            }
            let (el, ew, ep) = shared.external_usage();
            engine.set_external_usage(el, ew, ep);
            let now_ms = (clock)();
            let actions = engine.tick(now_ms, (shared.available)(), shared.sample_memory_pressure());
            if !actions.is_empty() {
                process_actions(actions, &mut engine, &mut state);
            }
        }
        if !closed && active_spill.is_some() {
            advance_spill(&mut active_spill, &mut engine, &mut state);
        } else if !closed && engine.stats().queued_requests > 0 {
            let now_ms = (clock)();
            if last_pressure_suspend_ms != Some(now_ms) {
                let pressured_ids: Vec<String> = MULTI_DEVICE_BATCHES.with(|cell| {
                    cell.borrow()
                        .iter()
                        .filter_map(|(id, batch)| {
                            (batch.has_active_hosts()
                                && batch.has_spillable_paused_lane()
                                && !batch.has_suspending()
                                && engine.has_same_model_pressured_waiter(
                                    id,
                                    now_ms,
                                    SAME_MODEL_PRESSURE_SUSPEND_WAIT_MS,
                                ))
                            .then_some(id.clone())
                        })
                        .collect()
                });
                let any_same_model_suspending = MULTI_DEVICE_BATCHES.with(|cell| {
                    cell.borrow().iter().any(|(id, batch)| {
                        batch.has_suspending()
                            && engine.has_same_model_pressured_waiter(
                                id,
                                now_ms,
                                SAME_MODEL_PRESSURE_SUSPEND_WAIT_MS,
                            )
                    })
                });
                if !pressured_ids.is_empty() {
                    last_pressure_suspend_ms = Some(now_ms);
                    let deadline =
                        Instant::now() + vesperforge::text_engine::SUSPEND_DURABLE_TIMEOUT;
                    for id in pressured_ids {
                        if Instant::now() >= deadline || active_spill.is_some() {
                            break;
                        }
                        active_spill = Some(ActivePressureSpill::new(
                            ActiveSpillKind::SameModel { model_id: id },
                            deadline,
                        ));
                        advance_spill(&mut active_spill, &mut engine, &mut state);
                    }
                } else if !any_same_model_suspending
                    && let Some((target_id, head_ticket_id)) =
                        engine.cross_model_pressured_target(now_ms, CROSS_MODEL_PRESSURE_SUSPEND_WAIT_MS)
                {
                    let (has_spillable_victim, any_suspending) =
                        MULTI_DEVICE_BATCHES.with(|cell| {
                            let batches = cell.borrow();
                            let victims = engine.cross_model_spill_victims(&target_id);
                            let any_suspending = victims
                                .iter()
                                .any(|vid| batches.get(vid).is_some_and(TextBatch::has_suspending));
                            let has_spillable = victims.iter().any(|vid| {
                                batches.get(vid).is_some_and(|b| {
                                    b.has_active_hosts()
                                        && b.has_spillable_paused_lane()
                                        && !b.has_suspending()
                                })
                            });
                            (has_spillable, any_suspending)
                        });
                    if !any_suspending && has_spillable_victim {
                        last_pressure_suspend_ms = Some(now_ms);
                        let deadline =
                            Instant::now() + vesperforge::text_engine::SUSPEND_DURABLE_TIMEOUT;
                        active_spill = Some(ActivePressureSpill::new(
                            ActiveSpillKind::CrossModel {
                                target_id,
                                head_ticket_id,
                            },
                            deadline,
                        ));
                        advance_spill(&mut active_spill, &mut engine, &mut state);
                    }
                }
            }
        } else {
            last_pressure_suspend_ms = None;
        }
        if closed {
            active_spill = None;
            for (_, mut flight) in std::mem::take(&mut state.loads) {
                flight.loader.abort();
            }
            MULTI_DEVICE_BATCHES.with(|cell| {
                for (id, batch) in cell.borrow_mut().iter_mut() {
                    let dropped = batch.shutdown();
                    if !dropped.is_empty() {
                        let _ = engine.drop_suspended_lanes(
                            id,
                            &dropped,
                            (clock)(),
                            unix_ms_now(),
                            (shared.available)(),
                        );
                    }
                }
            });
        }
        let text_idle = MULTI_DEVICE_BATCHES.with(|cell| cell.borrow().values().all(TextBatch::idle));
        if closed && entries.is_empty() && text_idle && state.loads.is_empty() {
            state.image_devices.clear();
            MULTI_DEVICE_BATCHES.with(|cell| cell.borrow_mut().clear());
            return;
        }
        let now = Instant::now();
        let rank = |cancelled: bool, class: WorkClass, admitted: Instant| {
            let overdue = now.duration_since(admitted) >= max_wait;
            (
                if cancelled {
                    0
                } else if overdue {
                    1
                } else {
                    2 + class as u8
                },
                admitted,
            )
        };

        let rr_batch = MULTI_DEVICE_BATCHES.with(|cell| {
            let batches = cell.borrow();
            pick_round_robin_batch(&batches, &rr_cursor).map(|id| {
                let batch = &batches[&id];
                (id, rank(batch.cancelled(), batch.class(), text_since))
            })
        });
        let next_work = entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| {
                entry.work.runnable()
                    && (entry.work.cancelled() || !entry.work.waiting_io() || now >= entry.ready_at)
            })
            .map(|(i, entry)| (rank(entry.work.cancelled(), entry.work.class(), entry.admitted), i))
            .min_by_key(|(rank, _)| *rank);
        let next_load = state
            .loads
            .iter()
            .filter(|(_, flight)| now >= flight.ready_at)
            .map(|(id, flight)| {
                (
                    rank(false, WorkClass::ModelLoadShard, flight.admitted),
                    id.clone(),
                )
            })
            .min_by_key(|(rank, _)| *rank);

        enum Pick {
            Text(String),
            Work(usize),
            Load(String),
            Idle,
        }
        let mut best_rank = None;
        let mut pick = Pick::Idle;
        if let Some((id, r)) = rr_batch {
            best_rank = Some(r);
            pick = Pick::Text(id);
        }
        if let Some((r, i)) = next_work
            && best_rank.is_none_or(|cur| r < cur)
        {
            best_rank = Some(r);
            pick = Pick::Work(i);
        }
        if let Some((r, id)) = next_load
            && best_rank.is_none_or(|cur| r < cur)
        {
            pick = Pick::Load(id);
        }

        match pick {
            Pick::Text(id) => {
                let mut batch = MULTI_DEVICE_BATCHES
                    .with(|cell| cell.borrow_mut().remove(&id).unwrap());
                shared.ticks[batch.class() as usize].fetch_add(1, Ordering::Relaxed);
                let (el, ew, ep) = shared.external_usage();
                engine.set_external_usage(el, ew, ep);
                let before_vision = batch.vision_resident_bytes();
                let mut suspended_any = false;
                let mut suspended_ids = Vec::new();
                let mut aborted_suspends = Vec::new();
                let mut dropped_suspended = Vec::new();
                state.ticking_text = Some(id.clone());
                batch.tick(|| rx.waiting(), |event| match event {
                    BatchEvent::ReleaseResident {
                        wired,
                        vision,
                        added_host_cache,
                    } => {
                        if wired > 0 || vision > 0 || added_host_cache > 0 {
                            if vision > 0 { engine.sync_vision_bytes(&id, 0); }
                            engine.record_internal_l1_eviction_with_host_cache(
                                &id,
                                wired,
                                added_host_cache,
                            );
                            refresh_shared(&engine);
                        }
                        Ok(())
                    }
                    BatchEvent::TryGrow { grant_id, more } => {
                        let (el, ew, ep) = shared.external_usage();
                        engine.set_external_usage(el, ew, ep);
                        let now_ms = (clock)();
                        let os_avail = (shared.available)();
                        let (res, actions) =
                            engine.try_grow_lane(grant_id, more, now_ms, os_avail);
                        if !actions.is_empty() {
                            process_actions(actions, &mut engine, &mut state);
                            if res.is_err() {
                                let (retry, more_actions) = engine.try_grow_lane(
                                    grant_id,
                                    more,
                                    now_ms,
                                    (shared.available)(),
                                );
                                if !more_actions.is_empty() {
                                    process_actions(more_actions, &mut engine, &mut state);
                                }
                                refresh_shared(&engine);
                                return retry;
                            }
                        }
                        refresh_shared(&engine);
                        res
                    }
                    BatchEvent::LaneSuspended {
                        grant_id,
                        suspended_id,
                        ..
                    } => {
                        if let Some(grant_id) = grant_id
                            && engine
                                .release_grant_for_suspend_deferred(
                                    grant_id,
                                    suspended_id,
                                    (clock)(),
                                    unix_ms_now(),
                                )
                                .is_some()
                        {
                            suspended_any = true;
                            suspended_ids.push(suspended_id);
                            refresh_shared(&engine);
                        }
                        Ok(())
                    }
                    BatchEvent::LaneSuspendAborted { lane_id } => {
                        aborted_suspends.push(lane_id);
                        Ok(())
                    }
                    BatchEvent::SuspendedDropped { suspended_id } => {
                        dropped_suspended.push(suspended_id);
                        Ok(())
                    }
                    BatchEvent::TryAcquireResume {
                        suspended_id,
                        memory,
                        out,
                    } => {
                        if active_spill
                            .as_ref()
                            .is_some_and(|spill| spill.blocks_resume(&id, suspended_id))
                        {
                            return Err(memory_fault());
                        }
                        let (el, ew, ep) = shared.external_usage();
                        engine.set_external_usage(el, ew, ep);
                        let Some(tx) = resume_tx.upgrade() else {
                            return Err(device_unavailable());
                        };
                        if let Some(grant) = engine.try_admit_resume(
                            &id,
                            suspended_id,
                            memory,
                            (clock)(),
                            unix_ms_now(),
                            (shared.available)(),
                        ) {
                            refresh_shared(&engine);
                            *out = Some(Lease::from_multi_resume(
                                shared.clone(),
                                &grant,
                                (*tx).clone(),
                            ));
                            Ok(())
                        } else {
                            Err(memory_fault())
                        }
                    }
                    BatchEvent::GrantReleased { grant_id } => {
                        let (el, ew, ep) = shared.external_usage();
                        engine.set_external_usage(el, ew, ep);
                        let actions = engine.release_grant(
                            grant_id,
                            (clock)(),
                            unix_ms_now(),
                            (shared.available)(),
                        );
                        if !actions.is_empty() {
                            process_actions(actions, &mut engine, &mut state);
                        } else {
                            refresh_shared(&engine);
                        }
                        Ok(())
                    }
                });
                let vision = batch.vision_resident_bytes();
                if vision != before_vision {
                    engine.sync_vision_bytes(&id, vision);
                    refresh_shared(&engine);
                }
                MULTI_DEVICE_BATCHES.with(|cell| {
                    cell.borrow_mut().insert(id.clone(), batch);
                });
                state.ticking_text = None;
                let deferred_l1 = std::mem::take(&mut state.deferred_l1);
                if !deferred_l1.is_empty() {
                    process_actions(deferred_l1, &mut engine, &mut state);
                }
                if !dropped_suspended.is_empty() || suspended_any {
                    let (el, ew, ep) = shared.external_usage();
                    engine.set_external_usage(el, ew, ep);
                }
                if !dropped_suspended.is_empty() {
                    if let Some(spill) = active_spill.as_mut() {
                        spill.remove_dropped(&id, &dropped_suspended);
                    }
                    let actions = engine.drop_suspended_lanes(
                        &id,
                        &dropped_suspended,
                        (clock)(),
                        unix_ms_now(),
                        (shared.available)(),
                    );
                    if !actions.is_empty() {
                        process_actions(actions, &mut engine, &mut state);
                    } else {
                        refresh_shared(&engine);
                    }
                }
                if !aborted_suspends.is_empty()
                    && let Some(spill) = active_spill.as_mut()
                {
                    spill.record_aborted(&id, &aborted_suspends);
                }
                if suspended_any {
                    let now_ms = (clock)();
                    if let Some(spill) = active_spill.as_mut() {
                        let (satisfied, actions) = spill.on_suspended(
                            &id,
                            &suspended_ids,
                            &mut engine,
                            now_ms,
                            (shared.available)(),
                        );
                        if !actions.is_empty() {
                            process_actions(actions, &mut engine, &mut state);
                        } else {
                            refresh_shared(&engine);
                        }
                        if satisfied {
                            active_spill = None;
                        }
                    } else {
                        let (_, actions) = engine.schedule_after_same_model_suspend(
                            &id,
                            now_ms,
                            (shared.available)(),
                        );
                        if !actions.is_empty() {
                            process_actions(actions, &mut engine, &mut state);
                        } else {
                            refresh_shared(&engine);
                        }
                    }
                }
                if active_spill.as_ref().is_some_and(|spill| !spill.is_inflight()) {
                    advance_spill(&mut active_spill, &mut engine, &mut state);
                }
                rr_cursor = Some(id);
                text_since = Instant::now();
            }
            Pick::Work(i) => {
                let mut entry = entries.remove(i);
                let work_class = entry.work.class();
                MULTI_DEVICE_BATCHES.with(|cell| {
                    for batch in cell.borrow_mut().values_mut() {
                        batch.release_retired("work");
                    }
                });
                if !entry.lease.active {
                    if let Some((grant_id, _)) = entry.lease.multi_grant {
                        let now_ms = (clock)();
                        engine.activate_grant(grant_id, now_ms, unix_ms_now());
                        refresh_shared(&engine);
                        entry.lease.active = true;
                    } else {
                        entry.lease.activate();
                    }
                }
                let sync_model = entry.work.l1_sync_model().map(str::to_owned);
                if let Some(model_id) = sync_model.as_deref()
                    && let Some(dev) = state.image_devices.get_mut(model_id)
                {
                    let headroom = engine.available_l1_headroom((shared.available)());
                    let allowed = dev.l1_resident_bytes().saturating_add(headroom);
                    dev.set_l1_budget_bytes(allowed);
                }
                let done = entry.work.advance_with(&mut state.image_devices);
                if let Some(model_id) = sync_model.as_deref()
                    && let Some(dev) = state.image_devices.get(model_id)
                {
                    engine.sync_l1_cache_bytes(model_id, dev.l1_resident_bytes());
                    refresh_shared(&engine);
                }
                let still_waiting_io = !done && entry.work.waiting_io();
                if !still_waiting_io {
                    shared.ticks[work_class as usize].fetch_add(1, Ordering::Relaxed);
                }
                if !done {
                    let now = Instant::now();
                    entry.admitted = now;
                    entry.ready_at = if still_waiting_io {
                        now + LOAD_IO_POLL_INTERVAL
                    } else {
                        now
                    };
                    entries.push(entry);
                } else {
                    if let Some((grant_id, _)) = entry.lease.multi_grant.take() {
                        let now_ms = (clock)();
                        let actions = engine.release_grant(
                            grant_id,
                            now_ms,
                            unix_ms_now(),
                            (shared.available)(),
                        );
                        process_actions(actions, &mut engine, &mut state);
                    }
                    drop(entry);
                    let (el, ew, ep) = shared.external_usage();
                    engine.set_external_usage(el, ew, ep);
                    let now_ms = (clock)();
                    let actions =
                        engine.tick(now_ms, (shared.available)(), shared.sample_memory_pressure());
                    if !actions.is_empty() {
                        process_actions(actions, &mut engine, &mut state);
                    }
                }
            }
            Pick::Load(id) => {
                MULTI_DEVICE_BATCHES.with(|cell| {
                    for batch in cell.borrow_mut().values_mut() {
                        batch.release_retired("load");
                    }
                });
                let now_ms = (clock)();
                let actions = load_deadline_actions(&mut engine, &mut state, now_ms);
                if !actions.is_empty() {
                    process_actions(actions, &mut engine, &mut state);
                }
                let Some(mut flight) = state.loads.remove(&id) else {
                    continue;
                };
                let mut step = flight.loader.advance();
                let waiting_io = matches!(step, Ok(LoadStep::WaitingIo(_)));
                if !waiting_io {
                    shared.ticks[WorkClass::ModelLoadShard as usize].fetch_add(1, Ordering::Relaxed);
                }
                if matches!(
                    step,
                    Ok(LoadStep::Ready { .. } | LoadStep::ReadyImage { .. })
                ) && flight
                    .spec
                    .disk_fingerprint
                    .as_ref()
                    .is_some_and(|fp| fp.has_changed())
                {
                    step = Err(Fault::new(
                        "device_unavailable",
                        "Checkpoint changed during the load",
                    ));
                }
                let model_id = &flight.spec.id;
                // An orphan can cross the grace threshold while this step is running.
                if let Ok(LoadStep::Progress(pct) | LoadStep::WaitingIo(pct)) = &step {
                    engine.on_load_progress(model_id, flight.generation, flight.op_id, *pct);
                }
                let now_ms = (clock)();
                let mut actions = load_deadline_actions(&mut engine, &mut state, now_ms);
                if !engine.is_current_load(model_id, flight.generation, flight.op_id) {
                    drop(step);
                    flight.loader.abort();
                    drop(flight);
                    process_actions(actions, &mut engine, &mut state);
                    continue;
                }
                let now_ms = (clock)();
                match step {
                    Ok(LoadStep::Progress(_) | LoadStep::WaitingIo(_)) => {
                        let now = Instant::now();
                        flight.admitted = now;
                        flight.ready_at = if waiting_io { now + LOAD_IO_POLL_INTERVAL } else { now };
                        state.loads.insert(id, flight);
                    }
                    Ok(LoadStep::Ready {
                        device,
                        resident_wired,
                        resident_peak,
                    }) => {
                        let (accepted, follow) = engine.on_load_complete(
                            model_id,
                            flight.generation,
                            flight.op_id,
                            resident_wired,
                            resident_peak,
                            now_ms,
                            unix_ms_now(),
                            (shared.available)(),
                        );
                        if accepted {
                            let mut batch = TextBatch::new(device, options.stall_limit);
                            let wake_outbox = resume_tx.clone();
                            batch.set_wake(Arc::new(move || {
                                if let Some(tx) = wake_outbox.upgrade() {
                                    let _ = tx.send(Submission::Wake);
                                }
                            }));
                            if let Some(min_tokens) = state.suspend_min_tokens {
                                batch.set_suspend_min_tokens(min_tokens);
                            }
                            if let Some(timeout) = state.resume_timeout {
                                batch.set_resume_timeout(timeout);
                            }
                            MULTI_DEVICE_BATCHES.with(|cell| {
                                cell.borrow_mut().insert(id, batch);
                            });
                        }
                        actions.extend(follow);
                    }
                    Ok(LoadStep::ReadyImage {
                        device,
                        resident_wired,
                        resident_peak,
                    }) => {
                        let (accepted, follow) = engine.on_load_complete(
                            model_id,
                            flight.generation,
                            flight.op_id,
                            resident_wired,
                            resident_peak,
                            now_ms,
                            unix_ms_now(),
                            (shared.available)(),
                        );
                        if accepted {
                            state.image_devices.insert(id, device);
                        }
                        actions.extend(follow);
                    }
                    Err(fault) => {
                        let permanent = fault.code == "model_too_large";
                        let (_, follow) = engine.on_load_failed(
                            model_id,
                            flight.generation,
                            flight.op_id,
                            permanent,
                            fault.message,
                            now_ms,
                            (shared.available)(),
                        );
                        actions.extend(follow);
                    }
                }
                process_actions(actions, &mut engine, &mut state);
            }
            Pick::Idle if closed => {
                state.image_devices.clear();
                MULTI_DEVICE_BATCHES.with(|cell| cell.borrow_mut().clear());
                return;
            }
            Pick::Idle => {
                let timeout = if entries.is_empty() && text_idle && state.loads.is_empty() {
                    Duration::from_millis(50)
                } else {
                    Duration::from_millis(2)
                };
                let now = Instant::now();
                let timeout = state.loads.values()
                    .map(|flight| flight.ready_at.saturating_duration_since(now))
                    .chain(
                        entries
                            .iter()
                            .filter(|entry| entry.work.waiting_io())
                            .map(|entry| entry.ready_at.saturating_duration_since(now)),
                    )
                    .fold(timeout, Duration::min);
                match rx.recv_timeout(timeout) {
                    Ok(submission) => handle_submission(
                        submission,
                        &mut entries,
                        &mut state,
                        &mut engine,
                    ),
                    Err(mpsc::RecvTimeoutError::Disconnected) => closed = true,
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                }
            }
        }
    }
}

pub(crate) struct CancelOnDrop(pub CancellationToken);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn admission_frees_memory_snapshots_before_a_host_reserve_denial() {
        let budget = DualGateBudget {
            metal_cap_bytes: 100,
            policy_cap_bytes: 100,
            os_reserve_bytes: 50,
            max_active_lanes: 4,
        };
        let mut asked = Vec::new();
        // Only the host reserve blocks it, so snapshots go first and a live resample is preferred.
        assert!(check_admission_freeing(&budget, 10, 10, 30, 60, |need| { asked.push(need); 20 }, || Some(80)).is_ok());
        assert!(check_admission_freeing(&budget, 10, 10, 30, 60, |need| { asked.push(need); 20 }, || Some(65)).is_err());
        assert!(check_admission_freeing(&budget, 10, 10, 30, 60, |need| { asked.push(need); 20 }, || None).is_ok());
        assert!(check_admission_freeing(&budget, 10, 10, 30, 60, |need| { asked.push(need); 0 }, || Some(80)).is_err());
        // A wired or peak denial never frees snapshots.
        assert!(check_admission_freeing(&budget, 200, 10, 0, 1000, |need| { asked.push(need); 1 << 40 }, || None).is_err());
        assert_eq!(asked, [20, 20, 20, 20]);
    }

    use super::*;

    #[tokio::test]
    async fn cancellation_during_a_load_step_uses_the_progress_from_that_step() {
        struct Loader {
            flight: Mutex<Option<Flight>>,
        }
        struct Flight {
            entered: Option<oneshot::Sender<()>>,
            released: mpsc::Receiver<()>,
            outcome: Option<oneshot::Sender<bool>>,
            progress: u8,
        }
        impl ModelLoader for Loader {
            fn start_load(&self, _: &ModelSpec) -> Result<Box<dyn ShardLoader>> {
                Ok(Box::new(self.flight.lock().unwrap().take().unwrap()))
            }
        }
        impl ShardLoader for Flight {
            fn advance(&mut self) -> Result<LoadStep> {
                if let Some(entered) = self.entered.take() {
                    entered.send(()).unwrap();
                    self.released.recv().unwrap();
                    return Ok(LoadStep::Progress(self.progress));
                }
                self.outcome.take().unwrap().send(true).unwrap();
                Err(Fault::new("device_unavailable", "end synthetic load"))
            }

            fn abort(&mut self) {
                if let Some(outcome) = self.outcome.take() {
                    outcome.send(false).unwrap();
                }
            }
        }

        let config = crate::config::Config::parse_toml(
            r#"
            [models.text]
            kind = "text"
            path = "/synthetic/text"
        "#,
        )
        .unwrap();
        for (progress, continues) in [(10, false), (51, true)] {
            let registry = ModelRegistry::from_config(&config).unwrap();
            let (entered, in_step) = oneshot::channel();
            let (release, released) = mpsc::channel();
            let (outcome, observe) = oneshot::channel();
            let device = Coordinator::with_multi_model(
                AdmissionConfig {
                    budget: DualGateBudget {
                        metal_cap_bytes: 1 << 30,
                        policy_cap_bytes: 1 << 30,
                        os_reserve_bytes: 0,
                        max_active_lanes: 1,
                    },
                    max_queued: 1,
                    max_queue_bytes: 1024,
                    max_stall_ms: 1000,
                    native_working_set_bytes: None,
                },
                Duration::from_secs(1),
                || 1 << 30,
                TextOptions {
                    stall_limit: Duration::from_secs(1),
                },
                registry,
                Arc::new(Loader {
                    flight: Mutex::new(Some(Flight {
                        entered: Some(entered),
                        released,
                        outcome: Some(outcome),
                        progress,
                    })),
                }),
            )
            .unwrap()
            .with_memory_pressure_sampler(|| 0);

            let cancel = CancellationToken::new();
            // Keep the admission waiter unpolled until the device observes cancellation itself.
            let pending = device
                .enqueue_model("text".into(), Memory::default(), 20, None, cancel.clone())
                .await
                .unwrap();
            in_step.await.unwrap();
            cancel.cancel();
            release.send(()).unwrap();
            let advanced = tokio::time::timeout(Duration::from_secs(5), observe)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(advanced, continues);
            let Err(error) = pending.wait().await else {
                panic!("cancelled load admitted")
            };
            assert_eq!(error.code, "request_cancelled");
            if !continues {
                let snap = device.control_unload("text".into(), false).await.unwrap();
                assert_eq!(snap.state, "cold");
                assert_eq!(snap.resident_wired_bytes, 0);
            }
        }
    }

    #[tokio::test]
    async fn waiting_for_load_io_backs_off_without_shard_ticks_and_accepts_requests() {
        struct WaitingLoad {
            polls: tokio::sync::mpsc::UnboundedSender<Instant>,
            aborted: Option<oneshot::Sender<()>>,
        }

        impl ModelLoader for Mutex<Option<WaitingLoad>> {
            fn start_load(&self, _: &ModelSpec) -> Result<Box<dyn ShardLoader>> {
                Ok(Box::new(self.lock().unwrap().take().unwrap()))
            }
        }

        impl ShardLoader for WaitingLoad {
            fn advance(&mut self) -> Result<LoadStep> {
                let _ = self.polls.send(Instant::now());
                Ok(LoadStep::WaitingIo(0))
            }

            fn abort(&mut self) {
                self.aborted.take().unwrap().send(()).unwrap();
            }
        }

        let config = crate::config::Config::parse_toml(
            r#"
            [models.text]
            kind = "text"
            path = "/synthetic/text"
        "#,
        )
        .unwrap();
        let (polls, mut observed) = tokio::sync::mpsc::unbounded_channel();
        let (aborted, abort) = oneshot::channel();
        let device = Coordinator::with_multi_model(
            AdmissionConfig {
                budget: DualGateBudget {
                    metal_cap_bytes: 1 << 30,
                    policy_cap_bytes: 1 << 30,
                    os_reserve_bytes: 0,
                    max_active_lanes: 1,
                },
                max_queued: 2,
                max_queue_bytes: 1024,
                max_stall_ms: 1000,
                native_working_set_bytes: None,
            },
            Duration::from_secs(1),
            || 1 << 30,
            TextOptions { stall_limit: Duration::from_secs(1) },
            ModelRegistry::from_config(&config).unwrap(),
            Arc::new(Mutex::new(Some(WaitingLoad { polls, aborted: Some(aborted) }))),
        )
        .unwrap()
        .with_memory_pressure_sampler(|| 0);
        let enqueue = |cancel| device.enqueue_model("text".into(), Memory::default(), 20, None, cancel);
        let wait = Duration::from_secs(5);
        let first = tokio::time::timeout(wait, enqueue(CancellationToken::new())).await.unwrap().unwrap();
        let first_poll = tokio::time::timeout(wait, observed.recv()).await.unwrap().unwrap();

        let cancel = CancellationToken::new();
        let second = tokio::time::timeout(wait, enqueue(cancel.clone())).await.unwrap().unwrap();
        let second_poll = tokio::time::timeout(wait, observed.recv()).await.unwrap().unwrap();
        assert!(second_poll.duration_since(first_poll) >= LOAD_IO_POLL_INTERVAL);
        assert_eq!(device.ticks()[WorkClass::ModelLoadShard as usize], 0);

        drop(first);
        cancel.cancel();
        let Err(error) = second.wait().await else {
            panic!("cancelled load admitted")
        };
        assert_eq!(error.code, "request_cancelled");
        tokio::time::timeout(wait, abort).await.unwrap().unwrap();
        assert_eq!(device.ticks()[WorkClass::ModelLoadShard as usize], 0);
    }

    #[tokio::test]
    async fn refreshing_idle_staged_image_drops_device_and_readmits_resident_weights() {
        struct RecordingLoader(Arc<AtomicUsize>);
        struct RecordingDevice(Memory, Arc<AtomicUsize>);

        impl ModelLoader for RecordingLoader {
            fn start_load(&self, _: &ModelSpec) -> Result<Box<dyn ShardLoader>> {
                unreachable!("multi-model loading supplies a budget")
            }

            fn start_load_with_budget(
                &self, spec: &ModelSpec, budget: &DualGateBudget,
            ) -> Result<Box<dyn ShardLoader>> {
                let memory = if spec.effective_residency_mode(budget) == crate::registry::ResidencyMode::StagedStreaming {
                    Memory::default()
                } else {
                    spec.full_memory()
                };
                Ok(Box::new(RecordingDevice(memory, self.0.clone())))
            }
        }

        impl ShardLoader for RecordingDevice {
            fn advance(&mut self) -> Result<LoadStep> {
                Ok(LoadStep::ReadyImage {
                    device: Box::new(RecordingImage(self.1.clone())),
                    resident_wired: self.0.wired,
                    resident_peak: self.0.peak,
                })
            }
        }

        struct RecordingImage(Arc<AtomicUsize>);

        impl ImageDevice for RecordingImage {
            fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
                self
            }
        }

        impl Drop for RecordingImage {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }

        let directory = tempfile::tempdir().unwrap();
        let weights = directory.path().join("model.safetensors");
        std::fs::File::create(&weights).unwrap().set_len(600 << 20).unwrap();
        let config = crate::config::Config::parse_toml(&format!(
            "[models.moss]\nkind = \"moss-image\"\npath = {:?}\ntransformer = {weights:?}",
            directory.path(),
        )).unwrap();
        let registry = ModelRegistry::from_config(&config).unwrap();
        let capacity = 1 << 30;
        let drops = Arc::new(AtomicUsize::new(0));
        let device = Coordinator::with_multi_model(
            AdmissionConfig {
                budget: DualGateBudget {
                    metal_cap_bytes: capacity, policy_cap_bytes: capacity,
                    os_reserve_bytes: 0, max_active_lanes: 1,
                },
                max_queued: 1, max_queue_bytes: 1024, max_stall_ms: 1000,
                native_working_set_bytes: None,
            },
            Duration::from_secs(1), move || capacity * 2,
            TextOptions { stall_limit: Duration::from_secs(1) },
            registry, Arc::new(RecordingLoader(drops.clone())),
        ).unwrap().with_memory_pressure_sampler(|| 0);
        let admit = || device.admit_model("moss".into(), Memory::default(), 1, None, CancellationToken::new());
        drop(admit().await.unwrap());
        let initial = &device.model_snapshots()[0];
        assert_eq!(initial.resident_wired_bytes, 0);
        assert_eq!(initial.state, "loaded");

        let replacement = directory.path().join("replacement");
        std::fs::File::create(&replacement).unwrap().set_len(64 << 20).unwrap();
        std::fs::rename(replacement, weights).unwrap();
        device.refresh_image_checkpoint("moss".into(), &CancellationToken::new()).await.unwrap();
        assert_eq!(device.model_snapshots()[0].state, "cold");
        assert_eq!(drops.load(Ordering::Relaxed), 1);

        let error = device.validate_model_request("moss".into(), Memory { wired: capacity, peak: capacity }, &CancellationToken::new())
            .await.unwrap_err();
        assert_eq!(error.code, "request_too_large_for_model");
        assert_eq!(device.model_snapshots()[0].load_count, 1);
        let _lease = admit().await.unwrap();
        let refreshed = &device.model_snapshots()[0];
        assert_eq!(refreshed.resident_wired_bytes, 64 << 20);
        assert_eq!(refreshed.load_count, 2);
    }

    #[tokio::test]
    async fn an_upscale_checkpoint_that_changes_before_the_load_recharges_the_queued_request() {
        const GROWN: u64 = 256 << 20;

        #[derive(Default)]
        struct UpscaleLoader {
            refreshes: AtomicUsize,
            loads: AtomicUsize,
        }

        fn resize(weights: &std::path::Path, bytes: u64) {
            std::fs::OpenOptions::new().write(true).open(weights).unwrap().set_len(bytes).unwrap();
        }

        impl ModelLoader for UpscaleLoader {
            fn start_load(&self, _: &ModelSpec) -> Result<Box<dyn ShardLoader>> {
                self.loads.fetch_add(1, Ordering::Relaxed);
                Ok(Box::new(IdleUpscale))
            }

            // The request enters the queue with the checkpoint of the first refresh. The weights
            // change again before the load reads them.
            fn refresh_spec(&self, spec: &mut ModelSpec, _: &DualGateBudget) -> Result<()> {
                if self.refreshes.fetch_add(1, Ordering::Relaxed) == 0 {
                    resize(&spec.path, GROWN);
                }
                Ok(())
            }
        }

        struct IdleUpscale;

        impl ShardLoader for IdleUpscale {
            fn advance(&mut self) -> Result<LoadStep> {
                Ok(LoadStep::ReadyImage { device: Box::new(IdleUpscale), resident_wired: 0, resident_peak: 0 })
            }
        }

        impl ImageDevice for IdleUpscale {
            fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
                self
            }
        }

        // The new model needs 512 MiB at its peak and its lane needs as much again.
        for (capacity, fits) in [(1 << 30, true), ((1 << 30) - 1, false)] {
            let directory = tempfile::tempdir().unwrap();
            let weights = directory.path().join("up.safetensors");
            std::fs::File::create(&weights).unwrap().set_len(64 << 20).unwrap();
            let config = crate::config::Config::parse_toml(&format!(
                "[models.up]\nkind = \"upscale\"\npath = {weights:?}",
            )).unwrap();
            let registry = ModelRegistry::from_config(&config).unwrap();
            let stale = registry.get("up").unwrap().request_lane_memory(Memory::default());
            let loader = Arc::new(UpscaleLoader::default());
            let device = Coordinator::with_multi_model(
                AdmissionConfig {
                    budget: DualGateBudget {
                        metal_cap_bytes: capacity, policy_cap_bytes: capacity,
                        os_reserve_bytes: 0, max_active_lanes: 1,
                    },
                    max_queued: 1, max_queue_bytes: 1024, max_stall_ms: 1000,
                    native_working_set_bytes: None,
                },
                Duration::from_secs(1),
                move || capacity * 2,
                TextOptions { stall_limit: Duration::from_secs(1) },
                registry, loader.clone(),
            ).unwrap().with_memory_pressure_sampler(|| 0);
            resize(&weights, 65 << 20);
            let admitted = device.admit_model("up".into(), stale, 1, None, CancellationToken::new()).await;
            assert_eq!(loader.refreshes.load(Ordering::Relaxed), 2);
            if fits {
                let current = Memory { wired: GROWN, peak: 2 * GROWN };
                assert_ne!(stale, current);
                assert_eq!(admitted.unwrap().memory, current);
            } else {
                assert_eq!(admitted.err().unwrap().code, "request_too_large_for_model");
            }
            assert_eq!(loader.loads.load(Ordering::Relaxed), usize::from(fits));
        }
    }

    #[test]
    fn a_retired_lease_frees_its_reservation_and_keeps_live_headroom_exact() {
        // Two active lanes of 100 bytes each allocated all of it, and 60 bytes remain free.
        let shared = Arc::new(Shared {
            budget: DualGateBudget {
                metal_cap_bytes: 1000,
                policy_cap_bytes: 1000,
                os_reserve_bytes: 10,
                max_active_lanes: 2,
            },
            available: Box::new(|| 60),
            memory_pressure: RwLock::new(Arc::new(|| 0)),
            process_memory: || Some([200, 200]),
            reserved: Mutex::new(Reserved {
                wired: 200,
                peak: 200,
                active_peak: 200,
                lanes: 2,
                baseline_process_memory: Some([0, 0]),
                ..Reserved::default()
            }),
            retired_leases: AtomicUsize::new(0),
            submitted_text_lanes: AtomicIsize::new(0),
            device_failed: AtomicBool::new(false),
            spillable_paused_lanes: AtomicBool::new(false),
            multi_model: false,
            snapshots: RwLock::new(Vec::new()),
            envelopes: RwLock::new(None),
            ticks: Default::default(),
        });
        let memory = Memory {
            wired: 100,
            peak: 100,
        };
        let mut lease = Lease {
            shared: shared.clone(),
            memory,
            active: true,
            retired: false,
            handed_off: false,
            submitted_text: false,
            is_multi: false,
            multi_grant: None,
        };
        assert_eq!(
            shared.reserve(memory, 1, false).unwrap_err().code,
            "lane_limit"
        );
        lease.retire();
        lease.retire();
        {
            let reserved = shared.reserved.lock().unwrap();
            assert_eq!(
                (
                    reserved.wired,
                    reserved.peak,
                    reserved.active_peak,
                    reserved.lanes
                ),
                (100, 100, 200, 1)
            );
        }
        // The ended lane's 100 bytes come back before the new lane runs: 100 + 60 - 10 fit.
        assert_eq!(
            shared
                .reserve(Memory { wired: 151, peak: 151 }, 1, false)
                .unwrap_err()
                .code,
            "memory_pressure"
        );
        assert!(
            shared
                .reserve(Memory { wired: 150, peak: 150 }, 1, false)
                .is_ok()
        );
        drop(lease);
        let reserved = shared.reserved.lock().unwrap();
        assert_eq!(
            (
                reserved.wired,
                reserved.peak,
                reserved.active_peak,
                reserved.lanes
            ),
            (250, 250, 100, 2)
        );
    }

    #[test]
    fn os_gate_counts_only_unspent_and_queued_memory() {
        let shared = Shared {
            budget: DualGateBudget {
                metal_cap_bytes: 500,
                policy_cap_bytes: 500,
                os_reserve_bytes: 10,
                max_active_lanes: 4,
            },
            available: Box::new(|| 100),
            memory_pressure: RwLock::new(Arc::new(|| 0)),
            process_memory: || Some([180, 160]),
            reserved: Mutex::new(Reserved {
                wired: 140,
                peak: 140,
                active_peak: 100,
                lanes: 2,
                baseline_process_memory: Some([100, 100]),
                ..Reserved::default()
            }),
            retired_leases: AtomicUsize::new(0),
            submitted_text_lanes: AtomicIsize::new(0),
            device_failed: AtomicBool::new(false),
            spillable_paused_lanes: AtomicBool::new(false),
            multi_model: false,
            snapshots: RwLock::new(Vec::new()),
            envelopes: RwLock::new(None),
            ticks: Default::default(),
        };
        assert!(shared.reserve(Memory { wired: 10, peak: 10 }, 0, true).is_ok());
        assert_eq!(
            shared
                .reserve(Memory { wired: 1, peak: 1 }, 1, false)
                .unwrap_err()
                .code,
            "memory_pressure"
        );

        // A large process footprint cannot pay for memory reserved by queued leases.
        shared.reserved.lock().unwrap().active_peak = 50;
        assert_eq!(
            shared.reserve(Memory::default(), 1, false).unwrap_err().code,
            "memory_pressure"
        );
    }

    #[test]
    fn coordinator_drop_runs_device_barrier_on_device_thread_before_join_returns() {
        check_text_device_barrier(false);
    }

    #[test]
    fn failed_unload_keeps_text_batch_until_retry_completes() {
        check_text_device_barrier(true);
    }

    fn check_text_device_barrier(fail_first_unload: bool) {
        use vesperforge::governor::{
            LimitBackend, UnloadBarrierSnapshot, WiredDemand, WiredLimitArbiter, WiredSlotId,
        };
        use vesperforge::text::{CohortPrefill, CopyStep, MtpStep, TextError};
        use vesperforge::text_engine::{Facts, Opened, Readout, SessionOpen};

        struct RecordingBackend {
            events: Mutex<Vec<String>>,
            wired: Mutex<u64>,
            cache: Mutex<u64>,
            fail_next_sync: Arc<AtomicBool>,
        }

        impl RecordingBackend {
            fn new(wired: u64, cache: u64, fail_next_sync: Arc<AtomicBool>) -> Self {
                Self {
                    events: Mutex::new(Vec::new()),
                    wired: Mutex::new(wired),
                    cache: Mutex::new(cache),
                    fail_next_sync,
                }
            }
        }

        impl LimitBackend for RecordingBackend {
            fn exchange_wired_limit(&self, requested: u64) -> std::result::Result<u64, String> {
                let mut wired = self.wired.lock().unwrap();
                let prev = *wired;
                *wired = requested;
                self.events.lock().unwrap().push(format!("wired:{requested}"));
                Ok(prev)
            }
            fn exchange_cache_limit(&self, requested: u64) -> std::result::Result<u64, String> {
                let mut cache = self.cache.lock().unwrap();
                let prev = *cache;
                *cache = requested;
                self.events.lock().unwrap().push(format!("cache:{requested}"));
                Ok(prev)
            }
            fn purge_tls_caches(&self) {
                let name = std::thread::current().name().unwrap_or("unnamed").to_owned();
                self.events
                    .lock()
                    .unwrap()
                    .push(format!("purge_tls@{name}"));
            }
            fn sync_all_streams(&self) -> std::result::Result<(), String> {
                let name = std::thread::current().name().unwrap_or("unnamed").to_owned();
                self.events
                    .lock()
                    .unwrap()
                    .push(format!("sync_all@{name}"));
                if self.fail_next_sync.swap(false, Ordering::Relaxed) {
                    return Err("Metal unload fence failed".into());
                }
                Ok(())
            }
            fn clear_cache(&self) -> std::result::Result<(), String> {
                self.events.lock().unwrap().push("clear_cache".into());
                Ok(())
            }
            fn memory_counters(&self) -> Option<UnloadBarrierSnapshot> {
                Some(UnloadBarrierSnapshot::default())
            }
        }

        struct DroppingDevice {
            arbiter: Arc<WiredLimitArbiter<RecordingBackend>>,
            slot: Option<WiredSlotId>,
            drop_thread: Arc<Mutex<Option<String>>>,
            fail_first_unload: bool,
            fail_next_sync: Arc<AtomicBool>,
            inner_live: bool,
            idle_sweeps: Arc<AtomicUsize>,
        }

        impl Drop for DroppingDevice {
            fn drop(&mut self) {
                *self.drop_thread.lock().unwrap() =
                    std::thread::current().name().map(str::to_owned);
                if let Some(slot) = self.slot.take() {
                    let _ = self.arbiter.retire_slot(slot);
                }
            }
        }

        impl Device for DroppingDevice {
            fn defers_prefill(&self) -> bool {
                false
            }
            fn unload(&mut self) -> std::result::Result<(), String> {
                if let Some(slot) = self.slot {
                    self.arbiter.sync_before_unload()?;
                    self.inner_live = false;
                    if std::mem::take(&mut self.fail_first_unload) {
                        self.fail_next_sync.store(true, Ordering::Relaxed);
                    }
                    self.arbiter.complete_unload_barrier(slot)?;
                    self.slot = None;
                }
                Ok(())
            }

            fn open(&mut self, _: usize, _: SessionOpen) -> std::result::Result<Opened, TextError> {
                unreachable!()
            }
            fn close(&mut self, _: usize) {}
            fn retire(&mut self, _: usize) -> bool {
                false
            }
            fn set_context_limit(
                &mut self,
                _: usize,
                _: usize,
            ) -> std::result::Result<(), TextError> {
                Ok(())
            }
            fn facts(&self, _: usize) -> Facts {
                unreachable!()
        }
            fn batch_mtp(&self) -> bool {
                false
            }
            fn prefill(
                &mut self,
                _: usize,
                _: &Readout,
            ) -> std::result::Result<Option<u32>, TextError> {
                unreachable!()
            }
            fn prefill_cohort(
                &mut self,
                _: &[usize],
                _: &[Readout],
            ) -> Vec<std::result::Result<CohortPrefill, TextError>> {
                unreachable!()
            }
            fn decode(&mut self, _: &[(usize, u32)]) -> Vec<std::result::Result<u32, TextError>> {
                unreachable!()
            }
            fn decode_one(
                &mut self,
                _: usize,
                _: u32,
                _: &Readout,
            ) -> std::result::Result<u32, TextError> {
                unreachable!()
            }
            fn mtp_draft(&mut self, _: usize, _: u32) -> std::result::Result<u32, TextError> {
                unreachable!()
            }
            fn mtp_verify(
                &mut self,
                _: &[(usize, u32, u32, usize)],
            ) -> Vec<std::result::Result<MtpStep, TextError>> {
                unreachable!()
            }
            fn mtp_verify_constrained(
                &mut self,
                _: usize,
                _: u32,
                _: u32,
                _: usize,
                _: &mut vesperforge::grammar::Constraint,
            ) -> std::result::Result<MtpStep, TextError> {
                unreachable!()
            }
            fn dflash2_verify_constrained(
                &mut self,
                _: usize,
                _: u32,
                _: usize,
                _: &Readout,
                _: &mut vesperforge::grammar::Constraint,
            ) -> std::result::Result<vesperforge::text::DFlash2Step, TextError> {
                unreachable!()
            }
            fn copy_step(
                &mut self,
                _: usize,
                _: u32,
                _: usize,
            ) -> std::result::Result<CopyStep, TextError> {
                unreachable!()
            }
            fn capture(
                &mut self,
                _: usize,
                _: bool,
            ) -> std::result::Result<Option<[u8; 32]>, TextError> {
                Ok(None)
            }
            fn evict_idle_vision(&mut self, _: Duration) -> u64 {
                assert!(self.inner_live);
                self.idle_sweeps.fetch_add(1, Ordering::Relaxed);
                0
            }
            fn evict(&mut self) -> u64 {
                0
            }
            fn now(&self) -> Duration {
                Duration::ZERO
            }
        }

        const GIB: u64 = 1_u64 << 30;
        let fail_next_sync = Arc::new(AtomicBool::new(false));
        let arbiter = Arc::new(WiredLimitArbiter::with_backend(
            RecordingBackend::new(8 * GIB, 8 * GIB, fail_next_sync.clone()),
            Some(64 * GIB),
            None,
        ));
        let slot = arbiter
            .acquire_slot(WiredDemand {
                resident_wired_bytes: 20 * GIB,
                target_wired_bytes: None,
                cache_limit_bytes: Some(4 * GIB),
            })
            .unwrap();
        let drop_thread = Arc::new(Mutex::new(None));
        let idle_sweeps = Arc::new(AtomicUsize::new(0));
        let device = DroppingDevice {
            arbiter: arbiter.clone(),
            slot: Some(slot),
            drop_thread: drop_thread.clone(),
            fail_first_unload,
            fail_next_sync: fail_next_sync.clone(),
            inner_live: true,
            idle_sweeps: idle_sweeps.clone(),
        };
        if fail_first_unload {
            let config = crate::config::Config::parse_toml(
                "[models.alpha]\npath = \"/example/alpha\"\nkind = \"text\"\n[models.beta]\npath = \"/example/beta\"\nkind = \"text\"\n",
            ).unwrap();
            let available = 64 * GIB;
            let mut engine = AdmissionEngine::new(
                AdmissionConfig {
                    budget: DualGateBudget {
                        metal_cap_bytes: available, policy_cap_bytes: available, os_reserve_bytes: 0,
                        max_active_lanes: 2,
                    },
                    max_queued: 4, max_queue_bytes: 1024, max_stall_ms: 1000,
                    native_working_set_bytes: None,
                },
                ModelRegistry::from_config(&config).unwrap(),
            ).unwrap();
            engine.mark_preloaded("alpha", 20 * GIB, 20 * GIB, 0, 0, 0).unwrap();
            engine.mark_preloaded("beta", GIB, GIB, 0, 0, 0).unwrap();
            engine.sync_vision_bytes("alpha", GIB);
            let other = DroppingDevice {
                arbiter: arbiter.clone(), slot: None, drop_thread: Arc::default(),
                fail_first_unload: false, fail_next_sync, inner_live: true, idle_sweeps: idle_sweeps.clone(),
            };
            let mut batches = BTreeMap::from([
                ("alpha".to_owned(), TextBatch::new(Box::new(device), Duration::from_secs(5))),
                ("beta".to_owned(), TextBatch::new(Box::new(other), Duration::from_secs(5))),
            ]);
            let actions = engine.request_manual_unload("alpha", true, 1, available).unwrap();
            let [Action::EvictL2 { generation, op_id, .. }] = actions.as_slice() else {
                panic!("expected model eviction");
            };
            let error = unload_text_batch(&mut batches, "alpha").unwrap_err();
            assert_eq!(error, "Metal unload fence failed");
            engine.on_evict_failed("alpha", *generation, *op_id, error, 1, available);
            assert!(batches.contains_key("alpha"));
            assert_eq!(arbiter.active_slot_count(), 1);
            assert!(!sweep_idle_text_batches(&mut batches, &mut engine, Duration::from_secs(60)));
            assert_eq!(idle_sweeps.load(Ordering::Relaxed), 1);
            assert_eq!(engine.stats().reserved_model_wired, 22 * GIB);
            assert_eq!(engine.slot("alpha").unwrap().live_vision_bytes, GIB);
            let (_, actions) = engine.enqueue(QueueRequest {
                model_id: "beta".into(), lane_memory: Memory { wired: 16, peak: 16 },
                payload_bytes: 1, enqueued_at_ms: 2,
            }, 2, available).unwrap();
            assert!(actions.iter().any(|action| matches!(action, Action::Admit(grant) if grant.model_id == "beta")));

            let retry = engine.tick(3, available, 0);
            assert!(retry.iter().any(|action| matches!(action, Action::EvictL2 { model_id, .. } if model_id == "alpha")));
            assert!(unload_text_batch(&mut batches, "alpha").unwrap());
            assert!(engine.on_evict_complete("alpha", *generation, *op_id, 3, available).0);
            assert!(!batches.contains_key("alpha"));
            assert_eq!(engine.stats().reserved_model_wired, GIB);
            assert_eq!(arbiter.active_slot_count(), 0);
            return;
        }
        let coord = Coordinator::with_text(
            DualGateBudget {
                metal_cap_bytes: 64 * GIB,
                policy_cap_bytes: 64 * GIB,
                os_reserve_bytes: 0,
                max_active_lanes: 4,
            },
            Duration::from_millis(5),
            || 64 * GIB,
            Memory::default(),
            Memory::default(),
            TextOptions {
                stall_limit: Duration::from_secs(5),
            },
            move || Ok(Box::new(device)),
        )
        .unwrap()
        .with_memory_pressure_sampler(|| 0);

        assert_eq!(arbiter.active_slot_count(), 1);
        drop(coord);
        // Synchronous Coordinator::drop must finish the device thread barrier before returning.
        assert_eq!(drop_thread.lock().unwrap().as_deref(), Some("vf-device"));
        assert_eq!(arbiter.active_slot_count(), 0);
        assert_eq!(arbiter.current_limits(), (None, None));
        arbiter.restore_initial().unwrap();
    }

    #[test]
    fn empty_coordinator_starts_without_os_headroom_and_still_gates_work() {
        const GIB: u64 = 1_u64 << 30;
        let budget = DualGateBudget {
            metal_cap_bytes: 16 * GIB,
            policy_cap_bytes: 16 * GIB,
            os_reserve_bytes: 8 * GIB,
            max_active_lanes: 4,
        };
        let coord = Coordinator::new(budget, Duration::from_millis(5), || 0).unwrap().with_memory_pressure_sampler(|| 0);
        let err = coord
            .lease(Memory { wired: 1, peak: 1 })
            .err()
            .expect("work admission must still enforce OS reserve");
        assert_eq!(err.code, "memory_pressure");
    }

    #[tokio::test]
    async fn waking_waiters_refreshes_snapshots_before_process_actions_finishes() {
        for fail_load in [false, true] {
            struct GatedMultiLoader {
                fail_first: bool,
                first_loading_tx: Mutex<Option<oneshot::Sender<()>>>,
                first_finish: Arc<AtomicBool>,
                second_entered_tx: Mutex<Option<oneshot::Sender<()>>>,
                second_release_rx: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
            }

            struct FirstShardLoader {
                fail: bool,
                loading_tx: Option<oneshot::Sender<()>>,
                finish: Arc<AtomicBool>,
            }

            struct ReadyImageStub;
            impl ImageDevice for ReadyImageStub {
                fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
                    self
                }
            }

            impl ShardLoader for FirstShardLoader {
                fn advance(&mut self) -> Result<LoadStep> {
                    if let Some(tx) = self.loading_tx.take() {
                        let _ = tx.send(());
                    }
                    if !self.finish.load(Ordering::Acquire) {
                        return Ok(LoadStep::Progress(50));
                    }
                    if self.fail {
                        return Err(Fault::new("device_unavailable", "synthetic load failure"));
                    }
                    Ok(LoadStep::ReadyImage {
                        device: Box::new(ReadyImageStub),
                        resident_wired: 32 << 20,
                        resident_peak: 32 << 20,
                    })
                }
            }

            struct ImmediateImageLoader;
            impl ShardLoader for ImmediateImageLoader {
                fn advance(&mut self) -> Result<LoadStep> {
                    Ok(LoadStep::ReadyImage {
                        device: Box::new(ReadyImageStub),
                        resident_wired: 32 << 20,
                        resident_peak: 32 << 20,
                    })
                }
            }

            impl ModelLoader for GatedMultiLoader {
                fn start_load(&self, spec: &ModelSpec) -> Result<Box<dyn ShardLoader>> {
                    if spec.id == "first" {
                        return Ok(Box::new(FirstShardLoader {
                            fail: self.fail_first,
                            loading_tx: self.first_loading_tx.lock().unwrap().take(),
                            finish: self.first_finish.clone(),
                        }));
                    }
                    if let Some(tx) = self.second_entered_tx.lock().unwrap().take() {
                        let _ = tx.send(());
                    }
                    if let Some(rx) = self.second_release_rx.lock().unwrap().take() {
                        let _ = rx.recv();
                    }
                    Ok(Box::new(ImmediateImageLoader))
                }
            }

            let directory = tempfile::tempdir().unwrap();
            let first_weights = directory.path().join("first.safetensors");
            let second_weights = directory.path().join("second.safetensors");
            std::fs::File::create(&first_weights).unwrap().set_len(128 << 20).unwrap();
            std::fs::File::create(&second_weights).unwrap().set_len(128 << 20).unwrap();
            let config = crate::config::Config::parse_toml(&format!(
                "[models.first]\nkind = \"moss-image\"\nresidency_mode = \"resident_dit\"\npath = {:?}\ntransformer = {first_weights:?}\n\
                 [models.second]\nkind = \"moss-image\"\nresidency_mode = \"resident_dit\"\npath = {:?}\ntransformer = {second_weights:?}",
                directory.path(),
                directory.path(),
            ))
            .unwrap();
            let registry = ModelRegistry::from_config(&config).unwrap();
            let first_peak = registry.get("first").unwrap().load_peak_bytes;
            let capacity = first_peak + (first_peak / 2);

            let (first_loading_tx, first_loading_rx) = oneshot::channel();
            let (second_entered_tx, second_entered_rx) = oneshot::channel();
            let (second_release_tx, second_release_rx) = std::sync::mpsc::channel();
            let first_finish = Arc::new(AtomicBool::new(false));
            let loader = Arc::new(GatedMultiLoader {
                fail_first: fail_load,
                first_loading_tx: Mutex::new(Some(first_loading_tx)),
                first_finish: first_finish.clone(),
                second_entered_tx: Mutex::new(Some(second_entered_tx)),
                second_release_rx: Mutex::new(Some(second_release_rx)),
            });

            let device = Coordinator::with_multi_model(
                AdmissionConfig {
                    budget: DualGateBudget {
                        metal_cap_bytes: capacity,
                        policy_cap_bytes: capacity,
                        os_reserve_bytes: 0,
                        max_active_lanes: 2,
                    },
                    max_queued: 4,
                    max_queue_bytes: 1024,
                    max_stall_ms: 1000,
                    native_working_set_bytes: None,
                },
                Duration::from_secs(1),
                move || capacity * 2,
                TextOptions {
                    stall_limit: Duration::from_secs(1),
                },
                registry,
                loader,
            )
            .unwrap()
            .with_memory_pressure_sampler(|| 0);
            // Ensure the release sender drops before `device` so Coordinator::drop
            // cannot deadlock if an assertion panics while the loader is parked.
            let second_release_tx = second_release_tx;

            let first_pending = device
                .enqueue_model("first".into(), Memory::default(), 1, None, CancellationToken::new())
                .await
                .unwrap();
            first_loading_rx.await.unwrap();

            let second_pending = device
                .enqueue_model("second".into(), Memory::default(), 1, None, CancellationToken::new())
                .await
                .unwrap();
            first_finish.store(true, Ordering::Release);

            let first_result = first_pending.wait().await;
            // Coordinator is now blocked in Action::StartLoad("second") inside the same
            // process_actions batch, strictly before its trailing refresh_shared(engine).
            second_entered_rx.await.unwrap();

            let snapshots = device.model_snapshots();
            let first_snap = snapshots.iter().find(|s| s.id == "first").unwrap();
            if fail_load {
                assert!(first_result.is_err());
                assert_eq!(first_snap.state, "failed_transient");
                assert_eq!(first_snap.load_count, 0);
            } else {
                assert!(first_result.is_ok());
                assert_eq!(first_snap.state, "loaded");
                assert_eq!(first_snap.load_count, 1);
            }

            second_release_tx.send(()).unwrap();
            let _second_lease = second_pending.wait().await.unwrap();
        }
    }

    #[tokio::test]
    async fn injected_memory_pressure_sampler_drives_admission_ticks() {
        use std::sync::atomic::AtomicU64;

        struct ImmediateImageLoader;

        impl ModelLoader for ImmediateImageLoader {
            fn start_load(&self, _: &ModelSpec) -> Result<Box<dyn ShardLoader>> {
                Ok(Box::new(ImmediateImageLoader))
            }
        }

        struct ReadyImageStub;
        impl ImageDevice for ReadyImageStub {
            fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
                self
            }
        }

        impl ShardLoader for ImmediateImageLoader {
            fn advance(&mut self) -> Result<LoadStep> {
                Ok(LoadStep::ReadyImage {
                    device: Box::new(ReadyImageStub),
                    resident_wired: 32 << 20,
                    resident_peak: 32 << 20,
                })
            }
        }

        struct OneShotWork {
            done: Option<oneshot::Sender<()>>,
        }

        impl Work for OneShotWork {
            fn class(&self) -> WorkClass {
                WorkClass::ModelLoadShard
            }
            fn runnable(&self) -> bool {
                true
            }
            fn cancelled(&self) -> bool {
                false
            }
            fn advance(&mut self) -> bool {
                if let Some(done) = self.done.take() {
                    let _ = done.send(());
                }
                true
            }
        }

        let directory = tempfile::tempdir().unwrap();
        let weights = directory.path().join("first.safetensors");
        std::fs::File::create(&weights).unwrap().set_len(128 << 20).unwrap();
        let config = crate::config::Config::parse_toml(&format!(
            "[models.first]\nkind = \"moss-image\"\nresidency_mode = \"resident_dit\"\npath = {:?}\ntransformer = {weights:?}",
            directory.path(),
        ))
        .unwrap();
        let registry = ModelRegistry::from_config(&config).unwrap();
        let peak = registry.get("first").unwrap().load_peak_bytes;
        let capacity = peak * 2;
        let pressure = Arc::new(AtomicU64::new(0));
        let samples = Arc::new(AtomicUsize::new(0));
        let sampler_pressure = pressure.clone();
        let sampler_calls = samples.clone();

        let device = Coordinator::with_multi_model(
            AdmissionConfig {
                budget: DualGateBudget {
                    metal_cap_bytes: capacity,
                    policy_cap_bytes: capacity,
                    os_reserve_bytes: 0,
                    max_active_lanes: 2,
                },
                max_queued: 4,
                max_queue_bytes: 1024,
                max_stall_ms: 1000,
                native_working_set_bytes: None,
            },
            Duration::from_secs(1),
            move || capacity * 2,
            TextOptions {
                stall_limit: Duration::from_secs(1),
            },
            registry,
            Arc::new(ImmediateImageLoader),
        )
        .unwrap()
        .with_memory_pressure_sampler(move || {
            sampler_calls.fetch_add(1, Ordering::Relaxed);
            sampler_pressure.load(Ordering::Acquire)
        });

        async fn run_one_tick(device: &Coordinator) {
            let lease = device
                .enqueue_model("first".into(), Memory::default(), 1, None, CancellationToken::new())
                .await
                .unwrap()
                .wait()
                .await
                .unwrap();
            let (done_tx, done_rx) = oneshot::channel();
            device
                .submit_with_lease(lease, move || Box::new(OneShotWork { done: Some(done_tx) }))
                .unwrap();
            done_rx.await.unwrap();
            device.device_barrier().await;
        }

        // Zero injected pressure keeps the resident model loaded.
        run_one_tick(&device).await;
        let after_zero = samples.load(Ordering::Relaxed);
        assert!(after_zero >= 1);
        let snap = device.model_snapshots().into_iter().find(|s| s.id == "first").unwrap();
        assert_eq!(snap.state, "loaded");
        assert_eq!(snap.load_count, 1);

        // Warning level 2 runs through the injected sampler without evicting the model.
        pressure.store(2, Ordering::Release);
        run_one_tick(&device).await;
        let after_warn = samples.load(Ordering::Relaxed);
        assert!(after_warn > after_zero);
        let snap = device.model_snapshots().into_iter().find(|s| s.id == "first").unwrap();
        assert_eq!(snap.state, "loaded");

        // Critical level 4 triggers passive eviction of the idle resident model.
        pressure.store(4, Ordering::Release);
        run_one_tick(&device).await;
        let after_crit = samples.load(Ordering::Relaxed);
        assert!(after_crit > after_warn);
        let snap = device.model_snapshots().into_iter().find(|s| s.id == "first").unwrap();
        assert_eq!(snap.state, "cold");
        assert_eq!(snap.resident_wired_bytes, 0);
    }

    #[test]
    fn pressure_suspend_wait_thresholds_separate_cross_and_same_model() {
        assert_eq!(CROSS_MODEL_PRESSURE_SUSPEND_WAIT_MS, 50);
        assert_eq!(SAME_MODEL_PRESSURE_SUSPEND_WAIT_MS, 500);
        assert!(SAME_MODEL_PRESSURE_SUSPEND_WAIT_MS > CROSS_MODEL_PRESSURE_SUSPEND_WAIT_MS);
    }
}
