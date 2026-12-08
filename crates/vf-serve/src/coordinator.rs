use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use crate::backend::{Fault, Memory, Result};
use crate::governor::{DualGateBudget, WorkClass};
use crate::text_api::{TextBatch, TextLane};
use tokio_util::sync::CancellationToken;
use vesperforge::text_engine::Device;

pub(crate) trait Work {
    fn class(&self) -> WorkClass;
    fn runnable(&self) -> bool;
    fn cancelled(&self) -> bool;
    /// Returns true when the lease can be released.
    fn advance(&mut self) -> bool;
}

type Factory = Box<dyn FnOnce() -> Box<dyn Work> + Send>;

enum Submission {
    Work(Factory, Lease),
    Text(Box<TextLane>, Lease),
    DrainRetired(tokio::sync::oneshot::Sender<()>),
}

struct Entry {
    work: Box<dyn Work>,
    admitted: Instant,
    lease: Lease,
}

#[derive(Default)]
struct Reserved {
    resident: Memory,
    host_cache_allocated: u64,
    wired: u64,
    peak: u64,
    active_peak: u64,
    baseline_process_memory: Option<[u64; 2]>,
    lanes: usize,
}

struct Shared {
    budget: DualGateBudget,
    available: Box<dyn Fn() -> u64 + Send + Sync>,
    process_memory: fn() -> Option<[u64; 2]>,
    reserved: Mutex<Reserved>,
    retired_leases: AtomicUsize,
    device_failed: AtomicBool,
    pub ticks: [AtomicUsize; 3],
}

impl Shared {
    /// Reserve `memory` on top of the current reservations and `lanes` more lanes.
    fn reserve(&self, memory: Memory, lanes: usize, active: bool) -> Result<()> {
        let mut reserved = self.reserved.lock().unwrap();
        if reserved.lanes + lanes > self.budget.max_active_lanes {
            return Err(Fault::new("lane_limit", "All execution lanes are occupied"));
        }
        let wired = reserved.wired.checked_add(memory.wired).ok_or_else(memory_fault)?;
        let peak = reserved.peak.checked_add(memory.peak).ok_or_else(memory_fault)?;
        // Live OS headroom already reflects active device allocations charged to this
        // process. Keep queued leases and the unspent part of active leases pending.
        let materialized = reserved.baseline_process_memory
            .filter(|_| reserved.active_peak > 0)
            .and_then(|baseline| (self.process_memory)().map(|now| (baseline, now)))
            .map_or(0, |([footprint, active], [now_footprint, now_active])| {
                now_footprint.saturating_sub(footprint).min(now_active.saturating_sub(active))
            })
            .min(reserved.active_peak);
        let pending_cache = reserved.resident.peak.saturating_sub(reserved.resident.wired)
            .saturating_sub(reserved.host_cache_allocated);
        self.budget
            .check_admission(
                reserved.resident.wired.checked_add(wired).ok_or_else(memory_fault)?,
                reserved.resident.peak.checked_add(peak).ok_or_else(memory_fault)?,
                // Retired leases count in `materialized` and no longer in `peak`.
                peak.saturating_sub(materialized).checked_add(pending_cache).ok_or_else(memory_fault)?,
                (self.available)(),
            )
            .map_err(|_| memory_fault())?;
        reserved.wired = wired;
        reserved.peak = peak;
        if active {
            reserved.active_peak += memory.peak;
        }
        reserved.lanes += lanes;
        Ok(())
    }

    fn set_resident(&self, bytes: u64) {
        let mut reserved = self.reserved.lock().unwrap();
        let host_cache = reserved.resident.peak.saturating_sub(reserved.resident.wired);
        reserved.resident = Memory { wired: bytes, peak: bytes.saturating_add(host_cache) };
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
}

/// The memory and the lane slot that one admitted request holds.
pub(crate) struct Lease {
    shared: Arc<Shared>,
    memory: Memory,
    active: bool,
    /// The lane ended and gave back its reservation. The device still keeps its state.
    retired: bool,
}

impl Lease {
    /// Mark a lease as eligible to use process memory once work starts.
    pub(crate) fn activate(&mut self) {
        debug_assert!(!self.active);
        let mut reserved = self.shared.reserved.lock().unwrap();
        if reserved.active_peak == 0 {
            reserved.baseline_process_memory = (self.shared.process_memory)();
        }
        reserved.active_peak += self.memory.peak;
        self.active = true;
    }

    /// Give back the reservation of a lane whose device state waits for its release. The device
    /// frees that state before it runs new work, so new requests can reserve the memory now.
    /// The lease still counts as active, because live headroom lacks the memory until then.
    pub(crate) fn retire(&mut self) {
        if !std::mem::replace(&mut self.retired, true) {
            let mut reserved = self.shared.reserved.lock().unwrap();
            self.shared.retired_leases.fetch_add(1, Ordering::Release);
            self.release_reservation(&mut reserved);
        }
    }

    fn release_reservation(&self, reserved: &mut Reserved) {
        reserved.wired -= self.memory.wired;
        reserved.peak -= self.memory.peak;
        reserved.lanes -= 1;
    }

    /// Reserve `more` for a lane that grows.
    pub(crate) fn grow(&mut self, more: Memory) -> Result<()> {
        self.shared.reserve(more, 0, self.active)?;
        self.memory.wired += more.wired;
        self.memory.peak += more.peak;
        Ok(())
    }

    pub(crate) fn update_host_cache_memory(&self, memory: Option<(u64, u64)>) -> bool {
        memory.is_some_and(|memory| self.shared.set_host_cache_memory(memory))
    }

    /// Deduct streamable resident bytes freed by an eviction from the shared baseline.
    pub(crate) fn release_resident(&self, bytes: u64) {
        self.shared.release_resident(bytes);
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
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
pub struct TextOptions {
    /// A lane whose client reads no event for this long is cancelled.
    pub stall_limit: Duration,
}

pub struct Coordinator {
    shared: Arc<Shared>,
    tx: mpsc::Sender<Submission>,
}

impl Coordinator {
    /// A coordinator without a text model.
    pub fn new(
        budget: DualGateBudget,
        max_wait: Duration,
        available: impl Fn() -> u64 + Send + Sync + 'static,
    ) -> std::io::Result<Self> {
        Self::start(budget, max_wait, available, Memory::default(), Memory::default(), || Ok(None))
    }

    /// Load the text model on the thread that runs requests. `startup` returns the device
    /// that every text lane shares. `min_resident` is the pre-load lower bound after
    /// subtracting tables that may stream from disk: startup rejects before loading weights
    /// if even that lower bound exceeds current headroom, then reconciles against the exact
    /// resident footprint after the loader finishes.
    pub fn with_text(
        budget: DualGateBudget,
        max_wait: Duration,
        available: impl Fn() -> u64 + Send + Sync + 'static,
        resident: Memory,
        min_resident: Memory,
        options: TextOptions,
        startup: impl FnOnce() -> Result<Box<dyn Device>> + Send + 'static,
    ) -> std::io::Result<Self> {
        Self::start(budget, max_wait, available, resident, min_resident, move || {
            startup().map(|device| Some(TextBatch::new(device, options.stall_limit)))
        })
    }

    fn start(
        budget: DualGateBudget,
        max_wait: Duration,
        available: impl Fn() -> u64 + Send + Sync + 'static,
        resident: Memory,
        min_resident: Memory,
        startup: impl FnOnce() -> Result<Option<TextBatch>> + Send + 'static,
    ) -> std::io::Result<Self> {
        let lower = Memory {
            wired: min_resident.wired.min(resident.wired),
            peak: min_resident.peak.min(resident.peak),
        };
        if lower.wired > 0 || lower.peak > 0 {
            budget
                .check_admission(lower.wired, lower.peak, lower.peak, available())
                .map_err(|_| {
                    std::io::Error::other("The resident model exceeds current memory headroom")
                })?;
        }
        let shared = Arc::new(Shared {
            budget,
            available: Box::new(available),
            process_memory: vesperforge::bench_memory::live_process_memory,
            reserved: Mutex::new(Reserved { resident, ..Reserved::default() }),
            retired_leases: AtomicUsize::new(0),
            device_failed: AtomicBool::new(false),
            ticks: Default::default(),
        });
        let (tx, rx) = mpsc::channel();
        let health = shared.clone();
        let (started, ready) = mpsc::sync_channel(1);
        std::thread::Builder::new()
            .name("vf-device".into())
            .spawn(move || {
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
                            if let Some(memory) = text.as_ref().and_then(TextBatch::host_cache_memory) {
                                health.set_host_cache_memory(memory);
                            }
                            let admission = {
                                let state = health.reserved.lock().unwrap();
                                let pending_cache = state
                                    .resident
                                    .peak
                                    .saturating_sub(state.resident.wired)
                                    .saturating_sub(state.host_cache_allocated);
                                budget.check_admission(
                                    state.resident.wired, state.resident.peak, pending_cache, (health.available)(),
                                ).map_err(|_| memory_fault())
                            };
                            let ready = admission.is_ok();
                            if started.send(admission.map(|_| ())).is_ok() && ready {
                                run(rx, &health, max_wait, text);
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
        ready
            .recv()
            .map_err(|_| std::io::Error::other("Device startup stopped"))?
            .map_err(|fault| std::io::Error::other(fault.message))?;
        Ok(Self { shared, tx })
    }

    pub fn active_lanes(&self) -> usize {
        self.shared.reserved.lock().unwrap().lanes
    }

    pub fn ready(&self) -> bool {
        !self.shared.device_failed.load(Ordering::Acquire)
    }

    pub fn ticks(&self) -> [usize; 3] {
        self.shared
            .ticks
            .each_ref()
            .map(|counter| counter.load(Ordering::Relaxed))
    }

    fn lease(&self, memory: Memory) -> Result<Lease> {
        self.shared.reserve(memory, 1, false)?;
        Ok(Lease { shared: self.shared.clone(), memory, active: false, retired: false })
    }

    pub(crate) fn submit(
        &self,
        memory: Memory,
        factory: impl FnOnce() -> Box<dyn Work> + Send + 'static,
    ) -> Result<()> {
        let lease = self.lease(memory)?;
        self.send(Submission::Work(Box::new(factory), lease))
    }

    /// Reserve a text lane slot and initial memory budget before reading any snapshot bytes.
    pub(crate) fn reserve_text(&self, memory: Memory) -> Result<Lease> {
        self.lease(memory)
    }

    pub(crate) fn enqueue_text(&self, lease: Lease, lane: TextLane) -> Result<()> {
        self.send(Submission::Text(Box::new(lane), lease))
    }

    /// Release retired device state before loading a snapshot when retired lanes exist.
    pub async fn drain_retired(&self) -> Result<()> {
        if self.shared.retired_leases.load(Ordering::Acquire) == 0 {
            return Ok(());
        }
        let (tx, rx) = tokio::sync::oneshot::channel();
        self.send(Submission::DrainRetired(tx))?;
        rx.await.map_err(|_| {
            Fault::new(
                "device_unavailable",
                "The device coordinator is unavailable",
            )
        })
    }

    fn send(&self, submission: Submission) -> Result<()> {
        self.tx.send(submission).map_err(|_| {
            Fault::new(
                "device_unavailable",
                "The device coordinator is unavailable",
            )
        })
    }
}

fn memory_fault() -> Fault {
    Fault::new(
        "memory_pressure",
        "The request exceeds current device or host memory headroom",
    )
}

/// Image work runs one entry per step. All text lanes share one entry, the text batch, whose
/// step is one scheduler tick. Cancelled work goes first, then work that waited past
/// `max_wait`, then the lower work class.
fn run(
    rx: mpsc::Receiver<Submission>,
    shared: &Shared,
    max_wait: Duration,
    mut text: Option<TextBatch>,
) {
    let mut entries: Vec<Entry> = Vec::new();
    let mut text_since = Instant::now();
    let mut closed = false;
    let accept = |submission, entries: &mut Vec<Entry>, text: &mut Option<TextBatch>| match submission {
        Submission::Work(factory, lease) => entries.push(Entry {
            work: factory(),
            admitted: Instant::now(),
            lease,
        }),
        Submission::Text(lane, lease) => match text {
            Some(batch) => batch.join(*lane, lease),
            None => lane.reject(Fault::new("device_unavailable", "No text model is loaded")),
        },
        Submission::DrainRetired(done) => {
            if let Some(batch) = text {
                batch.release_retired("admission");
            }
            let _ = done.send(());
        }
    };
    loop {
        loop {
            match rx.try_recv() {
                Ok(submission) => accept(submission, &mut entries, &mut text),
                Err(mpsc::TryRecvError::Disconnected) => {
                    closed = true;
                    break;
                }
                Err(mpsc::TryRecvError::Empty) => break,
            }
        }
        let text_idle = text.as_ref().is_none_or(TextBatch::idle);
        if closed && entries.is_empty() && text_idle {
            return;
        }
        let now = Instant::now();
        let rank = |cancelled: bool, class: WorkClass, admitted: Instant| {
            let overdue = now.duration_since(admitted) >= max_wait;
            (if cancelled { 0 } else if overdue { 1 } else { 2 + class as u8 }, admitted)
        };
        let next = entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| entry.work.runnable())
            .map(|(i, entry)| (rank(entry.work.cancelled(), entry.work.class(), entry.admitted), Some(i)))
            .chain(
                text.as_ref()
                    .filter(|batch| batch.runnable())
                    .map(|batch| (rank(batch.cancelled(), batch.class(), text_since), None)),
            )
            .min_by_key(|(rank, _)| *rank);
        match next {
            Some((_, Some(i))) => {
                let mut entry = entries.remove(i);
                shared.ticks[entry.work.class() as usize].fetch_add(1, Ordering::Relaxed);
                if let Some(batch) = &mut text {
                    batch.release_retired("work");
                }
                if !entry.lease.active {
                    entry.lease.activate();
                }
                if !entry.work.advance() {
                    entry.admitted = Instant::now();
                    entries.push(entry);
                }
            }
            Some((_, None)) => {
                let batch = text.as_mut().expect("runnable text batch");
                shared.ticks[batch.class() as usize].fetch_add(1, Ordering::Relaxed);
                batch.tick(|bytes| shared.release_resident(bytes));
                if let Some(memory) = batch.host_cache_memory() {
                    shared.set_host_cache_memory(memory);
                }
                text_since = Instant::now();
            }
            None if closed => return,
            None => {
                let message = if entries.is_empty() && text_idle {
                    rx.recv().map_err(|_| mpsc::RecvTimeoutError::Disconnected)
                } else {
                    rx.recv_timeout(Duration::from_millis(2))
                };
                match message {
                    Ok(submission) => accept(submission, &mut entries, &mut text),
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
    use super::*;

    #[test]
    fn a_retired_lease_frees_its_reservation_and_keeps_live_headroom_exact() {
        // Two active lanes of 100 bytes each allocated all of it, and 60 bytes remain free.
        let shared = Arc::new(Shared {
            budget: DualGateBudget {
                metal_cap_bytes: 1000, policy_cap_bytes: 1000,
                os_reserve_bytes: 10, max_active_lanes: 2,
            },
            available: Box::new(|| 60),
            process_memory: || Some([200, 200]),
            reserved: Mutex::new(Reserved {
                wired: 200, peak: 200, active_peak: 200, lanes: 2,
                baseline_process_memory: Some([0, 0]),
                ..Reserved::default()
            }),
            retired_leases: AtomicUsize::new(0),
            device_failed: AtomicBool::new(false),
            ticks: Default::default(),
        });
        let memory = Memory { wired: 100, peak: 100 };
        let mut lease = Lease { shared: shared.clone(), memory, active: true, retired: false };
        assert_eq!(shared.reserve(memory, 1, false).unwrap_err().code, "lane_limit");
        lease.retire();
        lease.retire();
        {
            let reserved = shared.reserved.lock().unwrap();
            assert_eq!((reserved.wired, reserved.peak, reserved.active_peak, reserved.lanes), (100, 100, 200, 1));
        }
        // The ended lane's 100 bytes come back before the new lane runs: 100 + 60 - 10 fit.
        assert_eq!(shared.reserve(Memory { wired: 151, peak: 151 }, 1, false).unwrap_err().code, "memory_pressure");
        assert!(shared.reserve(Memory { wired: 150, peak: 150 }, 1, false).is_ok());
        drop(lease);
        let reserved = shared.reserved.lock().unwrap();
        assert_eq!((reserved.wired, reserved.peak, reserved.active_peak, reserved.lanes), (250, 250, 100, 2));
    }

    #[test]
    fn os_gate_counts_only_unspent_and_queued_memory() {
        let shared = Shared {
            budget: DualGateBudget {
                metal_cap_bytes: 500, policy_cap_bytes: 500,
                os_reserve_bytes: 10, max_active_lanes: 4,
            },
            available: Box::new(|| 100),
            process_memory: || Some([180, 160]),
            reserved: Mutex::new(Reserved {
                wired: 140, peak: 140, active_peak: 100, lanes: 2,
                baseline_process_memory: Some([100, 100]),
                ..Reserved::default()
            }),
            retired_leases: AtomicUsize::new(0),
            device_failed: AtomicBool::new(false),
            ticks: Default::default(),
        };
        assert!(shared.reserve(Memory { wired: 10, peak: 10 }, 0, true).is_ok());
        assert_eq!(shared.reserve(Memory { wired: 1, peak: 1 }, 1, false).unwrap_err().code,
            "memory_pressure");

        // A large process footprint cannot pay for memory reserved by queued leases.
        shared.reserved.lock().unwrap().active_peak = 50;
        assert_eq!(shared.reserve(Memory::default(), 1, false).unwrap_err().code,
            "memory_pressure");
    }
}
