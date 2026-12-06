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
}

struct Entry {
    work: Box<dyn Work>,
    admitted: Instant,
    _lease: Lease,
}

#[derive(Default)]
struct Reserved {
    resident: Memory,
    wired: u64,
    peak: u64,
    lanes: usize,
}

struct Shared {
    budget: DualGateBudget,
    available: Box<dyn Fn() -> u64 + Send + Sync>,
    reserved: Mutex<Reserved>,
    device_failed: AtomicBool,
    pub ticks: [AtomicUsize; 3],
}

impl Shared {
    /// Reserve `memory` on top of the current reservations and `lanes` more lanes.
    fn reserve(&self, memory: Memory, lanes: usize) -> Result<()> {
        let mut reserved = self.reserved.lock().unwrap();
        if reserved.lanes + lanes > self.budget.max_active_lanes {
            return Err(Fault::new("lane_limit", "All execution lanes are occupied"));
        }
        let wired = reserved.wired.checked_add(memory.wired).ok_or_else(memory_fault)?;
        let peak = reserved.peak.checked_add(memory.peak).ok_or_else(memory_fault)?;
        // Other reservations may not have faulted in yet. Counting all of them
        // against live OS headroom is conservative across allocation fences.
        self.budget
            .check_admission(
                reserved.resident.wired.checked_add(wired).ok_or_else(memory_fault)?,
                reserved.resident.peak.checked_add(peak).ok_or_else(memory_fault)?,
                peak,
                (self.available)(),
            )
            .map_err(|_| memory_fault())?;
        reserved.wired = wired;
        reserved.peak = peak;
        reserved.lanes += lanes;
        Ok(())
    }
}

/// The memory and the lane slot that one admitted request holds.
pub(crate) struct Lease {
    shared: Arc<Shared>,
    memory: Memory,
}

impl Lease {
    /// Reserve `more` for a lane that grows.
    pub(crate) fn grow(&mut self, more: Memory) -> Result<()> {
        self.shared.reserve(more, 0)?;
        self.memory.wired += more.wired;
        self.memory.peak += more.peak;
        Ok(())
    }

    /// Deduct streamable resident bytes freed by an eviction from the shared baseline.
    pub(crate) fn release_resident(&mut self, bytes: u64) {
        let mut reserved = self.shared.reserved.lock().unwrap();
        reserved.resident.wired = reserved.resident.wired.saturating_sub(bytes);
        reserved.resident.peak = reserved.resident.peak.saturating_sub(bytes);
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut reserved = self.shared.reserved.lock().unwrap();
        reserved.wired -= self.memory.wired;
        reserved.peak -= self.memory.peak;
        reserved.lanes -= 1;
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
        Self::start(budget, max_wait, available, Memory::default(), || Ok(None))
    }

    /// Load the text model on the thread that runs requests. `startup` returns the device
    /// that every text lane shares, and `resident` is the memory it holds.
    pub fn with_text(
        budget: DualGateBudget,
        max_wait: Duration,
        available: impl Fn() -> u64 + Send + Sync + 'static,
        resident: Memory,
        options: TextOptions,
        startup: impl FnOnce() -> Result<Box<dyn Device>> + Send + 'static,
    ) -> std::io::Result<Self> {
        Self::start(budget, max_wait, available, resident, move || {
            startup().map(|device| Some(TextBatch::new(device, options.stall_limit)))
        })
    }

    fn start(
        budget: DualGateBudget,
        max_wait: Duration,
        available: impl Fn() -> u64 + Send + Sync + 'static,
        resident: Memory,
        startup: impl FnOnce() -> Result<Option<TextBatch>> + Send + 'static,
    ) -> std::io::Result<Self> {
        budget
            .check_admission(resident.wired, resident.peak, resident.peak, available())
            .map_err(|_| {
                std::io::Error::other("The resident model exceeds current memory headroom")
            })?;
        let shared = Arc::new(Shared {
            budget,
            available: Box::new(available),
            reserved: Mutex::new(Reserved { resident, ..Reserved::default() }),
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
                        Ok(text) if started.send(Ok(())).is_ok() => run(rx, &health, max_wait, text),
                        Ok(_) => {}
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
        self.shared.reserve(memory, 1)?;
        Ok(Lease { shared: self.shared.clone(), memory })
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
            _lease: lease,
        }),
        Submission::Text(lane, lease) => match text {
            Some(batch) => batch.join(*lane, lease),
            None => lane.reject(Fault::new("device_unavailable", "No text model is loaded")),
        },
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
                if !entry.work.advance() {
                    entry.admitted = Instant::now();
                    entries.push(entry);
                }
            }
            Some((_, None)) => {
                let batch = text.as_mut().expect("runnable text batch");
                shared.ticks[batch.class() as usize].fetch_add(1, Ordering::Relaxed);
                batch.tick();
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
