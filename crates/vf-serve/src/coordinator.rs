use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use crate::backend::{Fault, Memory, Result};
use crate::governor::{DualGateBudget, WorkClass};
use tokio_util::sync::CancellationToken;

pub(crate) trait Work {
    fn class(&self) -> WorkClass;
    fn runnable(&self) -> bool;
    fn cancelled(&self) -> bool;
    /// Returns true when the lease can be released.
    fn advance(&mut self) -> bool;
}

type Factory = Box<dyn FnOnce() -> Box<dyn Work> + Send>;
struct Entry {
    work: Box<dyn Work>,
    admitted: Instant,
    _lease: Lease,
}

#[derive(Default)]
struct Reserved {
    wired: u64,
    peak: u64,
    lanes: usize,
}

struct Shared {
    budget: DualGateBudget,
    resident: Memory,
    available: Box<dyn Fn() -> u64 + Send + Sync>,
    reserved: Mutex<Reserved>,
    device_failed: AtomicBool,
    pub ticks: [AtomicUsize; 3],
}

struct Lease {
    shared: Arc<Shared>,
    memory: Memory,
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut reserved = self.shared.reserved.lock().unwrap();
        reserved.wired -= self.memory.wired;
        reserved.peak -= self.memory.peak;
        reserved.lanes -= 1;
    }
}

pub struct Coordinator {
    shared: Arc<Shared>,
    tx: mpsc::Sender<(Factory, Lease)>,
}

impl Coordinator {
    pub fn new(
        budget: DualGateBudget,
        max_wait: Duration,
        available: impl Fn() -> u64 + Send + Sync + 'static,
    ) -> std::io::Result<Self> {
        Self::with_device(budget, max_wait, available, Memory::default(), || Ok(()))
    }

    /// Load and reserve long-lived device state on the same thread that runs requests.
    pub fn with_device(
        budget: DualGateBudget,
        max_wait: Duration,
        available: impl Fn() -> u64 + Send + Sync + 'static,
        resident: Memory,
        startup: impl FnOnce() -> Result<()> + Send + 'static,
    ) -> std::io::Result<Self> {
        budget
            .check_admission(resident.wired, resident.peak, resident.peak, available())
            .map_err(|_| {
                std::io::Error::other("The resident model exceeds current memory headroom")
            })?;
        let shared = Arc::new(Shared {
            budget,
            resident,
            available: Box::new(available),
            reserved: Mutex::new(Reserved::default()),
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
                        Ok(()) if started.send(Ok(())).is_ok() => run(rx, &health, max_wait),
                        Ok(()) => {}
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

    pub(crate) fn submit(
        &self,
        memory: Memory,
        factory: impl FnOnce() -> Box<dyn Work> + Send + 'static,
    ) -> Result<()> {
        let lease = {
            let mut reserved = self.shared.reserved.lock().unwrap();
            let budget = self.shared.budget;
            if reserved.lanes >= budget.max_active_lanes {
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
            // Other reservations may not have faulted in yet. Counting all of them
            // against live OS headroom is conservative across allocation fences.
            budget
                .check_admission(
                    self.shared
                        .resident
                        .wired
                        .checked_add(wired)
                        .ok_or_else(memory_fault)?,
                    self.shared
                        .resident
                        .peak
                        .checked_add(peak)
                        .ok_or_else(memory_fault)?,
                    peak,
                    (self.shared.available)(),
                )
                .map_err(|_| memory_fault())?;
            reserved.wired = wired;
            reserved.peak = peak;
            reserved.lanes += 1;
            Lease {
                shared: self.shared.clone(),
                memory,
            }
        };
        self.tx.send((Box::new(factory), lease)).map_err(|_| {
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

fn run(rx: mpsc::Receiver<(Factory, Lease)>, shared: &Shared, max_wait: Duration) {
    let mut entries: Vec<Entry> = Vec::new();
    let mut closed = false;
    loop {
        loop {
            match rx.try_recv() {
                Ok((factory, lease)) => entries.push(Entry {
                    work: factory(),
                    admitted: Instant::now(),
                    _lease: lease,
                }),
                Err(mpsc::TryRecvError::Disconnected) => {
                    closed = true;
                    break;
                }
                Err(mpsc::TryRecvError::Empty) => break,
            }
        }
        if closed && entries.is_empty() {
            return;
        }
        let now = Instant::now();
        let next = entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| entry.work.runnable())
            .min_by_key(|(_, entry)| {
                let overdue = now.duration_since(entry.admitted) >= max_wait;
                (
                    if entry.work.cancelled() {
                        0
                    } else if overdue {
                        1
                    } else {
                        2 + entry.work.class() as u8
                    },
                    entry.admitted,
                )
            })
            .map(|(i, _)| i);
        if let Some(i) = next {
            let mut entry = entries.remove(i);
            shared.ticks[entry.work.class() as usize].fetch_add(1, Ordering::Relaxed);
            if !entry.work.advance() {
                entry.admitted = Instant::now();
                entries.push(entry);
            }
        } else if closed {
            return;
        } else {
            let message = if entries.is_empty() {
                rx.recv().map_err(|_| mpsc::RecvTimeoutError::Disconnected)
            } else {
                rx.recv_timeout(Duration::from_millis(2))
            };
            match message {
                Ok((factory, lease)) => entries.push(Entry {
                    work: factory(),
                    admitted: Instant::now(),
                    _lease: lease,
                }),
                Err(mpsc::RecvTimeoutError::Disconnected) => closed = true,
                Err(mpsc::RecvTimeoutError::Timeout) => {}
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
