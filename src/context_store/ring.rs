use super::crypto::EphemeralColdPolicy;
use super::key::RecordId;
use super::segment::{
    ContextStore, EphemeralStore, EphemeralTarget, MAX_BATCH_RECORDS, PAGE_BYTES, WriteRecord,
    capture_ephemeral, padded, valid_layout,
};
use std::cell::UnsafeCell;
use std::collections::VecDeque;
use std::io;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError, TryLockError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

pub const RING_BYTES: u64 = 512 * 1024 * 1024;
const BATCH_BYTES: usize = 4 * 1024 * 1024;
// Bound the wait for a 4 MiB batch under light or mixed-session traffic.
const COALESCE: Duration = Duration::from_millis(2);

#[repr(C, align(16384))]
struct Slot {
    _data: UnsafeCell<[u8; PAGE_BYTES]>,
}

struct Arena(Box<[Slot]>);

// SAFETY: the queue mutex assigns disjoint page ranges to producers and
// retains every reader's range until the writer has finished consuming it.
unsafe impl Sync for Arena {}

impl Arena {
    fn new(bytes: usize) -> Self {
        // SAFETY: a Slot contains only bytes and has a valid zero representation.
        Self(unsafe { Box::<[Slot]>::new_zeroed_slice(bytes / PAGE_BYTES).assume_init() })
    }

    fn bytes(&self) -> u64 {
        self.0.len() as u64 * PAGE_BYTES as u64
    }

    // SAFETY: the caller owns this reservation exclusively.
    unsafe fn publish(&self, start: usize, bytes: &[u8]) {
        let ptr = unsafe { self.0.as_ptr().cast::<u8>().add(start).cast_mut() };
        // SAFETY: the reserved ranges are contiguous, disjoint from bytes, and
        // include the entire final page.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len());
            std::ptr::write_bytes(ptr.add(bytes.len()), 0, padded(bytes.len()) - bytes.len());
        }
    }

    // SAFETY: the reservation is committed and the consumer has not freed it.
    unsafe fn read(&self, start: usize, len: usize) -> &[u8] {
        let ptr = unsafe { self.0.as_ptr().cast::<u8>().add(start).cast_mut() };
        // SAFETY: only this consumer may release the range for reuse.
        unsafe { std::slice::from_raw_parts(ptr, len) }
    }

    // SAFETY: the caller still owns this reservation and all reads have ended.
    unsafe fn clear(&self, start: usize, len: usize) {
        let ptr = unsafe { self.0.as_ptr().cast::<u8>().add(start).cast_mut() };
        // SAFETY: the reservation is contiguous and exclusively held.
        unsafe { std::ptr::write_bytes(ptr, 0, len) };
    }
}

#[derive(Clone)]
enum Target {
    Persistent,
    Ephemeral(EphemeralTarget),
}

impl Target {
    fn same_as(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Persistent, Self::Persistent) => true,
            (Self::Ephemeral(a), Self::Ephemeral(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }
}

struct Pending {
    id: RecordId,
    target: Target,
    start: u64,
    reserved: u64,
    len: usize,
    cell_count: usize,
    ticket: CaptureTicket,
    /// Records this one must not outlive. It is dropped when any of them failed.
    requires: Vec<CaptureTicket>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum CaptureStatus {
    Ready,
    Pending,
    Durable,
    Failed,
}

/// Allocate when preparing a capture, before entering the GPU fence.
#[derive(Clone, Debug, Default)]
pub struct CaptureTicket(Arc<AtomicU8>);

impl CaptureTicket {
    pub fn status(&self) -> CaptureStatus {
        match self.0.load(Ordering::Acquire) {
            0 => CaptureStatus::Ready,
            1 => CaptureStatus::Pending,
            2 => CaptureStatus::Durable,
            _ => CaptureStatus::Failed,
        }
    }

    pub fn durable(&self) -> bool {
        self.status() == CaptureStatus::Durable
    }

    /// A ticket for a record that was stored when it was captured.
    pub(crate) fn stored() -> Self {
        Self(Arc::new(AtomicU8::new(2)))
    }
}

#[derive(Debug)]
pub enum Enqueue {
    Queued,
    SkippedRingFull,
    SkippedBusy,
    SkippedMemoryOnly,
    InvalidSize,
    TicketUsed,
    Closed,
}

#[derive(Default)]
struct Queue {
    pending: VecDeque<Pending>,
    cursor: u64,
    closed: bool,
}

struct Shared {
    arena: Arena,
    queue: Mutex<Queue>,
    ready: Condvar,
    /// Signaled under the queue lock when the writer frees ring space or stops.
    drained: Condvar,
    /// Mutated only under the queue lock; includes reservations held by the writer.
    used: AtomicU64,
    skipped_full: AtomicU64,
    skipped_busy: AtomicU64,
}

pub struct WriteBehindRing {
    shared: Arc<Shared>,
    writer: Option<JoinHandle<()>>,
}

impl WriteBehindRing {
    pub fn new(store: ContextStore) -> io::Result<Self> {
        Self::with_capacity(store, RING_BYTES)
    }

    /// Use a smaller ring when a caller's memory budget requires it.
    pub fn with_capacity(store: ContextStore, bytes: u64) -> io::Result<Self> {
        if !(PAGE_BYTES as u64..=RING_BYTES).contains(&bytes)
            || !bytes.is_multiple_of(PAGE_BYTES as u64)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid write-behind capacity",
            ));
        }
        let bytes = bytes as usize;
        let shared = Arc::new(Shared {
            arena: Arena::new(bytes),
            queue: Mutex::new(Queue {
                pending: VecDeque::with_capacity(bytes / PAGE_BYTES),
                ..Queue::default()
            }),
            ready: Condvar::new(),
            drained: Condvar::new(),
            used: AtomicU64::new(0),
            skipped_full: AtomicU64::new(0),
            skipped_busy: AtomicU64::new(0),
        });
        let worker = Arc::clone(&shared);
        let writer = thread::Builder::new()
            .name("context-write-behind".into())
            .spawn(move || {
                let _stop = StopOnExit(&worker);
                drain(&worker, &store);
            })?;
        Ok(Self {
            shared,
            writer: Some(writer),
        })
    }

    /// Copy fence-committed bytes into the ring. Ticket allocation and
    /// reservation setup occur before this call; the writer owns disk I/O.
    pub fn try_enqueue(&self, id: RecordId, bytes: &[u8], ticket: &CaptureTicket) -> Enqueue {
        self.try_enqueue_paged(id, bytes, 0, ticket)
    }

    /// Queue a page-aligned hot region followed by `cell_count` contiguous
    /// 64 KiB cells. With zero cells, queue an ordinary payload.
    pub fn try_enqueue_paged(
        &self,
        id: RecordId,
        bytes: &[u8],
        cell_count: usize,
        ticket: &CaptureTicket,
    ) -> Enqueue {
        self.try_enqueue_paged_after(id, bytes, cell_count, ticket, &[])
    }

    /// Queue a paged record that the writer drops without writing it when a
    /// ticket in `requires` failed, so it never becomes durable without them.
    pub(crate) fn try_enqueue_paged_after(
        &self,
        id: RecordId,
        bytes: &[u8],
        cell_count: usize,
        ticket: &CaptureTicket,
        requires: &[CaptureTicket],
    ) -> Enqueue {
        self.enqueue(Target::Persistent, id, bytes, cell_count, ticket, requires)
    }

    pub fn try_enqueue_ephemeral(
        &self,
        store: &EphemeralStore,
        id: RecordId,
        bytes: &[u8],
        ticket: &CaptureTicket,
    ) -> Enqueue {
        self.try_enqueue_ephemeral_paged(store, id, bytes, 0, ticket)
    }

    /// Queue the same cell layout in the connection's encrypted store.
    pub fn try_enqueue_ephemeral_paged(
        &self,
        store: &EphemeralStore,
        id: RecordId,
        bytes: &[u8],
        cell_count: usize,
        ticket: &CaptureTicket,
    ) -> Enqueue {
        self.try_enqueue_ephemeral_paged_after(store, id, bytes, cell_count, ticket, &[])
    }

    /// Queue an encrypted paged record with the same requirements as
    /// `try_enqueue_paged_after`.
    pub(crate) fn try_enqueue_ephemeral_paged_after(
        &self,
        store: &EphemeralStore,
        id: RecordId,
        bytes: &[u8],
        cell_count: usize,
        ticket: &CaptureTicket,
        requires: &[CaptureTicket],
    ) -> Enqueue {
        if store.policy == EphemeralColdPolicy::MemoryOnly {
            return Enqueue::SkippedMemoryOnly;
        }
        let Some(target) = store.capture_target() else {
            return Enqueue::Closed;
        };
        self.enqueue(Target::Ephemeral(target), id, bytes, cell_count, ticket, requires)
    }

    fn enqueue(
        &self,
        target: Target,
        id: RecordId,
        bytes: &[u8],
        cell_count: usize,
        ticket: &CaptureTicket,
        requires: &[CaptureTicket],
    ) -> Enqueue {
        if !valid_layout(bytes.len(), cell_count) {
            return Enqueue::InvalidSize;
        }
        let capacity = self.capacity_bytes();
        let size = padded(bytes.len()) as u64;
        if size > capacity - self.shared.used.load(Ordering::Relaxed) {
            return self.skip_full();
        }
        let mut queue = match self.shared.queue.try_lock() {
            Ok(queue) => queue,
            Err(TryLockError::WouldBlock) => {
                self.shared.skipped_busy.fetch_add(1, Ordering::Relaxed);
                return Enqueue::SkippedBusy;
            }
            Err(TryLockError::Poisoned(_)) => return Enqueue::Closed,
        };
        if queue.closed {
            return Enqueue::Closed;
        }
        let used = self.shared.used.load(Ordering::Relaxed);
        let Some((start, reserved)) = span(queue.cursor, used, capacity, size) else {
            return self.skip_full();
        };
        if ticket
            .0
            .compare_exchange(
                CaptureStatus::Ready as u8,
                CaptureStatus::Pending as u8,
                Ordering::Relaxed,
                Ordering::Relaxed,
            )
            .is_err()
        {
            return Enqueue::TicketUsed;
        }
        // SAFETY: used includes all earlier reservations and the capacity
        // check covers the wrap gap as well as the payload.
        unsafe { self.shared.arena.publish(start as usize, bytes) };
        queue.pending.push_back(Pending {
            id,
            target,
            start,
            reserved,
            len: bytes.len(),
            cell_count,
            ticket: ticket.clone(),
            requires: requires.to_vec(),
        });
        queue.cursor = (start + size) % capacity;
        self.shared.used.store(used + reserved, Ordering::Relaxed);
        drop(queue);
        self.shared.ready.notify_one();
        Enqueue::Queued
    }

    pub fn capacity_bytes(&self) -> u64 {
        self.shared.arena.bytes()
    }

    /// Block until a payload of `bytes` fits the ring, and return true. Return
    /// false when it can never fit or the writer stopped. An offline run waits
    /// here so it keeps every record without a larger ring.
    pub fn wait_for_space(&self, bytes: usize) -> bool {
        let capacity = self.capacity_bytes();
        let size = padded(bytes) as u64;
        if size > capacity {
            return false;
        }
        let mut queue = self.shared.queue.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            if queue.closed {
                return false;
            }
            let used = self.shared.used.load(Ordering::Relaxed);
            if span(queue.cursor, used, capacity, size).is_some() {
                return true;
            }
            queue = self.shared.drained.wait(queue).unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Block until a payload of `bytes` fits the ring or `deadline` elapses.
    pub fn wait_for_space_until(&self, bytes: usize, deadline: Instant) -> bool {
        let capacity = self.capacity_bytes();
        let size = padded(bytes) as u64;
        if size > capacity {
            return false;
        }
        let mut queue = self.shared.queue.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            if queue.closed {
                return false;
            }
            let used = self.shared.used.load(Ordering::Relaxed);
            if span(queue.cursor, used, capacity, size).is_some() {
                return true;
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return false;
            }
            let (next, result) = self
                .shared
                .drained
                .wait_timeout(queue, remaining)
                .unwrap_or_else(PoisonError::into_inner);
            queue = next;
            if result.timed_out() {
                let used = self.shared.used.load(Ordering::Relaxed);
                return !queue.closed && span(queue.cursor, used, capacity, size).is_some();
            }
        }
    }

    /// Block until `ticket` becomes durable, or return false on failure, closure or timeout.
    pub fn wait_durable(&self, ticket: &CaptureTicket, timeout: Duration) -> bool {
        match ticket.status() {
            CaptureStatus::Durable => return true,
            CaptureStatus::Failed | CaptureStatus::Ready => return false,
            CaptureStatus::Pending => {}
        }
        let deadline = Instant::now() + timeout;
        let mut queue = self.shared.queue.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            match ticket.status() {
                CaptureStatus::Durable => return true,
                CaptureStatus::Failed | CaptureStatus::Ready => return false,
                CaptureStatus::Pending => {}
            }
            if queue.closed {
                return ticket.durable();
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return ticket.durable();
            }
            let (next, result) = self
                .shared
                .drained
                .wait_timeout(queue, remaining)
                .unwrap_or_else(PoisonError::into_inner);
            queue = next;
            if result.timed_out() {
                return ticket.durable();
            }
        }
    }

    fn skip_full(&self) -> Enqueue {
        self.shared.skipped_full.fetch_add(1, Ordering::Relaxed);
        Enqueue::SkippedRingFull
    }

    pub fn skipped_ring_full(&self) -> u64 {
        self.shared.skipped_full.load(Ordering::Relaxed)
    }

    pub fn skipped_busy(&self) -> u64 {
        self.shared.skipped_busy.load(Ordering::Relaxed)
    }

    /// Close and drain the writer off the inference thread.
    pub fn finish(mut self) -> thread::Result<()> {
        self.join()
    }

    fn join(&mut self) -> thread::Result<()> {
        if let Some(writer) = self.writer.take() {
            self.shared.queue.lock().unwrap().closed = true;
            self.shared.ready.notify_one();
            writer.join()?;
        }
        Ok(())
    }
}

impl Drop for WriteBehindRing {
    fn drop(&mut self) {
        let _ = self.join();
    }
}

/// The start and the reserved bytes of a contiguous span of `size` bytes after
/// `cursor`, wrapping to zero when the tail is too short, or `None` when the
/// ring lacks room. An empty ring starts again at zero.
fn span(cursor: u64, used: u64, capacity: u64, size: u64) -> Option<(u64, u64)> {
    let cursor = if used == 0 { 0 } else { cursor };
    let (start, skip) = if cursor + size > capacity {
        (0, capacity - cursor)
    } else {
        (cursor, 0)
    };
    let reserved = size + skip;
    (reserved <= capacity - used).then_some((start, reserved))
}

/// Close the queue when the writer exits, also by panic, so no producer
/// waits for space that the writer will never free.
struct StopOnExit<'a>(&'a Shared);

impl Drop for StopOnExit<'_> {
    fn drop(&mut self) {
        self.0.queue.lock().unwrap_or_else(PoisonError::into_inner).closed = true;
        self.0.drained.notify_all();
    }
}

fn drain(shared: &Shared, store: &ContextStore) {
    let mut batch = Vec::with_capacity(MAX_BATCH_RECORDS);
    loop {
        let mut queue = shared.queue.lock().unwrap();
        while queue.pending.is_empty() && !queue.closed {
            queue = shared.ready.wait(queue).unwrap();
        }
        if queue.pending.is_empty() {
            return;
        }
        let deadline = Instant::now() + COALESCE;
        let mut size = 0;
        let mut reserved = 0;
        loop {
            // Stop at 4 MiB so each write frees its ring space promptly.
            while let Some(pending) = queue.pending.front() {
                if batch.len() == MAX_BATCH_RECORDS
                    || size >= BATCH_BYTES
                    || batch
                        .first()
                        .is_some_and(|first: &Pending| !first.target.same_as(&pending.target))
                {
                    break;
                }
                let pending = queue.pending.pop_front().unwrap();
                size += padded(pending.len) + 2 * PAGE_BYTES;
                reserved += pending.reserved;
                batch.push(pending);
            }
            if size >= BATCH_BYTES || !queue.pending.is_empty() || queue.closed {
                break;
            }
            let wait = deadline.saturating_duration_since(Instant::now());
            if wait.is_zero() {
                break;
            }
            queue = shared.ready.wait_timeout(queue, wait).unwrap().0;
        }
        drop(queue);

        // Earlier batches are final, and a failure inside this batch stops its
        // later writes. So a record whose requirement already failed is the
        // only one that could become durable without it. Fail it unwritten.
        for entry in &batch {
            if entry.requires.iter().any(|dep| dep.status() == CaptureStatus::Failed) {
                entry.ticket.0.store(CaptureStatus::Failed as u8, Ordering::Release);
            }
        }
        let result = {
            let records: Vec<_> = batch
                .iter()
                .filter(|entry| entry.ticket.status() == CaptureStatus::Pending)
                .map(|entry| WriteRecord {
                    id: entry.id,
                    length: entry.len,
                    cell_count: entry.cell_count,
                    // SAFETY: this writer alone frees reservations, after capture.
                    pages: unsafe { shared.arena.read(entry.start as usize, padded(entry.len)) },
                })
                .collect();
            match &batch[0].target {
                _ if records.is_empty() => Ok(()),
                Target::Persistent => store.capture(&records),
                Target::Ephemeral(target) => capture_ephemeral(target, &records),
            }
        };
        let status = if result.is_ok() {
            CaptureStatus::Durable
        } else {
            CaptureStatus::Failed
        };
        for entry in batch.drain(..) {
            if matches!(entry.target, Target::Ephemeral(_)) {
                // SAFETY: capture has returned and the pages are still reserved.
                unsafe { shared.arena.clear(entry.start as usize, padded(entry.len)) };
            }
            if entry.ticket.status() == CaptureStatus::Pending {
                entry.ticket.0.store(status as u8, Ordering::Release);
            }
        }
        let queue = shared.queue.lock().unwrap();
        shared.used.fetch_sub(reserved, Ordering::Relaxed);
        drop(queue);
        shared.drained.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context_store::{BlockKey, PayloadKind};
    use std::sync::mpsc;

    #[test]
    fn full_ring_rejects_four_producers_while_disk_writer_is_blocked() {
        let nonce = super::super::crypto::random::<8>().unwrap();
        let root =
            std::env::temp_dir().join(format!("context-ring-{:016x}", u64::from_ne_bytes(nonce)));
        let store = ContextStore::open(&root).unwrap();
        let ring = WriteBehindRing::with_capacity(store.clone(), PAGE_BYTES as u64).unwrap();
        let id = RecordId {
            key: BlockKey([7; 32]),
            kind: PayloadKind::Anchor,
            end: 1_048_577,
        };
        let hold_disk = store.set.lock().unwrap();
        let ticket = CaptureTicket::default();
        loop {
            match ring.try_enqueue(id, &[17; PAGE_BYTES], &ticket) {
                Enqueue::Queued => break,
                Enqueue::SkippedBusy => thread::yield_now(),
                other => panic!("{other:?}"),
            }
        }
        let rejected = thread::scope(|scope| {
            let (send, receive) = mpsc::channel();
            for _ in 0..4 {
                let send = send.clone();
                let ring = &ring;
                scope.spawn(move || {
                    let unused = CaptureTicket::default();
                    loop {
                        match ring.try_enqueue(id, &[13], &unused) {
                            Enqueue::SkippedBusy => thread::yield_now(),
                            result => {
                                send.send(result).unwrap();
                                break;
                            }
                        }
                    }
                });
            }
            drop(send);
            let outcomes = (0..4)
                .map(|_| receive.recv_timeout(Duration::from_secs(5)))
                .collect::<Vec<_>>();
            let pending = ticket.status();
            drop(hold_disk);
            assert_eq!(pending, CaptureStatus::Pending);
            outcomes
        });
        assert!(
            rejected
                .into_iter()
                .all(|outcome| matches!(outcome, Ok(Enqueue::SkippedRingFull)))
        );
        assert_eq!(ring.skipped_ring_full(), 4);
        ring.finish().unwrap();
        assert!(ticket.durable());
        drop(store);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn four_lanes_capture_while_the_writer_is_inside_a_disk_write() {
        let nonce = super::super::crypto::random::<8>().unwrap();
        let root = std::env::temp_dir()
            .join(format!("context-ring-lanes-{:016x}", u64::from_ne_bytes(nonce)));
        let store = ContextStore::open(&root).unwrap();
        let ring = WriteBehindRing::with_capacity(store.clone(), 16 * PAGE_BYTES as u64).unwrap();
        let record = |lane: u8, kind: PayloadKind| RecordId {
            key: BlockKey([lane * 2 + kind as u8; 32]),
            kind,
            end: 256 * (lane as u64 + 1),
        };
        let bytes = |id: RecordId| [id.key.0[0] + 1; PAGE_BYTES];
        let queue = |id: RecordId| {
            let ticket = CaptureTicket::default();
            loop {
                match ring.try_enqueue(id, &bytes(id), &ticket) {
                    Enqueue::Queued => return ticket,
                    Enqueue::SkippedBusy => thread::yield_now(),
                    other => panic!("{other:?}"),
                }
            }
        };

        // An earlier batch enters its disk write and stops there.
        let gate = store.pause_next_write();
        let earlier = record(4, PayloadKind::Anchor);
        let mut tickets = vec![queue(earlier)];
        gate.wait();
        // The device owner captures four lanes in one tick while that write is in flight.
        // Record the checks and resume the writer before asserting, so a failed check
        // never leaves the writer stopped.
        let mut ids = vec![earlier];
        let (mut captured, mut index_free) = (Vec::new(), Vec::new());
        for lane in 0..4 {
            let capture = store.try_capture();
            captured.push(capture.is_some());
            index_free.push(store.set.try_lock().is_ok());
            for kind in [PayloadKind::Attention, PayloadKind::Anchor] {
                ids.push(record(lane, kind));
                tickets.push(queue(record(lane, kind)));
            }
            drop(capture);
        }
        let durable_while_paused = tickets.iter().any(CaptureTicket::durable);
        gate.wait();
        ring.finish().unwrap();
        assert_eq!(captured, [true; 4], "a disk write never skips a capture");
        assert_eq!(index_free, [true; 4], "a disk write must not hold the index");
        assert!(!durable_while_paused);
        assert!(tickets.iter().all(CaptureTicket::durable));
        drop(store);

        let store = ContextStore::open(&root).unwrap();
        for id in ids {
            let payload = store.restore(id.key).unwrap().unwrap();
            assert_eq!((*payload).as_ref(), bytes(id));
        }
        drop(store);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn wait_durable_tracks_success_timeout_and_failure() {
        let nonce = super::super::crypto::random::<8>().unwrap();
        let root = std::env::temp_dir()
            .join(format!("context-ring-wait-{:016x}", u64::from_ne_bytes(nonce)));
        let store = ContextStore::open(&root).unwrap();
        let ring = WriteBehindRing::with_capacity(store.clone(), 4 * PAGE_BYTES as u64).unwrap();

        // Unqueued ticket returns false immediately.
        let unused = CaptureTicket::default();
        assert!(!ring.wait_durable(&unused, Duration::from_millis(50)));

        // Queued ticket blocks until durable while disk writer is paused, times out if held,
        // and succeeds once released.
        let gate = store.pause_next_write();
        let id = RecordId {
            key: BlockKey([9; 32]),
            kind: PayloadKind::Anchor,
            end: 256,
        };
        let ticket = CaptureTicket::default();
        loop {
            match ring.try_enqueue(id, &[42; PAGE_BYTES], &ticket) {
                Enqueue::Queued => break,
                Enqueue::SkippedBusy => thread::yield_now(),
                other => panic!("{other:?}"),
            }
        }
        gate.wait();
        assert!(!ring.wait_durable(&ticket, Duration::from_millis(10)));
        gate.wait();
        assert!(ring.wait_durable(&ticket, Duration::from_secs(5)));
        assert!(ticket.durable());

        // Explicitly failed ticket returns false.
        let failed = CaptureTicket::default();
        failed.0.store(CaptureStatus::Failed as u8, Ordering::Release);
        assert!(!ring.wait_durable(&failed, Duration::from_secs(1)));

        ring.finish().unwrap();
        drop(store);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn wait_for_space_until_times_out_when_ring_is_full() {
        let nonce = super::super::crypto::random::<8>().unwrap();
        let root = std::env::temp_dir()
            .join(format!("context-ring-space-{:016x}", u64::from_ne_bytes(nonce)));
        let store = ContextStore::open(&root).unwrap();
        let ring = WriteBehindRing::with_capacity(store.clone(), 2 * PAGE_BYTES as u64).unwrap();

        let gate = store.pause_next_write();
        let id = RecordId {
            key: BlockKey([11; 32]),
            kind: PayloadKind::Anchor,
            end: 256,
        };
        let ticket = CaptureTicket::default();
        let payload = vec![7u8; 2 * PAGE_BYTES];
        loop {
            match ring.try_enqueue(id, &payload, &ticket) {
                Enqueue::Queued => break,
                Enqueue::SkippedBusy => thread::yield_now(),
                other => panic!("{other:?}"),
            }
        }
        gate.wait();
        // Ring is full while writer is paused, so waiting with a short deadline times out.
        assert!(!ring.wait_for_space_until(
            PAGE_BYTES,
            Instant::now() + Duration::from_millis(15),
        ));
        // Unpause writer and confirm space becomes available before the deadline.
        gate.wait();
        assert!(ring.wait_for_space_until(
            PAGE_BYTES,
            Instant::now() + Duration::from_secs(5),
        ));

        ring.finish().unwrap();
        drop(store);
        std::fs::remove_dir_all(root).unwrap();
    }
}
