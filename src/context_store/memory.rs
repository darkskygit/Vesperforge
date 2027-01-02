//! Bounded in-memory snapshot records for a server without a context store directory.
//!
//! Each record is its own allocation. The store evicts whole records in least recently used
//! order until the bytes it indexes fit its limit. Only a store and [`MemoryStore::touch_many`]
//! change the order, so the caller that uses a chain of records decides their eviction order.
//! A lease holds its record by reference count, so an evicted record frees its memory when the
//! last lease ends. Records are written directly
//! at capture time: there is no write-behind ring, no writer thread and nothing is allocated
//! before the first capture. Scope `0` holds the shared records. Every temporary scope holds
//! its own records and drops them all when it is released. The store is the cheapest memory
//! in the process, so memory pressure, a model load and a model unload clear it first.

use super::key::{BlockKey, RecordId};
use super::segment::{BlockLease, MAX_PAYLOAD_BYTES, PAGE_BYTES, Payload, padded, valid_layout};
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Arc, Mutex, OnceLock, Weak};

/// The scope of the records every durable request reads and writes.
pub const SHARED_SCOPE: u64 = 0;

const GIB: u64 = 1 << 30;
/// Hosts below this size keep the memory cache off by default.
const MIN_HOST_BYTES: u64 = 24 * GIB;
/// The default limit never exceeds this many bytes.
const MAX_DEFAULT_BYTES: u64 = 16 * GIB;

/// The default memory cache limit for a host: an eighth of its memory, at most 16 GiB, and
/// nothing below 24 GiB.
pub fn default_limit_bytes(host_bytes: u64) -> u64 {
    if host_bytes < MIN_HOST_BYTES { 0 } else { (host_bytes / 8).min(MAX_DEFAULT_BYTES) }
}

/// One record held in memory with the layout a segment record has on disk.
pub(crate) struct MemoryRecord {
    pub(super) id: RecordId,
    pub(super) payload: Arc<Payload>,
    pub(super) hot_length: usize,
    pub(super) cell_count: usize,
    pub(super) invalidated: AtomicBool,
}

impl MemoryRecord {
    fn bytes(&self) -> u64 {
        self.payload.padded_bytes().len() as u64
    }
}

/// Eviction priority tier for records in [`MemoryStore`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum EvictTier {
    /// Historical intermediate anchors and cold blocks (evicted first).
    #[default]
    Normal = 0,
    /// Shared early prefixes and active session tip chains (evicted last).
    Protected = 1,
}

struct Entry {
    record: Arc<MemoryRecord>,
    tick: u64,
    tier: EvictTier,
    weights: [u8; 32],
}

#[derive(Default)]
struct Index {
    entries: HashMap<(u64, BlockKey), Entry>,
    normal_order: BTreeMap<u64, (u64, BlockKey)>,
    protected_order: BTreeMap<u64, (u64, BlockKey)>,
    tick: u64,
    bytes: u64,
    protected_bytes: u64,
    next_scope: u64,
}

impl Index {
    fn touch(&mut self, slot: (u64, BlockKey)) {
        self.tick += 1;
        let tick = self.tick;
        if let Some(entry) = self.entries.get_mut(&slot) {
            let old_tick = entry.tick;
            let tier = entry.tier;
            entry.tick = tick;
            match tier {
                EvictTier::Normal => {
                    self.normal_order.remove(&old_tick);
                    self.normal_order.insert(tick, slot);
                }
                EvictTier::Protected => {
                    self.protected_order.remove(&old_tick);
                    self.protected_order.insert(tick, slot);
                }
            }
        }
    }

    fn set_tier(&mut self, slot: (u64, BlockKey), tier: EvictTier, protected_limit: u64) {
        self.tick += 1;
        let tick = self.tick;
        if let Some(entry) = self.entries.get_mut(&slot) {
            let old_tick = entry.tick;
            let old_tier = entry.tier;
            let record_bytes = entry.record.bytes();
            entry.tick = tick;
            entry.tier = tier;
            match old_tier {
                EvictTier::Normal => {
                    self.normal_order.remove(&old_tick);
                }
                EvictTier::Protected => {
                    self.protected_order.remove(&old_tick);
                    self.protected_bytes -= record_bytes;
                }
            }
            match tier {
                EvictTier::Normal => {
                    self.normal_order.insert(tick, slot);
                }
                EvictTier::Protected => {
                    self.protected_order.insert(tick, slot);
                    self.protected_bytes += record_bytes;
                }
            }
            if tier == EvictTier::Protected {
                self.enforce_protected_cap(protected_limit);
            }
        }
    }

    fn enforce_protected_cap(&mut self, protected_limit: u64) {
        while self.protected_bytes > protected_limit {
            let Some((&old_tick, &slot)) = self.protected_order.first_key_value() else {
                break;
            };
            self.protected_order.remove(&old_tick);
            if let Some(entry) = self.entries.get_mut(&slot) {
                entry.tier = EvictTier::Normal;
                self.protected_bytes -= entry.record.bytes();
                self.normal_order.insert(old_tick, slot);
            }
        }
    }

    fn remove(&mut self, slot: (u64, BlockKey)) -> Option<Entry> {
        let entry = self.entries.remove(&slot)?;
        match entry.tier {
            EvictTier::Normal => {
                self.normal_order.remove(&entry.tick);
            }
            EvictTier::Protected => {
                self.protected_order.remove(&entry.tick);
                self.protected_bytes -= entry.record.bytes();
            }
        }
        self.bytes -= entry.record.bytes();
        Some(entry)
    }

    fn evict_oldest(&mut self) -> Option<Entry> {
        let slot = self
            .normal_order
            .first_key_value()
            .or_else(|| self.protected_order.first_key_value())
            .map(|(_, &slot)| slot)?;
        self.remove(slot)
    }

    /// Remove every record `keep` rejects.
    fn remove_where(&mut self, keep: impl Fn(&(u64, BlockKey), &Entry) -> bool) -> Vec<Entry> {
        let doomed: Vec<_> =
            self.entries.iter().filter(|(slot, entry)| !keep(slot, entry)).map(|(slot, _)| *slot).collect();
        doomed.into_iter().filter_map(|slot| self.remove(slot)).collect()
    }
}

/// The bytes that dropping these removed records returns to the host. A record that a lease
/// still holds keeps its memory until the lease ends, so it does not count.
fn released(removed: &[Entry]) -> u64 {
    removed.iter().filter(|entry| Arc::strong_count(&entry.record) == 1).map(|entry| entry.record.bytes()).sum()
}

/// Counters of one memory store.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryStats {
    pub bytes: u64,
    pub limit_bytes: u64,
    pub records: u64,
    pub hits: u64,
    pub evictions: u64,
}

/// Bounded least recently used snapshot records in process memory. Eviction only drops a
/// record from the index, so a lease taken before keeps reading it until the lease ends.
pub struct MemoryStore {
    index: Mutex<Index>,
    limit: AtomicU64,
    paused: AtomicBool,
    hits: AtomicU64,
    evictions: AtomicU64,
}

impl MemoryStore {
    /// A store that keeps at most `limit_bytes`. It allocates nothing until a capture.
    pub fn new(limit_bytes: u64) -> Arc<Self> {
        Arc::new(Self {
            index: Mutex::default(),
            limit: AtomicU64::new(limit_bytes),
            paused: AtomicBool::new(false),
            hits: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
        })
    }

    /// A store that the process-wide pressure, load and unload hooks ([`reclaim_all`],
    /// [`clear_all`], [`clear_weights_all`] and [`set_paused_all`]) reach while it lives.
    pub fn process(limit_bytes: u64) -> Arc<Self> {
        let store = Self::new(limit_bytes);
        let mut list = registry().lock().unwrap();
        if PAUSED_HOLDERS.load(Acquire) > 0 {
            store.set_paused(true);
        }
        list.push(Arc::downgrade(&store));
        store
    }

    /// Open a temporary scope. Its records live until [`Self::release_scope`].
    pub fn open_scope(&self) -> u64 {
        let mut index = self.index.lock().unwrap();
        index.next_scope += 1;
        index.next_scope
    }

    /// Drop every record of a temporary scope.
    pub fn release_scope(&self, scope: u64) {
        if scope != SHARED_SCOPE {
            let removed = self.index.lock().unwrap().remove_where(|slot, _| slot.0 != scope);
            drop(removed);
        }
    }

    /// Whether `key` is indexed in `scope`.
    pub fn contains(&self, scope: u64, key: BlockKey) -> bool {
        self.index.lock().unwrap().entries.contains_key(&(scope, key))
    }

    pub fn lease(&self, scope: u64, key: BlockKey) -> Option<BlockLease> {
        let index = self.index.lock().unwrap();
        let record = Arc::clone(&index.entries.get(&(scope, key))?.record);
        Some(BlockLease::memory(scope, record))
    }

    /// Read each key from the first of `scopes` that holds it, under one lock.
    pub fn peek_many(&self, scopes: &[u64], keys: &[BlockKey]) -> Vec<Option<Arc<Payload>>> {
        let index = self.index.lock().unwrap();
        let read = |key| scopes.iter().find_map(|&scope| index.entries.get(&(scope, key)));
        keys.iter().map(|&key| read(key).map(|entry| Arc::clone(&entry.record.payload))).collect()
    }

    /// Refresh the records of `keys` in order under one lock, so the last key becomes the most
    /// recent. Each key is refreshed in the first of `scopes` that holds it.
    pub fn touch_many(&self, scopes: &[u64], keys: &[BlockKey]) {
        let mut index = self.index.lock().unwrap();
        for &key in keys {
            if let Some(&scope) = scopes.iter().find(|&&scope| index.entries.contains_key(&(scope, key))) {
                index.touch((scope, key));
            }
        }
    }

    /// Update the eviction tier and recency of `keys` in order under one lock.
    /// Each key is updated in the first of `scopes` that holds it.
    /// Promoting records beyond half of the store limit demotes the oldest protected records
    /// to [`EvictTier::Normal`] without dropping them.
    pub fn set_tier_many(&self, scopes: &[u64], keys: &[BlockKey], tier: EvictTier) {
        let protected_limit = self.limit.load(Relaxed) / 2;
        let mut index = self.index.lock().unwrap();
        for &key in keys {
            if let Some(&scope) = scopes.iter().find(|&&scope| index.entries.contains_key(&(scope, key))) {
                index.set_tier((scope, key), tier, protected_limit);
            }
        }
    }

    /// Read a record without touching it.
    pub fn peek(&self, scope: u64, key: BlockKey) -> Option<Arc<Payload>> {
        let index = self.index.lock().unwrap();
        Some(Arc::clone(&index.entries.get(&(scope, key))?.record.payload))
    }

    /// Read a record for a restore and count the hit.
    pub fn restore(&self, scope: u64, key: BlockKey) -> Option<Arc<Payload>> {
        let index = self.index.lock().unwrap();
        let payload = Arc::clone(&index.entries.get(&(scope, key))?.record.payload);
        self.hits.fetch_add(1, Relaxed);
        Some(payload)
    }

    /// Drop the record behind a memory lease of any scope and fail later reads of it.
    pub fn invalidate_lease(&self, lease: &BlockLease) {
        if let Some((scope, record)) = lease.memory_record() {
            self.invalidate(scope, record);
        }
    }

    /// Drop the exact record a lease holds, if it is still indexed, and fail later reads of it.
    fn invalidate(&self, scope: u64, record: &Arc<MemoryRecord>) {
        record.invalidated.store(true, Release);
        let removed = {
            let mut index = self.index.lock().unwrap();
            let slot = (scope, record.id.key);
            if index.entries.get(&slot).is_some_and(|entry| Arc::ptr_eq(&entry.record, record)) {
                index.remove(slot)
            } else {
                None
            }
        };
        drop(removed);
    }

    /// Store a record in `scope`, evicting older records to stay within the limit. Return
    /// `false` and store nothing when the store is paused, the limit is too small or the
    /// layout is invalid. `weights` names the model that wrote the record.
    pub fn insert(&self, scope: u64, id: RecordId, bytes: &[u8], cells: usize, weights: [u8; 32]) -> bool {
        self.insert_many_keeping(scope, &[(id, bytes, cells)], weights, &|_| false, &[])
    }

    /// Store `(id, bytes, cells)` records in `scope` together under one lock, evicting older
    /// records that `keep` rejects. Store them only while every key in `requires` is indexed in
    /// `scope` or the shared scope. When anything fails, evict nothing and store nothing.
    pub fn insert_many_keeping(
        &self,
        scope: u64,
        records: &[(RecordId, &[u8], usize)],
        weights: [u8; 32],
        keep: &dyn Fn(&RecordId) -> bool,
        requires: &[BlockKey],
    ) -> bool {
        let invalid = |&(_, bytes, cells): &(RecordId, &[u8], usize)| {
            bytes.len() > MAX_PAYLOAD_BYTES || !valid_layout(bytes.len(), cells)
        };
        if self.paused.load(Relaxed) || records.iter().any(invalid) {
            return false;
        }
        let limit = self.limit.load(Relaxed);
        // Skip records that can never fit before copying them.
        let size: u64 = records.iter().map(|&(_, bytes, _)| padded(bytes.len()).max(PAGE_BYTES) as u64).sum();
        if size > limit {
            return false;
        }
        let mut copies = Vec::with_capacity(records.len());
        for &(id, bytes, cells) in records {
            let Some(payload) = Payload::try_copied(bytes) else { return false };
            copies.push(MemoryRecord {
                id,
                hot_length: bytes.len() - cells * super::CELL_BYTES,
                cell_count: cells,
                invalidated: AtomicBool::new(false),
                payload: Arc::new(payload),
            });
        }
        let size: u64 = copies.iter().map(MemoryRecord::bytes).sum();
        let mut removed = Vec::new();
        let stored = {
            let mut index = self.index.lock().unwrap();
            let indexed = |key| [scope, SHARED_SCOPE].iter().any(|&scope| index.entries.contains_key(&(scope, key)));
            if !requires.iter().all(|&key| indexed(key)) {
                false
            } else {
                // Records under the same keys are replaced. Then the oldest records `keep`
                // rejects make room.
                let mut doomed: Vec<(u64, BlockKey)> = copies
                    .iter()
                    .map(|record| (scope, record.id.key))
                    .filter(|slot| index.entries.contains_key(slot))
                    .collect();
                let replaced = doomed.len();
                let mut room = limit.saturating_sub(index.bytes)
                    + doomed.iter().map(|slot| index.entries[slot].record.bytes()).sum::<u64>();
                for slot in index.normal_order.values().chain(index.protected_order.values()) {
                    if room >= size {
                        break;
                    }
                    let record = &index.entries[slot].record;
                    if !doomed.contains(slot) && !keep(&record.id) {
                        room += record.bytes();
                        doomed.push(*slot);
                    }
                }
                if room < size {
                    false
                } else {
                    self.evictions.fetch_add((doomed.len() - replaced) as u64, Relaxed);
                    for slot in doomed {
                        removed.extend(index.remove(slot));
                    }
                    for record in copies {
                        index.tick += 1;
                        let tick = index.tick;
                        let slot = (scope, record.id.key);
                        index.bytes += record.bytes();
                        index.normal_order.insert(tick, slot);
                        index.entries.insert(
                            slot,
                            Entry { record: Arc::new(record), tick, tier: EvictTier::Normal, weights },
                        );
                    }
                    true
                }
            }
        };
        // Free the evicted records outside the lock.
        drop(removed);
        stored
    }

    /// Evict least recently used records until at least `bytes` are freed or none remain.
    /// Return the bytes freed.
    /// Only records no lease holds count, because the others keep their memory until the
    /// lease ends.
    pub fn reclaim(&self, bytes: u64) -> u64 {
        let mut removed = Vec::new();
        let mut freed = 0;
        {
            let mut index = self.index.lock().unwrap();
            while freed < bytes {
                let Some(entry) = index.evict_oldest() else { break };
                self.evictions.fetch_add(1, Relaxed);
                freed += released(std::slice::from_ref(&entry));
                removed.push(entry);
            }
        }
        // Free the records outside the lock.
        drop(removed);
        freed
    }

    /// Drop every record. Return the bytes freed.
    pub fn clear(&self) -> u64 {
        self.reclaim(u64::MAX)
    }

    /// Drop every record that a model with these weights wrote. Return the bytes freed.
    pub fn clear_weights(&self, weights: [u8; 32]) -> u64 {
        let removed = self.index.lock().unwrap().remove_where(|_, entry| entry.weights != weights);
        self.evictions.fetch_add(removed.len() as u64, Relaxed);
        released(&removed)
    }

    /// Stop or resume new captures while memory is under pressure.
    pub fn set_paused(&self, paused: bool) {
        self.paused.store(paused, Relaxed);
    }

    pub fn paused(&self) -> bool {
        self.paused.load(Relaxed)
    }

    pub fn stats(&self) -> MemoryStats {
        let index = self.index.lock().unwrap();
        MemoryStats {
            bytes: index.bytes,
            limit_bytes: self.limit.load(Relaxed),
            records: index.entries.len() as u64,
            hits: self.hits.load(Relaxed),
            evictions: self.evictions.load(Relaxed),
        }
    }
}

fn registry() -> &'static Mutex<Vec<Weak<MemoryStore>>> {
    static STORES: OnceLock<Mutex<Vec<Weak<MemoryStore>>>> = OnceLock::new();
    STORES.get_or_init(Mutex::default)
}

fn each_store(mut visit: impl FnMut(&MemoryStore)) {
    let stores: Vec<_> = {
        let mut list = registry().lock().unwrap();
        list.retain(|store| store.strong_count() > 0);
        list.iter().filter_map(Weak::upgrade).collect()
    };
    for store in stores {
        visit(&store);
    }
}

/// Ask the platform allocator to return unused pages to the OS immediately.
pub fn relief_host_allocator() {
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn malloc_zone_pressure_relief(
                zone: *mut libc::c_void,
                goal: libc::size_t,
            ) -> libc::size_t;
        }
        // SAFETY: Passing a null zone asks libmalloc to relieve pressure across all zones.
        unsafe {
            let _ = malloc_zone_pressure_relief(std::ptr::null_mut(), 0);
        }
    }
}

/// Free at least `bytes` from every live memory store in the process, oldest records first.
/// Return the bytes freed.
pub fn reclaim_all(bytes: u64) -> u64 {
    let mut freed = 0;
    each_store(|store| {
        if freed < bytes {
            freed += store.reclaim(bytes - freed);
        }
    });
    if freed > 0 {
        relief_host_allocator();
    }
    freed
}

/// Drop every record of every live memory store. Return the bytes freed.
pub fn clear_all() -> u64 {
    let mut freed = 0;
    each_store(|store| freed += store.clear());
    if freed > 0 {
        relief_host_allocator();
    }
    freed
}

/// Drop the records that a model with these weights wrote from every live memory store.
pub fn clear_weights_all(weights: [u8; 32]) -> u64 {
    let mut freed = 0;
    each_store(|store| freed += store.clear_weights(weights));
    freed
}

static PAUSED_HOLDERS: AtomicUsize = AtomicUsize::new(0);

/// Stop or resume captures in every live memory store using a process-wide holder count.
pub fn set_paused_all(paused: bool) {
    let stores = {
        let mut list = registry().lock().unwrap();
        let prev = PAUSED_HOLDERS.load(Acquire);
        let count = if paused {
            prev.saturating_add(1)
        } else {
            prev.saturating_sub(1)
        };
        PAUSED_HOLDERS.store(count, Release);
        let active = count > 0;
        list.retain(|store| store.strong_count() > 0);
        let stores: Vec<_> = list.iter().filter_map(Weak::upgrade).collect();
        for store in &stores {
            store.set_paused(active);
        }
        stores
    };
    drop(stores);
}

/// The summed counters of every live memory store.
pub fn stats_all() -> MemoryStats {
    let mut total = MemoryStats::default();
    each_store(|store| {
        let stats = store.stats();
        total.bytes += stats.bytes;
        total.limit_bytes += stats.limit_bytes;
        total.records += stats.records;
        total.hits += stats.hits;
        total.evictions += stats.evictions;
    });
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context_store::{CELL_BYTES, PayloadKind};
    use crate::context_store::segment::PAGE_BYTES;

    fn id(byte: u8) -> RecordId {
        RecordId { key: BlockKey([byte; 32]), kind: PayloadKind::Attention, end: 256 }
    }

    #[test]
    fn evicts_least_recently_used_records_by_bytes() {
        let page = PAGE_BYTES as u64;
        let store = MemoryStore::new(3 * page);
        for byte in 1..=3 {
            assert!(store.insert(SHARED_SCOPE, id(byte), &[byte; 100], 0, [0; 32]));
        }
        // A read only counts a hit. Touching record 1 makes record 2 the oldest.
        assert!(store.restore(SHARED_SCOPE, id(3).key).is_some());
        store.touch_many(&[SHARED_SCOPE], &[id(1).key]);
        assert!(store.insert(SHARED_SCOPE, id(4), &[4; 100], 0, [0; 32]));
        assert!(!store.contains(SHARED_SCOPE, id(2).key));
        for byte in [1, 3, 4] {
            assert!(store.contains(SHARED_SCOPE, id(byte).key));
        }
        let stats = store.stats();
        assert_eq!((stats.bytes, stats.records, stats.evictions, stats.hits), (3 * page, 3, 1, 1));
        // A record larger than the limit is skipped without evicting anything.
        assert!(!store.insert(SHARED_SCOPE, id(5), &vec![5; 4 * PAGE_BYTES], 0, [0; 32]));
        assert_eq!(store.stats().records, 3);
        // A kept record is skipped. When the others cannot make room, nothing is evicted.
        let keep = |record: &RecordId| record.key == id(1).key;
        assert!(store.insert_many_keeping(SHARED_SCOPE, &[(id(6), &[6; 100][..], 0)], [0; 32], &keep, &[]));
        assert!(store.contains(SHARED_SCOPE, id(1).key) && !store.contains(SHARED_SCOPE, id(3).key));
        let keep = |record: &RecordId| record.key != id(7).key;
        assert!(!store.insert_many_keeping(SHARED_SCOPE, &[(id(7), &[7; 100][..], 0)], [0; 32], &keep, &[]));
        assert_eq!(store.stats().records, 3);
        assert_eq!(store.stats().evictions, 2);
        // Records stored together fit together or not at all, and only while what they
        // require stays indexed.
        let pair = [(id(8), &[8; 100][..], 0), (id(9), &[9; 100][..], 0)];
        let keep = |record: &RecordId| record.key != id(6).key;
        assert!(!store.insert_many_keeping(SHARED_SCOPE, &pair, [0; 32], &keep, &[]));
        assert!(!store.insert_many_keeping(SHARED_SCOPE, &pair, [0; 32], &|_| false, &[id(2).key]));
        assert_eq!((store.stats().records, store.stats().evictions), (3, 2));
        assert!(store.insert_many_keeping(SHARED_SCOPE, &pair, [0; 32], &|_| false, &[id(6).key]));
        assert_eq!((store.stats().records, store.stats().evictions), (3, 4));
        assert!(store.contains(SHARED_SCOPE, id(6).key) && store.contains(SHARED_SCOPE, id(9).key));
    }

    #[test]
    fn a_lease_keeps_an_evicted_record_readable_until_invalidated() {
        let mut bytes = vec![7; PAGE_BYTES + CELL_BYTES];
        bytes[PAGE_BYTES..].fill(9);
        let small = MemoryStore::new(PAGE_BYTES as u64);
        assert!(!small.insert(SHARED_SCOPE, id(1), &bytes, 1, [0; 32]));
        let store = MemoryStore::new((PAGE_BYTES + CELL_BYTES) as u64);
        assert!(store.insert(SHARED_SCOPE, id(1), &bytes, 1, [0; 32]));
        let lease = store.lease(SHARED_SCOPE, id(1).key).unwrap();
        assert_eq!(lease.cell_count().unwrap(), 1);
        assert!(store.insert(SHARED_SCOPE, id(2), &vec![1; PAGE_BYTES + 1], 0, [0; 32]));
        assert!(!store.contains(SHARED_SCOPE, id(1).key));
        // Eviction leaves the leased record readable. Its bytes no longer count.
        assert_eq!(lease.read_hot().unwrap().as_ref(), &bytes[..PAGE_BYTES]);
        let cells = BlockLease::read_cells_batch(&[crate::context_store::CellReadRequest { lease: &lease, index: 0 }]);
        assert_eq!(cells[0].as_ref().unwrap().as_ref(), &bytes[PAGE_BYTES..]);
        assert_eq!(store.stats().bytes, 2 * PAGE_BYTES as u64);
        // An invalidated record fails every later read.
        store.invalidate_lease(&lease);
        assert!(lease.read().is_err());

        // Reclaiming counts only the bytes it returns: a leased record keeps its memory.
        let store = MemoryStore::new(8 * PAGE_BYTES as u64);
        assert!(store.insert(SHARED_SCOPE, id(1), b"leased", 0, [0; 32]));
        assert!(store.insert(SHARED_SCOPE, id(2), b"free", 0, [0; 32]));
        let held = store.lease(SHARED_SCOPE, id(1).key).unwrap();
        assert_eq!(store.reclaim(u64::MAX), PAGE_BYTES as u64);
        assert_eq!(store.stats().records, 0);
        drop(held);
    }

    #[test]
    fn scopes_pauses_and_weights_isolate_records() {
        let store = MemoryStore::new(64 * PAGE_BYTES as u64);
        let temp = store.open_scope();
        assert!(store.insert(SHARED_SCOPE, id(1), b"shared", 0, [1; 32]));
        assert!(store.insert(temp, id(2), b"temp", 0, [1; 32]));
        assert!(store.insert(SHARED_SCOPE, id(3), b"other", 0, [2; 32]));
        assert!(!store.contains(SHARED_SCOPE, id(2).key));
        store.release_scope(temp);
        assert!(!store.contains(temp, id(2).key));
        assert!(store.clear_weights([1; 32]) > 0);
        assert!(!store.contains(SHARED_SCOPE, id(1).key));
        assert!(store.contains(SHARED_SCOPE, id(3).key));
        store.set_paused(true);
        assert!(!store.insert(SHARED_SCOPE, id(4), b"paused", 0, [2; 32]));
        store.set_paused(false);
        assert!(store.insert(SHARED_SCOPE, id(4), b"resumed", 0, [2; 32]));
        assert_eq!(store.clear(), 2 * PAGE_BYTES as u64);
        assert_eq!(store.stats().bytes, 0);
    }

    #[test]
    fn default_limit_follows_host_memory() {
        assert_eq!(default_limit_bytes(16 * GIB), 0);
        assert_eq!(default_limit_bytes(24 * GIB), 3 * GIB);
        assert_eq!(default_limit_bytes(128 * GIB), 16 * GIB);
        assert_eq!(default_limit_bytes(256 * GIB), 16 * GIB);
    }

    #[test]
    fn memory_store_evicts_normal_before_protected_and_caps_protected_half() {
        let page = PAGE_BYTES as u64;
        let store = MemoryStore::new(6 * page);

        // Insert two protected records and four normal records to fill the store.
        for byte in 1..=6 {
            assert!(store.insert(SHARED_SCOPE, id(byte), &[byte; 100], 0, [0; 32]));
        }
        store.set_tier_many(&[SHARED_SCOPE], &[id(1).key, id(2).key], EvictTier::Protected);

        // Writing new normal records evicts only older normal records and keeps protected ones.
        for byte in 7..=10 {
            assert!(store.insert(SHARED_SCOPE, id(byte), &[byte; 100], 0, [0; 32]));
        }
        assert!(store.contains(SHARED_SCOPE, id(1).key));
        assert!(store.contains(SHARED_SCOPE, id(2).key));
        for byte in 3..=6 {
            assert!(!store.contains(SHARED_SCOPE, id(byte).key));
        }

        // Promoting beyond half the limit (3 pages) demotes the oldest protected record to Normal
        // without dropping it.
        store.set_tier_many(&[SHARED_SCOPE], &[id(7).key, id(8).key], EvictTier::Protected);
        assert!(store.contains(SHARED_SCOPE, id(1).key));
        assert!(store.contains(SHARED_SCOPE, id(2).key));
        assert!(store.contains(SHARED_SCOPE, id(7).key));
        assert!(store.contains(SHARED_SCOPE, id(8).key));

        // Reclaiming one page evicts the oldest remaining normal record (id(1) after demotion).
        assert_eq!(store.reclaim(page), page);
        assert!(!store.contains(SHARED_SCOPE, id(1).key));
        assert!(store.contains(SHARED_SCOPE, id(2).key));
        assert!(store.contains(SHARED_SCOPE, id(7).key));
        assert!(store.contains(SHARED_SCOPE, id(8).key));

        // Reclaiming two more pages clears the remaining normal records while protected survive.
        assert_eq!(store.reclaim(2 * page), 2 * page);
        assert!(!store.contains(SHARED_SCOPE, id(9).key));
        assert!(!store.contains(SHARED_SCOPE, id(10).key));
        assert!(store.contains(SHARED_SCOPE, id(2).key));
        assert!(store.contains(SHARED_SCOPE, id(7).key));
        assert!(store.contains(SHARED_SCOPE, id(8).key));

        // Full emergency reclaim still empties protected records completely.
        assert_eq!(store.reclaim(u64::MAX), 3 * page);
        assert_eq!(store.stats().bytes, 0);
        assert_eq!(store.stats().records, 0);
    }
}
