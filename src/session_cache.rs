//! Text session snapshots in the context store.
//!
//! A snapshot at `L` tokens is a key chain of 256-token attention records (the K/V, index,
//! latent and pool rows those tokens added) and one anchor (recurrent states, convolution
//! tails, unfinished blocks, PLE history and MTP head inputs at `L`). A block key covers the
//! weights, the snapshot identity of the session and every token before the block's end,
//! so prompts that share a prefix share its blocks. An anchor that does not fit in one
//! segment payload is split into parts keyed by their index.
//!
//! The text engine captures anchors at selected early canonical boundaries and at the start
//! of the last canonical chunk. Restore uses a chunk boundary of the new prompt and runs the
//! same remaining chunks, so its outputs match a prefill from zero bit for bit. Snapshots
//! exclude decoded rows because decode and prefill use different kernels.

use std::cell::Cell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::{self, File};
use std::mem::MaybeUninit;
use std::io;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

use crate::context_store::key::PreparedKeyDomain;
use crate::context_store::ring::{CaptureStatus, CaptureTicket, Enqueue, WriteBehindRing};
use crate::context_store::segment::{MAX_PAYLOAD_BYTES, Payload};
use crate::context_store::memory::{EvictTier, SHARED_SCOPE};
use crate::context_store::{
    BlockKey, BlockLease, CELL_BYTES, CellReadRequest, ContextStore, EphemeralStore, KeyDomain, MemoryStore,
    PayloadKind, RecordId,
};
use crate::deepseek41_loader::{PinnedShard, RegionDigest};
use crate::moss_lora::Sha256;
use crate::quant_config::{QuantSpec, Source};
use crate::text::{SNAPSHOT_BLOCK, SnapshotCell, SnapshotRecord, TextError, TextSession};

const DIALECT: &[u8] = b"vesperforge/session-snapshot/v4-nax";
const NAX_FP32_DIALECT: &[u8] = b"vesperforge/session-snapshot/v4-nax-fp32";
const NON_NAX_DIALECT: &[u8] = b"vesperforge/session-snapshot/v4-non-nax";
const ANCHOR_HEADER: usize = 8;
const QSA_CELLS_PER_LAYER: usize = 8;

/// Early canonical boundaries where diverging prompts can reuse the same anchor.
pub(crate) fn shared_prefix_boundary(end: usize) -> bool {
    matches!(end, 2048 | 4096)
}

unsafe extern "C" {
    fn vf_mlx_is_nax_available() -> bool;
    fn vf_mlx_use_nax_tf32() -> bool;
}

pub(crate) fn is_nax_available() -> bool {
    // SAFETY: vf_mlx_is_nax_available queries MLX Metal device capability without mutating state.
    unsafe { vf_mlx_is_nax_available() }
}

fn snapshot_dialect_for(nax_hw: bool, nax_tf32: bool) -> &'static [u8] {
    if !nax_hw {
        NON_NAX_DIALECT
    } else if nax_tf32 {
        DIALECT
    } else {
        NAX_FP32_DIALECT
    }
}

fn snapshot_dialect() -> &'static [u8] {
    static DIALECT_BYTES: OnceLock<&'static [u8]> = OnceLock::new();
    // SAFETY: vf_mlx_is_nax_available and vf_mlx_use_nax_tf32 query MLX Metal device
    // capability and TF32 config without mutating state.
    *DIALECT_BYTES.get_or_init(|| unsafe {
        snapshot_dialect_for(vf_mlx_is_nax_available(), vf_mlx_use_nax_tf32())
    })
}
/// Tiny 8-byte metadata record beside a ragged anchor recording how many leading tokens
/// reuse canonical block keys instead of re-exporting them under the ragged domain.
const RAGGED_META_PART: u64 = u64::MAX;
const RAGGED_META_BYTES: usize = 8;

/// A durable context store with its write-behind ring.
pub struct SessionCache {
    store: ContextStore,
    ring: WriteBehindRing,
    queued: Mutex<HashMap<(usize, BlockKey), CaptureTicket>>,
}

impl SessionCache {
    pub fn open(dir: &Path) -> io::Result<Self> {
        Self::new(ContextStore::open(dir)?)
    }

    pub fn new(store: ContextStore) -> io::Result<Self> {
        let ring = WriteBehindRing::new(store.clone())?;
        Ok(Self { store, ring, queued: Mutex::default() })
    }

    pub fn with_ring_capacity(store: ContextStore, ring_bytes: u64) -> io::Result<Self> {
        let ring = WriteBehindRing::with_capacity(store.clone(), ring_bytes)?;
        Ok(Self { store, ring, queued: Mutex::default() })
    }

    pub fn store(&self) -> &ContextStore {
        &self.store
    }

    pub fn ring(&self) -> &WriteBehindRing {
        &self.ring
    }

    /// Write every queued record, then close the ring.
    pub fn finish(self) -> io::Result<()> {
        self.ring.finish().map_err(|_| io::Error::other("the context writer panicked"))
    }
}

/// The records one request may read and write. A temporary scope writes only to its own
/// records and reads both its own and shared records.
#[derive(Clone)]
pub struct CacheScope {
    records: Records,
    /// Wait for ring space instead of skipping a record.
    wait_for_ring: bool,
    /// Optional deadline bounding `wait_for_ring` space waits.
    wait_deadline: Option<Instant>,
    /// Probe without touching, pinning or invalidating records.
    read_only: bool,
    /// Model-specific visual placeholder token IDs that must never enter pure-text snapshots.
    vision_pad_tokens: Vec<u32>,
}

/// Where the records of a scope live.
#[derive(Clone)]
enum Records {
    /// A context store directory with its write-behind ring, and an optional temporary store.
    Disk { cache: Arc<SessionCache>, ephemeral: Option<Arc<EphemeralStore>> },
    /// A bounded memory store and the scope inside it. [`SHARED_SCOPE`] is the shared scope.
    Memory { store: Arc<MemoryStore>, scope: u64 },
}

/// Keys of one checkpoint and one session identity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Domain {
    weights: [u8; 32],
    identity: Vec<u8>,
}

impl Domain {
    /// `identity` is [`TextSession::snapshot_identity`] of the sessions that share snapshots.
    pub fn new(weights: [u8; 32], identity: Vec<u8>) -> Self {
        Self { weights, identity }
    }

    /// Scope snapshot keys by both the source checkpoint digest and the model's effective
    /// post-load weight and precision digest.
    pub fn with_effective_weights(
        source_weights: [u8; 32],
        effective_weights: [u8; 32],
        identity: Vec<u8>,
    ) -> Self {
        let mut hasher = Sha256::new();
        hasher.update(b"vesperforge/domain-weights/v1\0");
        hasher.update(&source_weights);
        hasher.update(&effective_weights);
        Self { weights: hasher.finalize(), identity }
    }

    /// The weights digest that every key of this domain covers.
    pub fn weights(&self) -> [u8; 32] {
        self.weights
    }

    fn keys(&self) -> KeyDomain<'_> {
        self.keys_for_dialect(snapshot_dialect())
    }

    fn keys_for_dialect<'a>(&'a self, dialect: &'a [u8]) -> KeyDomain<'a> {
        KeyDomain { weights: self.weights, precision_plan: &self.identity, dialect }
    }

    fn prepared(&self) -> PreparedKeyDomain {
        self.keys().prepare()
    }

    /// Chained keys of the blocks that end at 256, 512, ... up to `end`.
    #[cfg(test)]
    fn blocks(&self, tokens: &[u32], end: usize) -> Vec<RecordId> {
        self.chain(tokens, end).blocks
    }

    #[cfg(test)]
    fn chain(&self, tokens: &[u32], end: usize) -> BlockChain {
        let mut chain = BlockChain::default();
        chain.extend_to(self, tokens, end);
        chain
    }

    fn anchor_with(prepared: &PreparedKeyDomain, parent: BlockKey, end: usize, part: u64) -> RecordId {
        let mut feature = [0; 32];
        feature[..8].copy_from_slice(&part.to_le_bytes());
        prepared
            .anchor(Some(parent), end as u64, &[], &[feature])
            .expect("aligned anchor keys are valid")
    }

    fn anchor(&self, parent: BlockKey, end: usize, part: u64) -> RecordId {
        Self::anchor_with(&self.prepared(), parent, end, part)
    }
}

/// Incrementally derived chain of 256-token attention block keys for one immutable prompt.
#[derive(Clone, Debug, Default)]
pub struct BlockChain {
    blocks: Vec<RecordId>,
    /// Lazily derived first-part keys of the anchors that end on each block.
    anchors: Vec<BlockKey>,
    /// Exact block keys selected by the last `store_parts` call (canonical or hybrid ragged).
    last_chain_keys: Vec<BlockKey>,
    /// Leading records of this prefill's export chain that a memory scope already stored.
    stored: usize,
    /// A memory scope evicted or could not fit a record of this prefill, so it stops capturing.
    abandoned: bool,
}

impl BlockChain {
    pub fn clear(&mut self) {
        self.blocks.clear();
        self.anchors.clear();
        self.last_chain_keys.clear();
        self.stored = 0;
        self.abandoned = false;
    }

    /// Return exported block keys in `[start, end)` from the last captured chain.
    pub fn exported_keys_range(&self, start: usize, end: usize) -> Vec<BlockKey> {
        if start >= end || end > self.last_chain_keys.len() {
            return Vec::new();
        }
        self.last_chain_keys[start..end].to_vec()
    }

    #[cfg(test)]
    pub(crate) fn keys_range(&self, start: usize, end: usize) -> Vec<BlockKey> {
        self.exported_keys_range(start, end)
    }

    pub fn extend_to(&mut self, domain: &Domain, tokens: &[u32], end: usize) -> &[RecordId] {
        let target = end / SNAPSHOT_BLOCK;
        if target < self.blocks.len() {
            self.blocks.truncate(target);
            self.anchors.truncate(target);
            self.stored = self.stored.min(target);
        }
        if target > self.blocks.len() {
            let keys = domain.prepared();
            let mut parent = self.blocks.last().map(|id| id.key);
            self.blocks.reserve(target - self.blocks.len());
            let start_idx = self.blocks.len();
            for block_idx in start_idx..target {
                let start = block_idx * SNAPSHOT_BLOCK;
                let stop = start + SNAPSHOT_BLOCK;
                let block: &[u32; SNAPSHOT_BLOCK] = tokens[start..stop].try_into().expect("exact chunk");
                let id = keys
                    .attention(parent, stop as u64, block, &[])
                    .expect("aligned block keys are valid");
                parent = Some(id.key);
                self.blocks.push(id);
            }
        }
        &self.blocks
    }

    fn ensure_anchors(&mut self, domain: &Domain) -> &[BlockKey] {
        if self.anchors.len() < self.blocks.len() {
            let keys = domain.prepared();
            self.anchors.reserve(self.blocks.len() - self.anchors.len());
            for block in &self.blocks[self.anchors.len()..] {
                self.anchors.push(Domain::anchor_with(&keys, block.key, block.end as usize, 0).key);
            }
        }
        &self.anchors
    }
}

/// Metadata of a restorable snapshot found by [`CacheScope::probe`] or
/// [`CacheScope::probe_ragged`]. Holding a plan keeps no block or anchor payload in memory
/// until [`CacheScope::load`] reads the winning candidate after admission.
#[derive(Clone, Debug)]
pub struct SnapshotPlan {
    pub end: usize,
    pub tip: BlockKey,
    /// Leading tokens whose attention blocks live under the canonical domain.
    pub canonical_prefix: usize,
    /// Keys of the blocks and anchors within `canonical_prefix`.
    canonical: Domain,
    domain: Domain,
    parent: BlockKey,
    blocks: Vec<BlockKey>,
    /// The first part key of the anchor that ends on each block.
    anchors: Vec<BlockKey>,
    /// Full prompt token count observed during `probe` / `probe_ragged`.
    prompt_tokens: usize,
}

/// Snapshot records queued to the disk write-behind ring and awaiting durability verification.
pub struct PendingDurableCapture {
    scope: CacheScope,
    plan: SnapshotPlan,
    tickets: Vec<CaptureTicket>,
}

impl PendingDurableCapture {
    /// Plan describing the queued blocks and anchor.
    pub fn plan(&self) -> &SnapshotPlan {
        &self.plan
    }

    /// Consume this handle and return the snapshot plan.
    pub fn into_plan(self) -> SnapshotPlan {
        self.plan
    }

    /// Wait until every queued record reaches disk durability before `deadline`.
    pub fn wait_durable_before(
        &self,
        deadline: Instant,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> bool {
        let Records::Disk { cache, .. } = &self.scope.records else {
            return false;
        };
        for ticket in &self.tickets {
            if cancel.is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Acquire)) {
                return false;
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if !cache.ring.wait_durable(ticket, remaining) {
                return false;
            }
        }
        !cancel.is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Acquire))
    }

    /// Wait for disk durability and verify every block and anchor record on disk before
    /// `deadline`. Returns `false` on timeout, verification failure, or cancellation.
    pub fn wait_and_verify_before(
        &self,
        deadline: Instant,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> bool {
        if !self.wait_durable_before(deadline, cancel) {
            return false;
        }
        self.scope.verify_durable_plan_inner(&self.plan, Some(deadline), cancel)
    }
}

impl SnapshotPlan {
    fn keys(&self) -> ChainKeys<'_> {
        ChainKeys {
            canonical: &self.canonical,
            canonical_blocks: self.canonical_prefix / SNAPSHOT_BLOCK,
            domain: &self.domain,
            parent: self.parent,
            blocks: &self.blocks,
            anchors: &self.anchors,
        }
    }
}

/// The keys of one snapshot chain. The first `canonical_blocks` blocks and the anchors that end
/// on them use `canonical`, the rest use `domain`. `parent` names the anchor at the end.
struct ChainKeys<'a> {
    canonical: &'a Domain,
    canonical_blocks: usize,
    domain: &'a Domain,
    parent: BlockKey,
    blocks: &'a [BlockKey],
    /// The first part key of the anchor that ends on each block.
    anchors: &'a [BlockKey],
}

impl ChainKeys<'_> {
    /// The anchor that ends on block `index`.
    fn anchor(&self, index: usize, part: u64) -> BlockKey {
        if part == 0 && let Some(&key) = self.anchors.get(index) {
            return key;
        }
        let domain = if index < self.canonical_blocks { self.canonical } else { self.domain };
        domain.anchor(self.blocks[index], (index + 1) * SNAPSHOT_BLOCK, part).key
    }

    /// The anchor at the end of the chain.
    fn tip(&self, part: u64) -> BlockKey {
        self.domain.anchor(self.parent, self.blocks.len() * SNAPSHOT_BLOCK, part).key
    }

    /// Whether `id` is a block of this chain or the first part or metadata of one of its anchors.
    fn holds(&self, id: &RecordId) -> bool {
        let end = id.end as usize;
        let Some(index) = (end / SNAPSHOT_BLOCK).checked_sub(1).filter(|&index| index < self.blocks.len()) else {
            return false;
        };
        match id.kind {
            PayloadKind::Attention => self.blocks[index] == id.key,
            PayloadKind::Anchor => {
                end.is_multiple_of(SNAPSHOT_BLOCK)
                    && [0, RAGGED_META_PART].into_iter().any(|part| {
                        self.anchor(index, part) == id.key
                            || (index + 1 == self.blocks.len() && self.tip(part) == id.key)
                    })
            }
        }
    }
}

/// A snapshot located in the store, ready to stream block by block into a session.
const DEFAULT_FALLBACK_RESIDENT_CAP_BYTES: u64 = 8 * 1024 * 1024 * 1024;

static INFLIGHT_RESIDENT_RESTORE_BYTES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Current resident restore bytes reserved across in-flight [`Restored`] handles.
pub fn inflight_resident_restore_bytes() -> u64 {
    INFLIGHT_RESIDENT_RESTORE_BYTES.load(std::sync::atomic::Ordering::Acquire)
}

#[derive(Debug)]
struct ResidentRestoreGuard {
    counter: &'static std::sync::atomic::AtomicU64,
    bytes: u64,
}

impl Drop for ResidentRestoreGuard {
    fn drop(&mut self) {
        if self.bytes > 0 {
            self.counter.fetch_sub(self.bytes, std::sync::atomic::Ordering::AcqRel);
        }
    }
}

/// Decide whether a QSA snapshot restore of `cold_kv_bytes` must fall back to paged mode.
/// Returns `false` for direct Resident restore when `cold_kv_bytes` fits within the tighter of
/// host available budget (after `host_reserve` and `reserved_inflight`) and MLX wired headroom
/// (after `metal_reserve` and `reserved_inflight`). Restore streams one block payload at a time
/// into buffers sized once from the anchor, so the reserves already hold the only margin.
pub fn should_use_paged_restore(
    cold_kv_bytes: u64,
    host_available: Option<u64>,
    metal_headroom: Option<u64>,
    reserved_inflight: u64,
    host_reserve: u64,
    metal_reserve: u64,
) -> bool {
    let host_budget = host_available
        .map(|avail| avail.saturating_sub(host_reserve).saturating_sub(reserved_inflight));
    let metal_budget = metal_headroom
        .map(|headroom| headroom.saturating_sub(metal_reserve).saturating_sub(reserved_inflight));
    let tight_budget = match (host_budget, metal_budget) {
        (Some(h), Some(m)) => h.min(m),
        (Some(h), None) => h,
        (None, Some(m)) => m,
        (None, None) => {
            return cold_kv_bytes
                .checked_add(reserved_inflight)
                .is_none_or(|total| total > DEFAULT_FALLBACK_RESIDENT_CAP_BYTES);
        }
    };
    cold_kv_bytes > tight_budget
}

/// Decide whether a live QSA prefill of `projected_cold_kv_bytes` must enable on-disk paging.
/// Never activates on non-disk scopes (`MemoryStore` or `NoContextStore`).
pub fn should_use_paged_prefill(
    disk_backed: bool,
    env_override: Option<bool>,
    projected_cold_kv_bytes: u64,
    host_available: Option<u64>,
    metal_headroom: Option<u64>,
    reserved_inflight: u64,
    host_reserve: u64,
    metal_reserve: u64,
) -> bool {
    if !disk_backed || projected_cold_kv_bytes == 0 {
        return false;
    }
    match env_override {
        Some(false) => false,
        Some(true) => true,
        None => should_use_paged_restore(
            projected_cold_kv_bytes,
            host_available,
            metal_headroom,
            reserved_inflight,
            host_reserve,
            metal_reserve,
        ),
    }
}

/// Host bytes a resident restore may count on from a `(reclaimable, pressure)` sample.
/// XNU warning or critical pressure leaves none.
fn restore_host_available(sample: Option<(u64, u64)>) -> Option<u64> {
    sample.map(|(available, pressure)| if pressure <= 1 { available } else { 0 })
}

fn try_reserve_resident_bytes(
    counter: &std::sync::atomic::AtomicU64,
    cold_kv_bytes: u64,
    host_available: Option<u64>,
    metal_headroom: Option<u64>,
    host_reserve: u64,
    metal_reserve: u64,
) -> bool {
    let mut current = counter.load(std::sync::atomic::Ordering::Acquire);
    loop {
        if should_use_paged_restore(
            cold_kv_bytes,
            host_available,
            metal_headroom,
            current,
            host_reserve,
            metal_reserve,
        ) {
            return false;
        }
        let Some(next) = current.checked_add(cold_kv_bytes) else {
            return false;
        };
        match counter.compare_exchange_weak(
            current,
            next,
            std::sync::atomic::Ordering::AcqRel,
            std::sync::atomic::Ordering::Acquire,
        ) {
            Ok(_) => return true,
            Err(observed) => current = observed,
        }
    }
}

pub struct Restored {
    pub end: usize,
    pub tip: BlockKey,
    /// Leading tokens whose attention blocks live under the canonical domain.
    pub canonical_prefix: usize,
    scope: CacheScope,
    block_keys: Vec<BlockKey>,
    resident_leases: Vec<BlockLease>,
    paging: Option<PagedFaultContext>,
    anchor: Vec<u8>,
    _resident_guard: Option<ResidentRestoreGuard>,
}

impl Restored {
    /// Number of 256-token blocks in this snapshot.
    pub fn block_count(&self) -> usize {
        self.block_keys.len()
    }

    /// Read one block record on demand. Paged blocks expose only their hot region.
    pub fn read_block(&self, index: usize) -> Option<Arc<Payload>> {
        if let Some(provider) = &self.paging {
            let lease = provider.lease_at(index)?;
            match lease.read_hot() {
                Ok(payload) => Some(Arc::new(payload)),
                Err(error) => {
                    if !self.scope.read_only && CacheScope::damaged(&error) {
                        self.scope.invalidate(&lease);
                    }
                    None
                }
            }
        } else if let Some(lease) = self.resident_leases.get(index) {
            match lease.read() {
                Ok(payload) => Some(Arc::new(payload)),
                Err(error) => {
                    if !self.scope.read_only && CacheScope::damaged(&error) {
                        self.scope.invalidate(lease);
                    }
                    None
                }
            }
        } else {
            let &key = self.block_keys.get(index)?;
            self.scope.read(key)
        }
    }

    pub fn anchor(&self) -> &[u8] {
        &self.anchor
    }

    /// Restore the snapshot by streaming one block at a time and start a prefill of the rest.
    /// Defaults to `live_promote = false` so callers that do not call `promote_qsa_cold`
    /// keep full-suffix dirty-page slot budgeting.
    pub fn start(&self, session: &mut TextSession<'_>, tokens: Vec<u32>) -> Result<(), TextError> {
        self.start_with_promotion(session, tokens, false, None, true)
    }

    /// Restore the snapshot strictly in monolithic resident mode without enabling live QSA paging.
    pub fn start_resident(
        &self,
        session: &mut TextSession<'_>,
        tokens: Vec<u32>,
    ) -> Result<(), TextError> {
        self.start_with_promotion(session, tokens, false, None, false)
    }

    /// Restore the snapshot for an engine lane that continuously promotes dirty QSA blocks to
    /// disk cold storage on each chunk boundary, sizing the pool to the chunk working set.
    pub fn start_live_paged(
        &self,
        session: &mut TextSession<'_>,
        tokens: Vec<u32>,
    ) -> Result<(), TextError> {
        self.start_with_promotion(session, tokens, true, None, true)
    }

    /// Restore the snapshot for a live-paged lane, locking the physical page pool to
    /// `forced_pages` when provided by admission.
    pub fn start_live_paged_with_pages(
        &self,
        session: &mut TextSession<'_>,
        tokens: Vec<u32>,
        forced_pages: Option<usize>,
    ) -> Result<(), TextError> {
        self.start_with_promotion(session, tokens, true, forced_pages, true)
    }

    fn start_with_promotion(
        &self,
        session: &mut TextSession<'_>,
        tokens: Vec<u32>,
        live_promote: bool,
        forced_pages: Option<usize>,
        allow_paging: bool,
    ) -> Result<(), TextError> {
        let block_count = self.block_keys.len();
        let paging = if allow_paging {
            self.paging.as_ref().map(PagedFaultContext::fork_for_session)
        } else {
            None
        };
        let live_promote = live_promote && allow_paging;
        let forced_pages = if allow_paging { forced_pages } else { None };
        if block_count > 1 && matches!(self.scope.records, Records::Disk { .. }) {
            // Bounded cap=2 sequential prefetch overlaps disk reads with native block staging
            // without holding the full snapshot in RAM.
            let (tx, rx) = std::sync::mpsc::sync_channel::<Option<Arc<Payload>>>(2);
            return std::thread::scope(|thread_scope| {
                thread_scope.spawn(move || {
                    for index in 0..block_count {
                        let payload = self.read_block(index);
                        if tx.send(payload).is_err() {
                            break;
                        }
                    }
                });
                let result = session.start_text_prefill_snapshot(
                    tokens,
                    self.end,
                    block_count,
                    &self.anchor,
                    paging,
                    live_promote,
                    forced_pages,
                    |index, stage| {
                        let payload = rx.recv().ok().flatten().ok_or_else(|| {
                            TextError::other(format!("failed to read snapshot block {index}"))
                        })?;
                        stage((*payload).as_ref())
                    },
                );
                drop(rx);
                result
            });
        }
        session.start_text_prefill_snapshot(
            tokens,
            self.end,
            block_count,
            &self.anchor,
            paging,
            live_promote,
            forced_pages,
            |index, stage| {
                let payload = self.read_block(index).ok_or_else(|| {
                    TextError::other(format!("failed to read snapshot block {index}"))
                })?;
                stage((*payload).as_ref())
                // `payload` drops here before the next block is read.
            },
        )
    }
}

#[derive(Clone)]
pub(crate) struct PagedFaultContext {
    scope: CacheScope,
    leases: Arc<RwLock<Vec<BlockLease>>>,
    cells_per_block: usize,
}

impl PagedFaultContext {
    pub(crate) fn new_live(scope: CacheScope, layers: usize) -> Self {
        Self {
            scope,
            leases: Arc::new(RwLock::new(Vec::new())),
            cells_per_block: layers * QSA_CELLS_PER_LAYER,
        }
    }

    fn with_leases(scope: CacheScope, leases: Vec<BlockLease>, cells_per_block: usize) -> Self {
        Self {
            scope,
            leases: Arc::new(RwLock::new(leases)),
            cells_per_block,
        }
    }

    pub(crate) fn layers(&self) -> usize {
        self.cells_per_block / QSA_CELLS_PER_LAYER
    }

    pub(crate) fn can_persist_cold_blocks(&self) -> bool {
        self.scope.can_persist_cold_blocks()
    }

    /// Create an independent lease list copy so reusing one `Restored` handle across sessions
    /// never shares mutable appended suffix leases.
    pub(crate) fn fork_for_session(&self) -> Self {
        let leases = self.leases.read().map(|guard| guard.clone()).unwrap_or_default();
        Self {
            scope: self.scope.clone(),
            leases: Arc::new(RwLock::new(leases)),
            cells_per_block: self.cells_per_block,
        }
    }

    pub(crate) fn lease_at(&self, index: usize) -> Option<BlockLease> {
        self.leases.read().ok()?.get(index).cloned()
    }

    #[cfg(test)]
    pub(crate) fn lease_len(&self) -> usize {
        self.leases.read().map_or(0, |guard| guard.len())
    }

    pub(crate) fn append_leases(&self, expected_start: usize, new_leases: Vec<BlockLease>) -> bool {
        let Ok(mut guard) = self.leases.write() else {
            return false;
        };
        if guard.len() != expected_start {
            return false;
        }
        if new_leases.iter().any(|lease| lease.cell_count().ok() != Some(self.cells_per_block)) {
            return false;
        }
        guard.extend(new_leases);
        true
    }

    pub(crate) fn truncate_leases(&self, len: usize) {
        if let Ok(mut guard) = self.leases.write() {
            guard.truncate(len);
        }
    }

    fn read_into(&self, cells: &[SnapshotCell], outputs: Vec<&mut [MaybeUninit<u8>]>) -> bool {
        let Ok(guard) = self.leases.read() else {
            return false;
        };
        let requests = cells.iter().map(|cell| {
            let lease = guard.get(cell.block_index as usize)?;
            let index = cell.cell_index as usize;
            (index < self.cells_per_block).then_some(CellReadRequest { lease, index })
        }).collect::<Option<Vec<_>>>();
        let Some(requests) = requests else { return false };
        self.scope.read_cells_into(&requests, outputs)
    }
}

pub(crate) unsafe extern "C" fn fault_snapshot_cells(
    context: *mut c_void,
    cells: *const SnapshotCell,
    count: usize,
    outputs: *const *mut u8,
) -> bool {
    if count == 0 {
        return true;
    }
    if context.is_null() || cells.is_null() || outputs.is_null() {
        return false;
    }
    std::panic::catch_unwind(|| {
        // SAFETY: The native owner keeps the provider alive. Pool supplies count
        // requests and distinct writable CELL_BYTES buffers for this call.
        let provider = unsafe { &*context.cast::<PagedFaultContext>() };
        let requests = unsafe { std::slice::from_raw_parts(cells, count) };
        let outputs = unsafe { std::slice::from_raw_parts(outputs, count) };
        if outputs.iter().any(|ptr| ptr.is_null()) {
            return false;
        }
        // SAFETY: each native cell buffer is unique, writable and may be uninitialized.
        let destinations = outputs.iter().map(|&ptr| unsafe {
            std::slice::from_raw_parts_mut(ptr.cast::<MaybeUninit<u8>>(), CELL_BYTES)
        }).collect();
        provider.read_into(requests, destinations)
    }).unwrap_or(false)
}

pub(crate) unsafe extern "C" fn drop_snapshot_context(context: *mut c_void) {
    if context.is_null() {
        return;
    }
    let _ = std::panic::catch_unwind(|| {
        // SAFETY: Native invokes this once for the Box transferred on import.
        drop(unsafe { Box::from_raw(context.cast::<PagedFaultContext>()) });
    });
}

impl CacheScope {
    fn with_records(records: Records) -> Self {
        Self {
            records,
            wait_for_ring: false,
            wait_deadline: None,
            read_only: false,
            vision_pad_tokens: Vec::new(),
        }
    }

    pub fn durable(cache: Arc<SessionCache>) -> Self {
        Self::with_records(Records::Disk { cache, ephemeral: None })
    }

    pub fn ephemeral(cache: Arc<SessionCache>, store: Arc<EphemeralStore>) -> Self {
        Self::with_records(Records::Disk { cache, ephemeral: Some(store) })
    }

    /// The shared records of a memory store.
    pub fn memory(store: Arc<MemoryStore>) -> Self {
        Self::with_records(Records::Memory { store, scope: SHARED_SCOPE })
    }

    /// A temporary scope of a memory store from [`MemoryStore::open_scope`]. It writes only its
    /// own records and reads both its own and the shared records.
    pub fn memory_scope(store: Arc<MemoryStore>, scope: u64) -> Self {
        Self::with_records(Records::Memory { store, scope })
    }

    /// The scopes a memory read checks, own records first.
    fn memory_scopes(scope: u64) -> impl Iterator<Item = u64> {
        std::iter::once(scope).chain((scope != SHARED_SCOPE).then_some(SHARED_SCOPE))
    }

    /// Configure model-specific visual placeholder token IDs (`image_pad`, `video_pad`) so any
    /// sequence containing them is structurally excluded from snapshot probe and store.
    pub fn with_vision_pad_tokens(mut self, tokens: impl Into<Vec<u32>>) -> Self {
        self.vision_pad_tokens = tokens.into();
        self
    }

    fn has_vision_pad(&self, tokens: &[u32]) -> bool {
        !self.vision_pad_tokens.is_empty()
            && tokens.iter().any(|id| self.vision_pad_tokens.contains(id))
    }

    /// Wait for the writer to free ring space instead of skipping a record, so an offline
    /// run keeps every snapshot it exports. A server scope never waits.
    pub fn waiting_for_ring(mut self) -> Self {
        self.wait_for_ring = true;
        self
    }

    /// Locate snapshots without touching, pinning or invalidating any record, so a request
    /// that only asks what it could reuse leaves collection and later restores unchanged.
    /// [`probe`](Self::probe) and [`probe_ragged`](Self::probe_ragged) choose the same plan
    /// as on a normal scope. A damaged record reads as a miss and stays indexed.
    pub fn read_only(mut self) -> Self {
        self.read_only = true;
        self
    }

    /// Verify that every attention block, ragged metadata record, and anchor part of `plan`
    /// is present in the disk store and passes a real disk read and integrity check.
    pub fn verify_durable_plan(&self, plan: &SnapshotPlan) -> bool {
        self.verify_durable_plan_inner(plan, None, None)
    }

    /// Like [`verify_durable_plan`](Self::verify_durable_plan), aborting if `deadline` elapses.
    pub fn verify_durable_plan_before(&self, plan: &SnapshotPlan, deadline: Instant) -> bool {
        self.verify_durable_plan_inner(plan, Some(deadline), None)
    }

    fn verify_durable_plan_inner(
        &self,
        plan: &SnapshotPlan,
        deadline: Option<Instant>,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> bool {
        let Records::Disk { cache, ephemeral } = &self.records else {
            return false;
        };
        if !self.can_persist_cold_blocks() || plan.blocks.is_empty() {
            return false;
        }
        let read_verified = |key: BlockKey| -> Option<Arc<Payload>> {
            if cancel.is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Acquire)) {
                return None;
            }
            if deadline.is_some_and(|limit| Instant::now() >= limit) {
                return None;
            }
            if let Some(store) = ephemeral {
                if let Ok(Some(payload)) = store.restore(key) {
                    return Some(payload);
                }
            }
            cache.store.restore(key).ok().flatten()
        };
        for &key in &plan.blocks {
            if read_verified(key).is_none() {
                return false;
            }
        }
        if plan.domain != plan.canonical && plan.canonical_prefix > 0 {
            let meta_key = plan.domain.anchor(plan.parent, plan.end, RAGGED_META_PART).key;
            if read_verified(meta_key).is_none() {
                return false;
            }
        }
        let parts = {
            let Some(first) = read_verified(plan.tip) else {
                return false;
            };
            let bytes: &[u8] = (*first).as_ref();
            let Some(parts) = bytes
                .get(..ANCHOR_HEADER)
                .and_then(|head| head.try_into().ok())
                .map(u64::from_le_bytes)
            else {
                return false;
            };
            parts
        };
        if parts == 0 {
            return false;
        }
        for part in 1..parts {
            let part_key = plan.domain.anchor(plan.parent, plan.end, part).key;
            if read_verified(part_key).is_none() {
                return false;
            }
        }
        if cancel.is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Acquire)) {
            return false;
        }
        if deadline.is_some_and(|limit| Instant::now() > limit) {
            return false;
        }
        self.refresh(&plan.keys());
        true
    }

    fn target(&self) -> usize {
        match &self.records {
            Records::Disk { ephemeral, .. } => ephemeral.as_ref().map_or(0, |store| Arc::as_ptr(store) as usize),
            Records::Memory { scope, .. } => *scope as usize,
        }
    }

    /// True when this scope writes to an on-disk `ContextStore` segment.
    pub fn is_disk_backed(&self) -> bool {
        matches!(self.records, Records::Disk { .. })
    }

    /// True when this scope can persist cold QSA blocks to on-disk segments.
    /// Excludes `MemoryStore`, `read_only`, and `EphemeralColdPolicy::MemoryOnly` scopes
    /// without locking the write-behind ring queue.
    pub fn can_persist_cold_blocks(&self) -> bool {
        if self.read_only {
            return false;
        }
        match &self.records {
            Records::Disk { cache, ephemeral } => {
                if let Some(store) = ephemeral
                    && !store.persists_cold()
                {
                    return false;
                }
                cache.ring.capacity_bytes() > 0
            }
            Records::Memory { .. } => false,
        }
    }

    /// Decide whether a live QSA prefill of `projected_cold_kv_bytes` should enable on-disk paging.
    pub fn should_use_paged_prefill(&self, projected_cold_kv_bytes: u64) -> bool {
        if !self.can_persist_cold_blocks() || projected_cold_kv_bytes == 0 {
            return false;
        }
        let env_override = match std::env::var("VESPERFORGE_QSA_PAGED").as_deref() {
            Ok("0") => Some(false),
            Ok("1") => Some(true),
            _ => None,
        };
        if let Some(forced) = env_override {
            return forced;
        }
        let host_available = restore_host_available(crate::bench_memory::live_memory_pressure());
        let metal = crate::bench_memory::live_metal_headroom();
        let rec = metal.map_or(0, |(_, rec)| rec);
        let watermark = crate::engram_stream::low_watermark_bytes(rec);
        let host_reserve = crate::load_policy::scaled_host_reserve(rec).max(watermark);
        let metal_headroom = metal.map(|(used, recommended)| recommended.saturating_sub(used));
        let inflight = INFLIGHT_RESIDENT_RESTORE_BYTES.load(std::sync::atomic::Ordering::Acquire);
        should_use_paged_prefill(
            true,
            None,
            projected_cold_kv_bytes,
            host_available,
            metal_headroom,
            inflight,
            host_reserve,
            watermark,
        )
    }

    /// Acquire durable leases for the longest already-persisted contiguous prefix of `keys`
    /// without blocking on the write-behind ring.
    pub fn try_lease_contiguous_prefix(&self, keys: &[BlockKey]) -> Vec<BlockLease> {
        if !self.can_persist_cold_blocks() {
            return Vec::new();
        }
        let mut leased = Vec::with_capacity(keys.len());
        for &key in keys {
            let Some(lease) = self.lease(key) else {
                break;
            };
            leased.push(lease);
        }
        leased
    }

    /// Lease persisted blocks for cold promotion.
    /// In online non-blocking mode (`!self.wait_for_ring`), never waits on the ring and returns
    /// only the contiguous prefix already persisted on disk. In offline mode (`self.wait_for_ring`),
    /// drains the ring only when some keys are not yet persisted.
    pub fn flush_and_lease_blocks(&self, keys: &[BlockKey]) -> Option<Vec<BlockLease>> {
        if !self.can_persist_cold_blocks() {
            return None;
        }
        if keys.is_empty() {
            return Some(Vec::new());
        }
        let leased = self.try_lease_contiguous_prefix(keys);
        if leased.len() == keys.len() {
            return Some(leased);
        }
        if !self.wait_for_ring {
            return (!leased.is_empty()).then_some(leased);
        }
        let Records::Disk { cache, .. } = &self.records else {
            return None;
        };
        let capacity = usize::try_from(cache.ring.capacity_bytes()).ok()?;
        if !cache.ring.wait_for_space(capacity) {
            return None;
        }
        keys.iter().map(|&key| self.lease(key)).collect()
    }

    /// Pin an indexed block for hot and cell reads in this request's scope.
    pub fn lease(&self, key: BlockKey) -> Option<BlockLease> {
        match &self.records {
            Records::Disk { cache, ephemeral } => ephemeral
                .as_ref()
                .and_then(|store| store.lease(key))
                .or_else(|| cache.store.lease(key)),
            Records::Memory { store, scope } => {
                Self::memory_scopes(*scope).find_map(|scope| store.lease(scope, key))
            }
        }
    }

    /// Invalidate the exact record behind a durable or connection-scoped lease.
    pub fn invalidate(&self, lease: &BlockLease) {
        match &self.records {
            Records::Disk { cache, ephemeral } => {
                if let Some(store) = ephemeral {
                    store.invalidate(lease);
                }
                cache.store.invalidate(lease);
            }
            Records::Memory { store, .. } => store.invalidate_lease(lease),
        }
    }

    fn read_cells_into(
        &self,
        requests: &[CellReadRequest<'_>],
        outputs: Vec<&mut [MaybeUninit<u8>]>,
    ) -> bool {
        let cells = BlockLease::read_cells_into(requests, outputs);
        for (request, result) in requests.iter().zip(&cells) {
            if result.as_ref().is_err_and(|error| Self::damaged(error)) {
                self.invalidate(request.lease);
            }
        }
        cells.into_iter().all(|result| result.is_ok())
    }

    fn damaged(error: &io::Error) -> bool {
        matches!(error.kind(), io::ErrorKind::InvalidData | io::ErrorKind::UnexpectedEof)
    }

    /// Queue a hot region followed by contiguous cells in this request's scope.
    pub fn try_enqueue_paged(
        &self,
        id: RecordId,
        bytes: &[u8],
        cell_count: usize,
        ticket: &CaptureTicket,
    ) -> Enqueue {
        self.try_enqueue_after(id, bytes, cell_count, ticket, &[])
    }

    /// Queue a hot region followed by contiguous cells in this request's scope. The record is
    /// never written when a ticket in `requires` failed.
    fn try_enqueue_after(
        &self,
        id: RecordId,
        bytes: &[u8],
        cell_count: usize,
        ticket: &CaptureTicket,
        requires: &[CaptureTicket],
    ) -> Enqueue {
        match &self.records {
            Records::Disk { cache, ephemeral: Some(store) } => {
                cache.ring.try_enqueue_ephemeral_paged_after(store, id, bytes, cell_count, ticket, requires)
            }
            Records::Disk { cache, ephemeral: None } => {
                cache.ring.try_enqueue_paged_after(id, bytes, cell_count, ticket, requires)
            }
            // Memory records are stored at capture time by `enqueue`.
            Records::Memory { .. } => Enqueue::Closed,
        }
    }

    fn present(&self, key: BlockKey) -> bool {
        match &self.records {
            Records::Disk { cache, ephemeral } => {
                ephemeral.as_ref().is_some_and(|store| store.contains(key))
                    || if self.read_only { cache.store.indexed(key) } else { cache.store.contains(key) }
            }
            Records::Memory { store, scope } => {
                Self::memory_scopes(*scope).any(|scope| store.contains(scope, key))
            }
        }
    }

    fn read(&self, key: BlockKey) -> Option<Arc<Payload>> {
        let (cache, ephemeral) = match &self.records {
            Records::Disk { cache, ephemeral } => (cache, ephemeral),
            Records::Memory { store, scope } => {
                return Self::memory_scopes(*scope).find_map(|scope| {
                    if self.read_only { store.peek(scope, key) } else { store.restore(scope, key) }
                });
            }
        };
        if self.read_only {
            return ephemeral.as_ref().and_then(|store| store.peek(key))
                .or_else(|| cache.store.peek(key))
                .map(Arc::new);
        }
        if let Some(store) = ephemeral
            && let Ok(Some(payload)) = store.restore(key)
        {
            return Some(payload);
        }
        cache.store.restore(key).ok().flatten()
    }

    /// Refresh a used memory chain. Reclaim older anchors first when the chain has both a newer
    /// snapshot and a fallback. Keep early shared prefix anchors and the deepest canonical
    /// anchor of a ragged chain with their blocks. Reclaim the remaining records from the
    /// deepest snapshot toward the root so deeper snapshots never outlive their blocks.
    fn refresh(&self, chain: &ChainKeys<'_>) {
        let Records::Memory { store, scope } = &self.records else { return };
        if self.read_only {
            return;
        }
        let scopes: Vec<u64> = Self::memory_scopes(*scope).collect();
        let count = chain.blocks.len();
        // Anchor slots from the deepest: `None` ends the chain, `Some(index)` ends on a block.
        let slots: Vec<Option<usize>> = std::iter::once(None).chain((0..count).rev().map(Some)).collect();
        let key = |slot: Option<usize>, part| slot.map_or_else(|| chain.tip(part), |index| chain.anchor(index, part));
        let firsts: Vec<BlockKey> = slots.iter().map(|&slot| key(slot, 0)).collect();
        let tip = firsts[0];
        let mut found = store.peek_many(&scopes, &firsts).into_iter();
        let mut keys = Vec::with_capacity(2 * count + 1);
        let mut older_anchors = Vec::new();
        let mut recent_anchors = 0;
        let mut kept_canonical = false;
        let mut push_anchor = |keys: &mut Vec<BlockKey>, slot: Option<usize>| {
            let Some(Some(first)) = found.next() else { return };
            if slot.is_some_and(|index| chain.anchor(index, 0) == tip) {
                return;
            }
            let end = slot.map_or(count, |index| index + 1) * SNAPSHOT_BLOCK;
            let early_shared = shared_prefix_boundary(end);
            let canonical_fallback = chain.canonical != chain.domain
                && slot.is_some_and(|index| index < chain.canonical_blocks)
                && !std::mem::replace(&mut kept_canonical, true);
            let destination = if early_shared || canonical_fallback || recent_anchors < 2 {
                keys
            } else {
                &mut older_anchors
            };
            recent_anchors += usize::from(!early_shared);
            let bytes: &[u8] = (*first).as_ref();
            let parts = bytes.get(..ANCHOR_HEADER).map_or(1, |head| u64::from_le_bytes(head.try_into().unwrap()));
            destination.extend([0, RAGGED_META_PART].into_iter().chain(1..parts).map(|part| key(slot, part)));
        };
        push_anchor(&mut keys, None);
        for index in (0..count).rev() {
            push_anchor(&mut keys, Some(index));
            keys.push(chain.blocks[index]);
        }
        store.set_tier_many(&scopes, &older_anchors, EvictTier::Normal);
        store.set_tier_many(&scopes, &keys, EvictTier::Protected);
    }

    /// Locate the deepest canonical snapshot of `tokens` that ends at one of `boundaries`
    /// without reading any block or anchor payload bytes.
    pub fn probe(&self, domain: &Domain, tokens: &[u32], boundaries: &[usize]) -> Option<SnapshotPlan> {
        let mut chain = BlockChain::default();
        self.probe_with_chain(domain, &mut chain, tokens, boundaries)
    }

    /// Variant of [`Self::probe`] that reuses caller-owned [`BlockChain`] hashes across probes
    /// of the same immutable prompt and domain.
    pub fn probe_with_chain(
        &self,
        domain: &Domain,
        chain: &mut BlockChain,
        tokens: &[u32],
        boundaries: &[usize],
    ) -> Option<SnapshotPlan> {
        if self.has_vision_pad(tokens) {
            return None;
        }
        let deepest = *boundaries.iter().max()?;
        chain.extend_to(domain, tokens, deepest);
        let prepared = domain.prepared();
        let memory = matches!(self.records, Records::Memory { .. });
        let mut ends = boundaries.to_vec();
        ends.sort_unstable_by(|a, b| b.cmp(a));
        let (end, n, parent, tip) = ends.into_iter().find_map(|end| {
            let n = end / SNAPSHOT_BLOCK;
            let slice = &chain.blocks[..n];
            let parent = slice.last()?.key;
            let tip = Domain::anchor_with(&prepared, parent, end, 0).key;
            if !self.present(tip) || !slice.iter().all(|block| self.present(block.key)) {
                return None;
            }
            Some((end, n, parent, tip))
        })?;
        let anchors = if memory {
            chain.ensure_anchors(domain)[..n].to_vec()
        } else {
            Vec::new()
        };
        let plan = SnapshotPlan {
            end,
            tip,
            canonical_prefix: end,
            canonical: domain.clone(),
            domain: domain.clone(),
            parent,
            blocks: chain.blocks[..n].iter().map(|block| block.key).collect(),
            anchors,
            prompt_tokens: tokens.len().max(end),
        };
        // A hit is about to be used. Admission may reclaim records before the load.
        self.refresh(&plan.keys());
        Some(plan)
    }

    /// Locate the deepest ragged snapshot of `tokens` that ends at one of `boundaries`,
    /// resolving any leading canonical prefix blocks from the 8-byte metadata record without
    /// reading block or anchor payload bytes.
    pub fn probe_ragged(
        &self,
        canonical: &Domain,
        ragged: &Domain,
        tokens: &[u32],
        boundaries: &[usize],
    ) -> Option<SnapshotPlan> {
        let mut canonical_chain = BlockChain::default();
        let mut ragged_chain = BlockChain::default();
        self.probe_ragged_with_chains(
            canonical,
            ragged,
            &mut canonical_chain,
            &mut ragged_chain,
            tokens,
            boundaries,
        )
    }

    /// Variant of [`Self::probe_ragged`] that reuses caller-owned [`BlockChain`] hashes across
    /// probes of the same immutable prompt and domains.
    pub fn probe_ragged_with_chains(
        &self,
        canonical: &Domain,
        ragged: &Domain,
        canonical_chain: &mut BlockChain,
        ragged_chain: &mut BlockChain,
        tokens: &[u32],
        boundaries: &[usize],
    ) -> Option<SnapshotPlan> {
        if self.has_vision_pad(tokens) {
            return None;
        }
        let deepest = *boundaries.iter().max()?;
        ragged_chain.extend_to(ragged, tokens, deepest);
        let ragged_prepared = ragged.prepared();
        let memory = matches!(self.records, Records::Memory { .. });
        let mut ends = boundaries.to_vec();
        ends.sort_unstable_by(|a, b| b.cmp(a));
        let (end, n, c_blocks, parent, tip, blocks) = ends.into_iter().find_map(|end| {
            let n = end / SNAPSHOT_BLOCK;
            let parent = ragged_chain.blocks[..n].last()?.key;
            let tip = Domain::anchor_with(&ragged_prepared, parent, end, 0).key;
            if !self.present(tip) {
                return None;
            }
            let canonical_prefix = self.read_ragged_prefix(ragged, parent, end)?;
            if canonical_prefix > end || !canonical_prefix.is_multiple_of(SNAPSHOT_BLOCK) {
                return None;
            }
            let c_blocks = canonical_prefix / SNAPSHOT_BLOCK;
            let hybrid = |c_blocks: usize, c_chain: &BlockChain| {
                let blocks: Vec<BlockKey> = c_chain.blocks[..c_blocks]
                    .iter()
                    .chain(&ragged_chain.blocks[c_blocks..n])
                    .map(|block| block.key)
                    .collect();
                blocks.iter().all(|&key| self.present(key)).then_some((end, n, c_blocks, parent, tip, blocks))
            };
            if c_blocks > 0 {
                canonical_chain.extend_to(canonical, tokens, deepest);
                if let Some(found) = hybrid(c_blocks, canonical_chain) {
                    return Some(found);
                }
            }
            hybrid(0, ragged_chain)
        })?;
        let anchors = if memory {
            let r_anchors = ragged_chain.ensure_anchors(ragged);
            if c_blocks > 0 {
                let c_anchors = canonical_chain.ensure_anchors(canonical);
                [&c_anchors[..c_blocks], &r_anchors[c_blocks..n]].concat()
            } else {
                r_anchors[..n].to_vec()
            }
        } else {
            Vec::new()
        };
        let plan = SnapshotPlan {
            end,
            tip,
            canonical_prefix: c_blocks * SNAPSHOT_BLOCK,
            canonical: canonical.clone(),
            domain: ragged.clone(),
            parent,
            blocks,
            anchors,
            prompt_tokens: tokens.len().max(end),
        };
        // A hit is about to be used. Admission may reclaim records before the load.
        self.refresh(&plan.keys());
        Some(plan)
    }

    fn read_ragged_prefix(&self, ragged: &Domain, parent: BlockKey, end: usize) -> Option<usize> {
        let key = ragged.anchor(parent, end, RAGGED_META_PART).key;
        if !self.present(key) {
            return Some(0);
        }
        let payload = self.read(key)?;
        let bytes: &[u8] = (*payload).as_ref();
        if bytes.len() != RAGGED_META_BYTES {
            return None;
        }
        let raw = u64::from_le_bytes(bytes.try_into().ok()?);
        usize::try_from(raw).ok()
    }

    /// Read the anchor and prepare a streaming handle for a snapshot previously located with
    /// [`probe`] or [`probe_ragged`].
    pub fn load(&self, plan: &SnapshotPlan) -> Option<Restored> {
        self.load_for_prompt(plan, plan.prompt_tokens)
    }

    /// Read the anchor and force paged restore metadata when the snapshot blocks are pageable.
    pub fn load_paged(&self, plan: &SnapshotPlan) -> Option<Restored> {
        self.load_with_paging_for_prompt(plan, Some(true), plan.prompt_tokens)
    }

    /// Read the anchor in resident mode without attaching a paged fault provider.
    pub fn load_resident(&self, plan: &SnapshotPlan) -> Option<Restored> {
        self.load_with_paging_for_prompt(plan, Some(false), plan.prompt_tokens)
    }

    /// Read the anchor and prepare a streaming handle while sizing paging admission against
    /// `total_prompt_tokens` so short prefix hits on long prompts enter paged mode immediately.
    pub fn load_for_prompt(&self, plan: &SnapshotPlan, total_prompt_tokens: usize) -> Option<Restored> {
        // Set VESPERFORGE_QSA_PAGED=0 or 1 to force resident or paged restore.
        let paged = match std::env::var("VESPERFORGE_QSA_PAGED").as_deref() {
            Ok("0") => Some(false),
            Ok("1") => Some(true),
            _ => None,
        };
        self.load_with_paging_for_prompt(plan, paged, total_prompt_tokens)
    }

    #[cfg(test)]
    fn load_with_paging(&self, plan: &SnapshotPlan, paged: Option<bool>) -> Option<Restored> {
        self.load_with_paging_for_prompt(plan, paged, plan.prompt_tokens)
    }

    fn load_with_paging_for_prompt(
        &self,
        plan: &SnapshotPlan,
        paged: Option<bool>,
        total_prompt_tokens: usize,
    ) -> Option<Restored> {
        let anchor = self.read_anchor(&plan.domain, plan.parent, plan.end)?;
        let disk_backed = matches!(self.records, Records::Disk { .. });
        let mut resident_guard = None;
        let mut resident_leases = Vec::new();
        let paging = if paged != Some(false) {
            let leases = plan.blocks.iter().map(|&key| self.lease(key)).collect::<Option<Vec<_>>>()?;
            let cells_per_block = leases.first()?.cell_count().ok()?;
            let pageable = cells_per_block > 0
                && cells_per_block.is_multiple_of(QSA_CELLS_PER_LAYER)
                && leases.iter().all(|lease| lease.cell_count().ok() == Some(cells_per_block));
            if !pageable {
                if disk_backed {
                    resident_leases = leases;
                }
                None
            } else if paged == Some(true) {
                Some(PagedFaultContext::with_leases(self.clone(), leases, cells_per_block))
            } else {
                let prefix_blocks = plan.blocks.len() as u64;
                let total_blocks = if self.can_persist_cold_blocks() {
                    ((total_prompt_tokens / SNAPSHOT_BLOCK) as u64).max(prefix_blocks)
                } else {
                    prefix_blocks
                };
                let projected_cold_kv_bytes =
                    total_blocks * cells_per_block as u64 * CELL_BYTES as u64;
                let host_available = restore_host_available(crate::bench_memory::live_memory_pressure());
                let metal = crate::bench_memory::live_metal_headroom();
                let rec = metal.map_or(0, |(_, rec)| rec);
                let watermark = crate::engram_stream::low_watermark_bytes(rec);
                let host_reserve = crate::load_policy::scaled_host_reserve(rec).max(watermark);
                let metal_headroom = metal.map(|(used, recommended)| recommended.saturating_sub(used));
                if try_reserve_resident_bytes(
                    &INFLIGHT_RESIDENT_RESTORE_BYTES,
                    projected_cold_kv_bytes,
                    host_available,
                    metal_headroom,
                    host_reserve,
                    watermark,
                ) {
                    resident_guard = Some(ResidentRestoreGuard {
                        counter: &INFLIGHT_RESIDENT_RESTORE_BYTES,
                        bytes: projected_cold_kv_bytes,
                    });
                    if disk_backed {
                        resident_leases = leases;
                    }
                    None
                } else {
                    Some(PagedFaultContext::with_leases(self.clone(), leases, cells_per_block))
                }
            }
        } else {
            if disk_backed {
                resident_leases =
                    plan.blocks.iter().map(|&key| self.lease(key)).collect::<Option<Vec<_>>>()?;
            }
            None
        };
        if paging.is_none()
            && resident_leases.is_empty()
            && !plan.blocks.iter().all(|&key| self.present(key))
        {
            return None;
        }
        self.refresh(&plan.keys());
        Some(Restored {
            end: plan.end,
            tip: plan.tip,
            canonical_prefix: plan.canonical_prefix,
            scope: self.clone(),
            block_keys: plan.blocks.clone(),
            resident_leases,
            paging,
            anchor,
            _resident_guard: resident_guard,
        })
    }

    /// Read the deepest snapshot of `tokens` that ends at one of `boundaries`.
    pub fn find(&self, domain: &Domain, tokens: &[u32], boundaries: &[usize]) -> Option<Restored> {
        let plan = self.probe(domain, tokens, boundaries)?;
        self.load(&plan)
    }

    fn anchor_parts(&self, domain: &Domain, parent: BlockKey, end: usize) -> Option<(Arc<Payload>, u64)> {
        let first = self.read(domain.anchor(parent, end, 0).key)?;
        let bytes: &[u8] = (*first).as_ref();
        let parts = u64::from_le_bytes(bytes.get(..ANCHOR_HEADER)?.try_into().ok()?);
        (parts > 0).then_some((first, parts))
    }

    fn read_anchor(&self, domain: &Domain, parent: BlockKey, end: usize) -> Option<Vec<u8>> {
        let (first, parts) = self.anchor_parts(domain, parent, end)?;
        let bytes: &[u8] = (*first).as_ref();
        let mut anchor = bytes[ANCHOR_HEADER..].to_vec();
        for part in 1..parts {
            let Some(part) = self.read(domain.anchor(parent, end, part).key) else {
                // A memory store can evict one part alone. Dropping the first part lets the
                // next capture write the anchor again.
                if matches!(self.records, Records::Memory { .. })
                    && !self.read_only
                    && let Some(lease) = self.lease(domain.anchor(parent, end, 0).key)
                {
                    self.invalidate(&lease);
                }
                return None;
            };
            anchor.extend_from_slice((*part).as_ref());
        }
        Some(anchor)
    }

    /// At every 256-aligned chunk boundary of a running text prefill, queue any attention blocks
    /// this scope lacks so long prefills stream into the write-behind ring chunk by chunk without
    /// overflowing it at the end. At the start of the last chunk, also queue the anchor and return
    /// its key once every record of the snapshot is stored or queued. A full ring skips without
    /// blocking. A changed streamed weight file is an error.
    pub fn capture(
        &self,
        domain: &Domain,
        session: &mut TextSession<'_>,
        tokens: &[u32],
    ) -> Result<Option<BlockKey>, TextError> {
        let Some((_, anchor)) = session.snapshot_boundary() else { return Ok(None) };
        let tip = self.capture_at(domain, None, session, tokens, anchor)?;
        Ok(tip.filter(|_| anchor))
    }

    /// Incremental variant of [`Self::capture`] that extends `chain` across chunk boundaries
    /// instead of rehashing the full prefix on every 256-token step.
    pub fn capture_with_chain(
        &self,
        domain: &Domain,
        chain: &mut BlockChain,
        session: &mut TextSession<'_>,
        tokens: &[u32],
    ) -> Result<Option<BlockKey>, TextError> {
        let Some((_, anchor)) = session.snapshot_boundary() else { return Ok(None) };
        let tip = self.capture_at_with_chains(domain, Some(chain), None, session, tokens, anchor)?;
        Ok(tip.filter(|_| anchor))
    }

    /// Export blocks (and, when `write_anchor` is set, the anchor) at the current snapshot
    /// boundary. When `canonical` is `Some((canonical_domain, prefix_tokens))`, leading blocks
    /// already present in `canonical_domain` are reused instead of re-exported under `domain`,
    /// and the anchor records the shared prefix length. A changed streamed weight file is an
    /// error, also when every record is already stored.
    pub fn capture_at(
        &self,
        domain: &Domain,
        canonical: Option<(&Domain, usize)>,
        session: &mut TextSession<'_>,
        tokens: &[u32],
        write_anchor: bool,
    ) -> Result<Option<BlockKey>, TextError> {
        self.capture_at_with_chains(
            domain,
            None,
            canonical.map(|(canon, prefix)| (canon, None, prefix)),
            session,
            tokens,
            write_anchor,
        )
    }

    /// Incremental variant of [`Self::capture_at`] that extends caller-owned [`BlockChain`] buffers.
    pub fn capture_at_with_chains(
        &self,
        domain: &Domain,
        domain_chain: Option<&mut BlockChain>,
        canonical: Option<(&Domain, Option<&mut BlockChain>, usize)>,
        session: &mut TextSession<'_>,
        tokens: &[u32],
        write_anchor: bool,
    ) -> Result<Option<BlockKey>, TextError> {
        let model = session.model();
        let Some((end, _)) = session.snapshot_boundary() else { return Ok(None) };
        model.verify_streaming_weights()?;
        // A disk capture skips while collection runs. A memory capture skips under pressure.
        let _capture = match &self.records {
            Records::Disk { cache, .. } => match cache.store.try_capture() {
                Some(guard) => Some(guard),
                None => {
                    if let Some(chain) = domain_chain {
                        chain.last_chain_keys.clear();
                    }
                    return Ok(None);
                }
            },
            Records::Memory { store, .. } if store.paused() => {
                if let Some(chain) = domain_chain {
                    chain.last_chain_keys.clear();
                }
                return Ok(None);
            }
            Records::Memory { .. } => None,
        };
        let mut fault = None;
        let tip = self.store_parts(domain, domain_chain, canonical, tokens, end, write_anchor, |ends, sink| {
            match session.export_snapshot(end, ends, write_anchor, sink) {
                Ok(()) => true,
                Err(error) => {
                    if error.is_snapshot_fault() {
                        fault = Some(error);
                    }
                    false
                }
            }
        });
        // The change flag stays set, so this also reports a change that stopped the export.
        model.verify_streaming_weights()?;
        fault.map_or(Ok(tip), Err)
    }

    /// Queue a complete snapshot into the disk write-behind ring at the current boundary
    /// without waiting for disk durability, returning a handle that can wait and verify
    /// off the device thread.
    pub fn queue_durable_at_with_chains(
        &self,
        domain: &Domain,
        domain_chain: Option<&mut BlockChain>,
        canonical: Option<(&Domain, Option<&mut BlockChain>, usize)>,
        session: &mut TextSession<'_>,
        tokens: &[u32],
        deadline: Instant,
    ) -> Result<Option<PendingDurableCapture>, TextError> {
        if !self.can_persist_cold_blocks() || Instant::now() >= deadline {
            return Ok(None);
        }
        let model = session.model();
        let Some((end, _)) = session.snapshot_boundary() else { return Ok(None) };
        model.verify_streaming_weights()?;
        let mut fault = None;
        let pending = self.queue_durable_with_chains_before(
            domain,
            domain_chain,
            canonical,
            tokens,
            end,
            deadline,
            |ends, sink| match session.export_snapshot(end, ends, true, sink) {
                Ok(()) => true,
                Err(error) => {
                    if error.is_snapshot_fault() {
                        fault = Some(error);
                    }
                    false
                }
            },
        );
        model.verify_streaming_weights()?;
        fault.map_or(Ok(pending), Err)
    }

    /// Capture a complete snapshot (blocks and anchor) at the current boundary, wait for ring
    /// space, and block up to `timeout` until every queued record reaches disk durability.
    pub fn capture_durable_at_with_chains(
        &self,
        domain: &Domain,
        domain_chain: Option<&mut BlockChain>,
        canonical: Option<(&Domain, Option<&mut BlockChain>, usize)>,
        session: &mut TextSession<'_>,
        tokens: &[u32],
        deadline: Instant,
    ) -> Result<Option<SnapshotPlan>, TextError> {
        let Some(pending) = self.queue_durable_at_with_chains(
            domain,
            domain_chain,
            canonical,
            session,
            tokens,
            deadline,
        )? else {
            return Ok(None);
        };
        if !pending.wait_durable_before(deadline, None) {
            return Ok(None);
        }
        Ok(Some(pending.into_plan()))
    }

    /// Store a complete snapshot through the disk write-behind ring and block up to `timeout`
    /// until every queued block and anchor record becomes durable.
    pub fn store_durable_with_chains(
        &self,
        domain: &Domain,
        domain_chain: Option<&mut BlockChain>,
        canonical: Option<(&Domain, Option<&mut BlockChain>, usize)>,
        tokens: &[u32],
        end: usize,
        timeout: Duration,
        export: impl FnOnce(&[u64], &mut dyn FnMut(SnapshotRecord<'_>) -> bool) -> bool,
    ) -> Option<SnapshotPlan> {
        self.store_durable_with_chains_before(
            domain,
            domain_chain,
            canonical,
            tokens,
            end,
            Instant::now() + timeout,
            export,
        )
    }

    /// Queue a complete snapshot through the disk write-behind ring without blocking on
    /// durability, returning a handle that waits for the ring tickets off-thread.
    pub fn queue_durable_with_chains_before(
        &self,
        domain: &Domain,
        domain_chain: Option<&mut BlockChain>,
        canonical: Option<(&Domain, Option<&mut BlockChain>, usize)>,
        tokens: &[u32],
        end: usize,
        deadline: Instant,
        export: impl FnOnce(&[u64], &mut dyn FnMut(SnapshotRecord<'_>) -> bool) -> bool,
    ) -> Option<PendingDurableCapture> {
        if !self.can_persist_cold_blocks() || Instant::now() >= deadline {
            return None;
        }
        let Records::Disk { cache, .. } = &self.records else {
            return None;
        };
        let _capture = cache.store.try_capture()?;
        let waiting_scope = Self {
            wait_for_ring: true,
            wait_deadline: Some(deadline),
            ..self.clone()
        };
        let mut captured = None;
        let tip = waiting_scope.store_parts_inner(
            domain,
            domain_chain,
            canonical,
            tokens,
            end,
            true,
            Some(&mut captured),
            export,
        );
        tip?;
        let (plan, tickets) = captured?;
        Some(PendingDurableCapture {
            scope: self.clone(),
            plan,
            tickets,
        })
    }

    /// Store a complete snapshot through the disk write-behind ring and block until `deadline`
    /// for every queued block and anchor record to become durable.
    pub fn store_durable_with_chains_before(
        &self,
        domain: &Domain,
        domain_chain: Option<&mut BlockChain>,
        canonical: Option<(&Domain, Option<&mut BlockChain>, usize)>,
        tokens: &[u32],
        end: usize,
        deadline: Instant,
        export: impl FnOnce(&[u64], &mut dyn FnMut(SnapshotRecord<'_>) -> bool) -> bool,
    ) -> Option<SnapshotPlan> {
        let pending = self.queue_durable_with_chains_before(
            domain,
            domain_chain,
            canonical,
            tokens,
            end,
            deadline,
            export,
        )?;
        if !pending.wait_durable_before(deadline, None) {
            return None;
        }
        Some(pending.into_plan())
    }

    /// Queue any missing attention blocks of `tokens[..end]` without an anchor, allowing long
    /// prefills to drain blocks to disk across chunks before writing the final anchor.
    pub fn store_blocks(
        &self,
        domain: &Domain,
        tokens: &[u32],
        end: usize,
        export: impl FnOnce(&[u64], &mut dyn FnMut(SnapshotRecord<'_>) -> bool) -> bool,
    ) -> bool {
        self.store_parts(domain, None, None, tokens, end, false, export).is_some()
    }

    /// Queue the snapshot of `tokens[..end]` that `export` writes: it receives the block ends
    /// this scope lacks and emits those blocks, then the anchor. Return the anchor key once
    /// every record is stored or queued.
    pub fn store(
        &self,
        domain: &Domain,
        tokens: &[u32],
        end: usize,
        export: impl FnOnce(&[u64], &mut dyn FnMut(SnapshotRecord<'_>) -> bool) -> bool,
    ) -> Option<BlockKey> {
        self.store_parts(domain, None, None, tokens, end, true, export)
    }

    /// Queue a ragged snapshot of `tokens[..end]` that shares already-stored leading blocks from
    /// `canonical` up to `canonical_prefix` tokens, exporting only the missing suffix blocks.
    pub fn store_ragged(
        &self,
        canonical: &Domain,
        ragged: &Domain,
        canonical_prefix: usize,
        tokens: &[u32],
        end: usize,
        export: impl FnOnce(&[u64], &mut dyn FnMut(SnapshotRecord<'_>) -> bool) -> bool,
    ) -> Option<BlockKey> {
        self.store_parts(ragged, None, Some((canonical, None, canonical_prefix)), tokens, end, true, export)
    }

    fn store_parts(
        &self,
        domain: &Domain,
        domain_chain: Option<&mut BlockChain>,
        canonical: Option<(&Domain, Option<&mut BlockChain>, usize)>,
        tokens: &[u32],
        end: usize,
        anchor: bool,
        export: impl FnOnce(&[u64], &mut dyn FnMut(SnapshotRecord<'_>) -> bool) -> bool,
    ) -> Option<BlockKey> {
        self.store_parts_inner(domain, domain_chain, canonical, tokens, end, anchor, None, export)
    }

    #[allow(clippy::too_many_arguments)]
    fn store_parts_inner(
        &self,
        domain: &Domain,
        domain_chain: Option<&mut BlockChain>,
        canonical: Option<(&Domain, Option<&mut BlockChain>, usize)>,
        tokens: &[u32],
        end: usize,
        anchor: bool,
        mut plan_out: Option<&mut Option<(SnapshotPlan, Vec<CaptureTicket>)>>,
        export: impl FnOnce(&[u64], &mut dyn FnMut(SnapshotRecord<'_>) -> bool) -> bool,
    ) -> Option<BlockKey> {
        if self.has_vision_pad(tokens) {
            return None;
        }
        let mut local_ragged = BlockChain::default();
        let state = match domain_chain {
            Some(chain) => chain,
            None => &mut local_ragged,
        };
        state.last_chain_keys.clear();
        let memory = matches!(self.records, Records::Memory { .. });
        if memory && state.abandoned {
            return None;
        }
        let prior = state.stored;
        state.extend_to(domain, tokens, end);
        if memory {
            state.ensure_anchors(domain);
        }
        let parent = state.blocks.last()?.key;
        let domain_prepared = domain.prepared();
        let tip = Domain::anchor_with(&domain_prepared, parent, end, 0);
        let target = self.target();
        // Memory records are stored synchronously, so only a disk scope tracks queued records.
        let mut memory_queued = HashMap::new();
        let mut disk_queued = match &self.records {
            Records::Disk { cache, .. } => Some(cache.queued.lock().unwrap()),
            Records::Memory { .. } => None,
        };
        let queued: &mut HashMap<(usize, BlockKey), CaptureTicket> = match disk_queued.as_mut() {
            Some(guard) => guard,
            None => &mut memory_queued,
        };
        queued.retain(|_, ticket| ticket.status() == CaptureStatus::Pending);
        let weights = domain.weights;
        let stored = |key: BlockKey, queued: &HashMap<(usize, BlockKey), CaptureTicket>| {
            queued.contains_key(&(target, key)) || self.present(key)
        };
        let meta_id = canonical
            .as_ref()
            .map(|_| Domain::anchor_with(&domain_prepared, parent, end, RAGGED_META_PART));
        let canonical_domain = canonical.as_ref().map(|canonical| canonical.0);
        let mut local_canon = BlockChain::default();
        let mut hybrid_buf = Vec::new();
        let mut anchors = if memory { state.anchors.clone() } else { Vec::new() };
        let (chain, shared_prefix): (&[RecordId], usize) = match canonical {
            Some((canon_domain, canon_chain, hint_prefix)) if hint_prefix >= SNAPSHOT_BLOCK => {
                let capped = hint_prefix.min(end) / SNAPSHOT_BLOCK * SNAPSHOT_BLOCK;
                let canon: &mut BlockChain = match canon_chain {
                    Some(chain) => chain,
                    None => &mut local_canon,
                };
                canon.extend_to(canon_domain, tokens, capped);
                if memory {
                    canon.ensure_anchors(canon_domain);
                }
                // Reuse only the contiguous leading prefix that is still stored in canonical.
                let shared_blocks = canon
                    .blocks
                    .iter()
                    .take_while(|block| stored(block.key, queued))
                    .count();
                if anchor
                    && shared_blocks > 0
                    && meta_id.is_some_and(|id| !stored(id.key, queued))
                    && self.present(tip.key)
                    && state.blocks.iter().all(|block| self.present(block.key))
                {
                    if memory {
                        let blocks: Vec<BlockKey> = state.blocks.iter().map(|block| block.key).collect();
                        self.refresh(&ChainKeys {
                            canonical: domain,
                            canonical_blocks: 0,
                            domain,
                            parent,
                            blocks: &blocks,
                            anchors: &state.anchors,
                        });
                    }
                    if let Some(slot) = plan_out.as_deref_mut() {
                        let blocks: Vec<BlockKey> = state.blocks.iter().map(|block| block.key).collect();
                        *slot = Some((
                            SnapshotPlan {
                                end,
                                prompt_tokens: tokens.len().max(end),
                                tip: tip.key,
                                canonical_prefix: 0,
                                canonical: canon_domain.clone(),
                                domain: domain.clone(),
                                parent,
                                blocks,
                                anchors: Vec::new(),
                            },
                            Vec::new(),
                        ));
                    }
                    return Some(tip.key);
                }
                hybrid_buf.reserve(state.blocks.len());
                hybrid_buf.extend_from_slice(&canon.blocks[..shared_blocks]);
                hybrid_buf.extend_from_slice(&state.blocks[shared_blocks..]);
                if memory {
                    anchors[..shared_blocks].copy_from_slice(&canon.anchors[..shared_blocks]);
                }
                (&hybrid_buf, shared_blocks * SNAPSHOT_BLOCK)
            }
            _ => (&state.blocks[..], 0),
        };
        let block_keys: Vec<BlockKey> = if memory {
            chain.iter().map(|block| block.key).collect()
        } else {
            Vec::new()
        };
        let keys = ChainKeys {
            canonical: canonical_domain.unwrap_or(domain),
            canonical_blocks: shared_prefix / SNAPSHOT_BLOCK,
            domain,
            parent,
            blocks: &block_keys,
            anchors: &anchors,
        };
        // A memory capture never evicts its own chain: its blocks and, until it writes its own
        // anchor, the anchors of the shallower snapshots it extends.
        let writing_anchor = Cell::new(false);
        let keep = |id: &RecordId| (id.kind == PayloadKind::Attention || !writing_anchor.get()) && keys.holds(id);
        // A record this prefill already stored in memory and now misses was evicted. Exporting
        // it again would evict the next older record in turn, so each record is exported at most
        // once per prefill and the lane stops capturing until its prefill restarts.
        if memory && chain[..prior.min(chain.len())].iter().any(|block| !stored(block.key, queued)) {
            state.abandoned = true;
            return None;
        }
        let missing: Vec<u64> = chain
            .iter()
            .filter(|block| !stored(block.key, queued))
            .map(|block| block.end)
            .collect();
        let chain_len = chain.len();
        if !memory {
            state.last_chain_keys = chain.iter().map(|block| block.key).collect();
        }
        let done;
        let outcome = if !anchor {
            if missing.is_empty() {
                done = true;
                self.refreshed(&keys, Some(parent))
            } else {
                let mut queued_blocks = 0_usize;
                let exported = export(&missing, &mut |record| match record {
                    SnapshotRecord::Block { end, bytes, cells } => {
                        let id = chain[end / SNAPSHOT_BLOCK - 1];
                        let ok = self.enqueue(queued, target, weights, id, bytes, cells, &[], &keep).is_some();
                        if ok {
                            queued_blocks += 1;
                        }
                        ok
                    }
                    SnapshotRecord::Anchor { .. } => true,
                });
                done = exported && queued_blocks == missing.len();
                self.refreshed(&keys, done.then_some(parent))
            }
        } else {
            let meta_stored = meta_id.is_none_or(|id| shared_prefix == 0 || stored(id.key, queued));
            // A stored first anchor part implies the other parts, because it is written only after
            // them. This check reads no payload.
            if stored(tip.key, queued) && missing.is_empty() && meta_stored {
                done = true;
                self.refreshed(&keys, Some(tip.key))
            } else {
                let mut complete = false;
                let exported = export(&missing, &mut |record| match record {
                    SnapshotRecord::Block { end, bytes, cells } => {
                        let id = chain[end / SNAPSHOT_BLOCK - 1];
                        self.enqueue(queued, target, weights, id, bytes, cells, &[], &keep).is_some()
                    }
                    SnapshotRecord::Anchor { bytes, .. } => {
                        writing_anchor.set(true);
                        let head = bytes.len().min(MAX_PAYLOAD_BYTES - ANCHOR_HEADER);
                        let parts = 1 + (bytes.len() - head).div_ceil(MAX_PAYLOAD_BYTES);
                        let mut first = Vec::with_capacity(head + ANCHOR_HEADER);
                        first.extend_from_slice(&(parts as u64).to_le_bytes());
                        first.extend_from_slice(&bytes[..head]);
                        let meta = (shared_prefix as u64).to_le_bytes();
                        let meta = meta_id.filter(|_| shared_prefix > 0).map(|id| (id, &meta[..], 0));
                        let tail = bytes[head..]
                            .chunks(MAX_PAYLOAD_BYTES)
                            .enumerate()
                            .map(|(index, part)| (Domain::anchor_with(&domain_prepared, parent, end, index as u64 + 1), part, 0));
                        // A memory store takes the anchor parts together, and only while every block of
                        // the chain is still stored, so it never keeps a part or an anchor alone.
                        if let Records::Memory { store, scope } = &self.records {
                            let records: Vec<_> = meta.into_iter().chain(tail).chain([(tip, &first[..], 0)]).collect();
                            complete = store.insert_many_keeping(*scope, &records, weights, &keep, &block_keys);
                            return complete;
                        }
                        // The first part names the part count. Queue it last and require the metadata
                        // and every other part, so it never becomes durable without them.
                        let mut requires = Vec::with_capacity(parts);
                        let mut queue = |id, bytes: &[u8], requires: &mut Vec<CaptureTicket>| {
                            let ticket = self.enqueue(queued, target, weights, id, bytes, 0, &[], &keep);
                            ticket.map(|ticket| requires.push(ticket)).is_some()
                        };
                        complete = meta.into_iter().chain(tail).all(|(id, bytes, _)| queue(id, bytes, &mut requires))
                            && self.enqueue(queued, target, weights, tip, &first, 0, &requires, &keep).is_some();
                        complete
                    }
                });
                done = exported && complete;
                self.refreshed(&keys, done.then_some(tip.key))
            }
        };
        if done {
            state.stored = chain_len;
            if anchor
                && let Some(slot) = plan_out.as_deref_mut()
            {
                let blocks: Vec<BlockKey> = chain.iter().map(|block| block.key).collect();
                let mut tickets = Vec::new();
                for &key in &blocks {
                    if let Some(ticket) = queued.get(&(target, key)) {
                        tickets.push(ticket.clone());
                    }
                }
                if let Some(id) = meta_id
                    && shared_prefix > 0
                    && let Some(ticket) = queued.get(&(target, id.key))
                {
                    tickets.push(ticket.clone());
                }
                if let Some(ticket) = queued.get(&(target, tip.key)) {
                    tickets.push(ticket.clone());
                }
                *slot = Some((
                    SnapshotPlan {
                        end,
                        prompt_tokens: tokens.len().max(end),
                        tip: tip.key,
                        canonical_prefix: if canonical_domain.is_some() { shared_prefix } else { end },
                        canonical: canonical_domain.unwrap_or(domain).clone(),
                        domain: domain.clone(),
                        parent,
                        blocks,
                        anchors: Vec::new(),
                    },
                    tickets,
                ));
            }
        } else if memory {
            state.abandoned = true;
        }
        outcome
    }

    /// Order the chain of a snapshot that a store kept or wrote, then return `result`.
    fn refreshed(&self, keys: &ChainKeys<'_>, result: Option<BlockKey>) -> Option<BlockKey> {
        if result.is_some() {
            self.refresh(keys);
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue(
        &self,
        queued: &mut HashMap<(usize, BlockKey), CaptureTicket>,
        target: usize,
        weights: [u8; 32],
        id: RecordId,
        bytes: &[u8],
        cells: usize,
        requires: &[CaptureTicket],
        keep: &dyn Fn(&RecordId) -> bool,
    ) -> Option<CaptureTicket> {
        let cache = match &self.records {
            Records::Disk { cache, .. } => cache,
            // A record that every requirement precedes is complete once stored.
            Records::Memory { store, scope } => {
                return store
                    .insert_many_keeping(*scope, &[(id, bytes, cells)], weights, keep, &[])
                    .then(CaptureTicket::stored);
            }
        };
        if self.wait_for_ring {
            let has_space = match self.wait_deadline {
                Some(deadline) => cache.ring.wait_for_space_until(bytes.len(), deadline),
                None => cache.ring.wait_for_space(bytes.len()),
            };
            if !has_space {
                return None;
            }
        }
        let ticket = CaptureTicket::default();
        // A busy queue is the writer popping records, which holds the lock for a few
        // instructions. Only a full ring, a closed scope or an invalid size skips the capture.
        let outcome = loop {
            let outcome = self.try_enqueue_after(id, bytes, cells, &ticket, requires);
            if !matches!(outcome, Enqueue::SkippedBusy) {
                break outcome;
            }
            if self.wait_deadline.is_some_and(|deadline| Instant::now() >= deadline) {
                break outcome;
            }
            std::hint::spin_loop();
        };
        matches!(outcome, Enqueue::Queued).then(|| {
            queued.insert((target, id.key), ticket.clone());
            ticket
        })
    }
}

pub(crate) fn hash_quant_spec(hasher: &mut Sha256, spec: QuantSpec) {
    hasher.update(&spec.group_size.to_le_bytes());
    hasher.update(&spec.bits.to_le_bytes());
    hasher.update(spec.mode.as_str().as_bytes());
    hasher.update(&[0]);
}

pub(crate) fn hash_quant_source(hasher: &mut Sha256, source: &Source) {
    match source {
        Source::Mlx => hasher.update(&[0]),
        Source::Fp8 { block } => {
            hasher.update(&[1]);
            match block {
                Some([n, k]) => {
                    hasher.update(&[1]);
                    hasher.update(&n.to_le_bytes());
                    hasher.update(&k.to_le_bytes());
                }
                None => hasher.update(&[0]),
            }
        }
        Source::Awq { bits, group_size, gemv } => {
            hasher.update(&[2]);
            hasher.update(&bits.to_le_bytes());
            hasher.update(&group_size.to_le_bytes());
            hasher.update(&[u8::from(*gemv)]);
        }
        Source::Gptq { bits, group_size, v2 } => {
            hasher.update(&[3]);
            hasher.update(&bits.to_le_bytes());
            hasher.update(&group_size.to_le_bytes());
            hasher.update(&[u8::from(*v2)]);
        }
        Source::PackedFp4(mode) => {
            hasher.update(&[4]);
            hasher.update(mode.as_str().as_bytes());
            hasher.update(&[0]);
        }
    }
}

/// Digest of the effective loaded weight layout and conversion target.
pub fn effective_weights_fingerprint(
    conversion_target: Option<&str>,
    defaults: QuantSpec,
    source: &Source,
    layouts: &std::collections::BTreeMap<String, QuantSpec>,
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"vesperforge/effective-weights-layout/v1\0");
    match conversion_target {
        Some(target) => {
            hasher.update(&[1]);
            hasher.update(&(target.len() as u64).to_le_bytes());
            hasher.update(target.as_bytes());
        }
        None => hasher.update(&[0]),
    }
    hash_quant_spec(&mut hasher, defaults);
    hash_quant_source(&mut hasher, source);
    hasher.update(&(layouts.len() as u64).to_le_bytes());
    for (prefix, spec) in layouts {
        hasher.update(&(prefix.len() as u64).to_le_bytes());
        hasher.update(prefix.as_bytes());
        hash_quant_spec(&mut hasher, *spec);
    }
    hasher.finalize()
}

/// The files of one SafeTensors directory or GGUF checkpoint, opened once at load. The weight
/// fingerprint, the native loader, conversion and the streamed tables all read these
/// descriptors, so the fingerprint names the bytes the model loaded.
pub(crate) struct PinnedSource {
    root: PathBuf,
    config: Vec<u8>,
    index: Option<Vec<u8>>,
    quant_config: Option<Vec<u8>>,
    /// Each file by its name in `root`, in fingerprint order.
    files: Vec<(PathBuf, PinnedShard)>,
    gguf: bool,
    fingerprint: OnceLock<[u8; 32]>,
}

impl PinnedSource {
    pub(crate) fn safetensors(root: &Path, config: Vec<u8>, index: Vec<u8>, files: Vec<(PathBuf, PinnedShard)>) -> Self {
        Self { root: root.to_owned(), config, index: Some(index), quant_config: None,
            files, gguf: false, fingerprint: OnceLock::new() }
    }

    /// Pin `config.json`, `model.safetensors.index.json` when present, optional Inkling 2
    /// `hf_quant_config.json` and `mtp.safetensors`, and the shards of `dir` that the index names,
    /// or the single default shard without an index. Other files in `dir`, such as adapters or
    /// broken links, never block a load.
    pub(crate) fn open(dir: &Path) -> io::Result<Self> {
        let config = fs::read(dir.join("config.json"))?;
        let inkling2 = serde_json::from_slice(&config)
            .ok()
            .is_some_and(|raw| crate::inkling2_loader::Inkling2Config::recognizes(&raw));
        let index = match fs::read(dir.join("model.safetensors.index.json")) {
            Ok(bytes) => Some(bytes),
            Err(err) if err.kind() == io::ErrorKind::NotFound => None,
            Err(err) => return Err(err),
        };
        let quant_config = if inkling2 {
            match fs::read(dir.join("hf_quant_config.json")) {
                Ok(bytes) => Some(bytes),
                Err(err) if err.kind() == io::ErrorKind::NotFound => None,
                Err(err) => return Err(err),
            }
        } else {
            None
        };
        let names = match &index {
            Some(index) => indexed_shard_names(index)?,
            None if inkling2 => vec![PathBuf::from("model-00001-of-00001.safetensors")],
            None => vec![PathBuf::from("model.safetensors")],
        };
        let mut files = names
            .into_iter()
            .map(|name| {
                let shard = PinnedShard::open(&dir.join(&name))?;
                Ok((name, shard))
            })
            .collect::<io::Result<Vec<_>>>()?;
        if inkling2 && !files.iter().any(|(name, _)| name == Path::new("mtp.safetensors")) {
            let mtp = PathBuf::from("mtp.safetensors");
            match PinnedShard::open(&dir.join(&mtp)) {
                Ok(shard) => files.push((mtp, shard)),
                Err(err) if err.kind() == io::ErrorKind::NotFound => {}
                Err(err) => return Err(err),
            }
        }
        Ok(Self {
            root: dir.to_path_buf(),
            config,
            index,
            quant_config,
            files,
            gguf: false,
            fingerprint: OnceLock::new(),
        })
    }

    /// Pin the GGUF shards of `path`, reusing the descriptors of `checkpoint` when given.
    pub(crate) fn gguf(path: &Path, checkpoint: Option<&crate::gguf::Checkpoint>) -> io::Result<Self> {
        let paths = crate::gguf::shard_paths(path)?;
        let external = checkpoint.and_then(crate::gguf::Checkpoint::external_mtp_path);
        let pins = match checkpoint {
            Some(checkpoint) if checkpoint.shards.len() == paths.len() + usize::from(external.is_some()) => {
                checkpoint.shards.iter().map(|shard| shard.pin.clone()).collect()
            }
            Some(_) => {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "GGUF shard set changed"));
            }
            None => paths.iter().map(|path| PinnedShard::open(path)).collect::<io::Result<Vec<_>>>()?,
        };
        let names = paths
            .iter()
            .map(|path| PathBuf::from(path.file_name().unwrap_or_default()))
            .chain(external.map(Path::to_path_buf));
        Ok(Self {
            root: path.parent().unwrap_or(Path::new("")).to_path_buf(),
            config: Vec::new(),
            index: None,
            quant_config: None,
            files: names.zip(pins).collect(),
            gguf: true,
            fingerprint: OnceLock::new(),
        })
    }

    pub(crate) fn root(&self) -> &Path {
        &self.root
    }

    pub(crate) fn config(&self) -> &[u8] {
        &self.config
    }

    pub(crate) fn index(&self) -> Option<&[u8]> {
        self.index.as_deref()
    }

    /// The pinned file that `path` names. Only its file name counts, because every shard
    /// lives directly in the root.
    pub(crate) fn shard(&self, path: &Path) -> io::Result<&PinnedShard> {
        let name = path.file_name().map(Path::new);
        self.files
            .iter()
            .find(|(pinned, _)| Some(pinned.as_path()) == name)
            .map(|(_, shard)| shard)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("{} is not a file of the loaded checkpoint", path.display()),
                )
            })
    }

    /// Fail when any file may no longer hold the bytes it held when it was pinned.
    pub(crate) fn verify(&self) -> io::Result<()> {
        for (name, shard) in &self.files {
            shard.verify().map_err(|err| {
                io::Error::new(err.kind(), format!("{}: {err}", self.root.join(name).display()))
            })?;
        }
        Ok(())
    }

    /// The weight fingerprint of the pinned files, the digest that
    /// [`weights_fingerprint_in_cache`] computes from the paths. The first call reads every
    /// file and records each file digest for the unlink check of the streamed tables.
    pub(crate) fn fingerprint(&self, cache_dir: Option<&Path>) -> io::Result<[u8; 32]> {
        self.fingerprint_cancellable(cache_dir, None)
    }

    pub(crate) fn fingerprint_cancellable(
        &self,
        cache_dir: Option<&Path>,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> io::Result<[u8; 32]> {
        if let Some(&digest) = self.fingerprint.get() {
            return Ok(digest);
        }
        self.verify()?;
        let mut hasher = Sha256::new();
        hasher.update(b"vesperforge/weights/v3\0");
        let regions = if self.gguf {
            let spans: Vec<_> =
                self.files.iter().map(|(_, shard)| (shard.file.as_ref(), 0, shard.identity.size)).collect();
            let digests = crate::weight_digest::digest_files_cancellable(&spans, cache_dir, cancel)?;
            let mut regions = Vec::with_capacity(digests.len());
            for ((name, shard), sha256) in self.files.iter().zip(digests) {
                let size = shard.identity.size;
                hasher.update(name.as_os_str().as_encoded_bytes());
                hasher.update(&[0]);
                hasher.update(&size.to_le_bytes());
                hasher.update(&0u64.to_le_bytes());
                hasher.update(&size.to_le_bytes());
                hasher.update(&sha256);
                regions.push(RegionDigest { start: 0, end: size, sha256, header_sha256: None });
            }
            regions
        } else {
            hash_metadata(&mut hasher, &self.config, self.index.as_deref());
            if let Some(quant_config) = &self.quant_config {
                hasher.update(b"hf_quant_config.json\0");
                hasher.update(&(quant_config.len() as u64).to_le_bytes());
                hasher.update(quant_config);
            }
            let paths: Vec<_> = self.files.iter().map(|(name, _)| self.root.join(name)).collect();
            let refs: Vec<(&Path, &File)> = paths
                .iter()
                .map(PathBuf::as_path)
                .zip(self.files.iter().map(|(_, shard)| shard.file.as_ref()))
                .collect();
            hash_safetensors_files(&mut hasher, &self.root, false, &refs, cache_dir, cancel)?
        };
        // No digest is set yet, so this check accepts no metadata change at all.
        self.verify()?;
        for ((_, shard), region) in self.files.iter().zip(regions) {
            let _ = shard.digest.set(region);
        }
        Ok(*self.fingerprint.get_or_init(|| hasher.finalize()))
    }

    /// The fingerprint when [`Self::fingerprint`] already ran.
    pub(crate) fn fingerprinted(&self) -> Option<[u8; 32]> {
        self.fingerprint.get().copied()
    }
}

/// The sorted unique shard names of a `model.safetensors.index.json` weight map.
fn indexed_shard_names(index: &[u8]) -> io::Result<Vec<PathBuf>> {
    let invalid = |message: String| io::Error::new(io::ErrorKind::InvalidData, message);
    let raw: serde_json::Value = serde_json::from_slice(index)
        .map_err(|err| invalid(format!("model.safetensors.index.json: {err}")))?;
    let map = raw
        .get("weight_map")
        .and_then(serde_json::Value::as_object)
        .ok_or_else(|| invalid("model.safetensors.index.json has no weight_map".into()))?;
    let mut names = map
        .values()
        .map(|file| {
            let name = file.as_str().map(Path::new).filter(|name| {
                matches!(
                    name.components().collect::<Vec<_>>().as_slice(),
                    [std::path::Component::Normal(_)]
                ) && name.extension().is_some_and(|ext| ext == "safetensors")
            });
            name.map(Path::to_path_buf)
                .ok_or_else(|| invalid(format!("invalid checkpoint shard name {file}")))
        })
        .collect::<io::Result<Vec<_>>>()?;
    names.sort();
    names.dedup();
    Ok(names)
}

fn hash_metadata(hasher: &mut Sha256, config: &[u8], index: Option<&[u8]>) {
    hasher.update(&(config.len() as u64).to_le_bytes());
    hasher.update(config);
    if let Some(index) = index {
        hasher.update(&[1]);
        hasher.update(&(index.len() as u64).to_le_bytes());
        hasher.update(index);
    } else {
        hasher.update(&[0]);
    }
}

/// A digest that names one checkpoint from `config.json`, `model.safetensors.index.json`
/// when present, and every SafeTensors or GGUF shard header and full payload SHA-256.
pub fn weights_fingerprint(checkpoint: &Path) -> io::Result<[u8; 32]> {
    weights_fingerprint_in_cache(checkpoint, None)
}

/// Like [`weights_fingerprint`], storing the sidecar digest cache under `cache_dir` when given.
/// A loaded model names its own weights with
/// [`TextModel::fingerprint_source_weights`](crate::text::TextModel::fingerprint_source_weights).
pub fn weights_fingerprint_in_cache(
    checkpoint: &Path,
    cache_dir: Option<&Path>,
) -> io::Result<[u8; 32]> {
    if crate::gguf::is_gguf(checkpoint) {
        return PinnedSource::gguf(checkpoint, None)?.fingerprint(cache_dir);
    }
    let config = fs::read(checkpoint.join("config.json"))?;
    let recognized = serde_json::from_slice(&config)
        .ok()
        .is_some_and(|raw| crate::deepseek41_loader::DeepSeek41Config::recognizes(&raw));
    if !recognized {
        return PinnedSource::open(checkpoint)?.fingerprint(cache_dir);
    }
    let invalid = |err| io::Error::new(io::ErrorKind::InvalidData, err);
    let pinned = crate::deepseek41_loader::DeepSeek41Manifest::inspect_pinned(checkpoint, false)
        .map_err(invalid)?;
    let path = checkpoint.join("tokenizer.json");
    let engram = crate::deepseek41_engram::DeepSeek41EngramHasher::from_tokenizer(
        &path,
        pinned.manifest.config.vocab_size,
        pinned.manifest.config.engram_compressed_vocab_size,
    )
    .map(|h| h.with_image_token_id(pinned.manifest.config.image_token_id()))
    .map_err(|err| invalid(format!("{}: {err}", path.display())))?;
    let shards: Vec<(&Path, &File)> = pinned
        .names
        .iter()
        .map(|(name, resolved)| (name.as_path(), pinned.files[resolved].file.as_ref()))
        .collect();
    let (digest, _) = deepseek_weights_fingerprint_from_files(
        &pinned.root,
        cache_dir,
        &pinned.config_bytes,
        pinned.index_bytes.as_deref(),
        engram.table_digest(),
        &shards,
        None,
    )?;
    Ok(digest)
}

/// Compute the DeepSeek checkpoint weights digest from already-opened shard descriptors
/// and pre-read metadata bytes so hashing and model loading share one pinned file identity.
/// It also returns the region digest of each shard, in the order of `shards`.
pub(crate) fn deepseek_weights_fingerprint_from_files(
    canonical_root: &Path,
    cache_dir: Option<&Path>,
    config_bytes: &[u8],
    index_bytes: Option<&[u8]>,
    engram_digest: [u8; 32],
    shards: &[(&Path, &File)],
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> io::Result<([u8; 32], Vec<RegionDigest>)> {
    let mut hasher = Sha256::new();
    hasher.update(b"vesperforge/weights/v3\0");
    hash_metadata(&mut hasher, config_bytes, index_bytes);
    hasher.update(&engram_digest);
    let regions = hash_safetensors_files(&mut hasher, canonical_root, true, shards, cache_dir, cancel)?;
    Ok((hasher.finalize(), regions))
}

fn hash_safetensors_files(
    hasher: &mut Sha256,
    root: &Path,
    deepseek: bool,
    shards: &[(&Path, &File)],
    cache_dir: Option<&Path>,
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> io::Result<Vec<RegionDigest>> {
    let mut spans = Vec::with_capacity(shards.len());
    let mut header_digests = Vec::with_capacity(shards.len());
    for &(path, file) in shards {
        crate::weight_digest::check_cancelled(cancel)?;
        let size = file.metadata()?.len();
        let name = if deepseek {
            path.strip_prefix(root).unwrap_or(path).as_os_str()
        } else {
            path.file_name().unwrap_or_default()
        };
        hasher.update(name.as_encoded_bytes());
        hasher.update(&[0]);
        hasher.update(&size.to_le_bytes());
        let mut header_len_buf = [0u8; 8];
        file.read_exact_at(&mut header_len_buf, 0)?;
        let header_len = u64::from_le_bytes(header_len_buf);
        if header_len == 0 || header_len > size.saturating_sub(8) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid safetensors header"));
        }
        let mut json = vec![0u8; header_len as usize];
        let mut offset = 8;
        for chunk in json.chunks_mut(crate::weight_digest::CHUNK_BYTES) {
            crate::weight_digest::check_cancelled(cancel)?;
            file.read_exact_at(chunk, offset)?;
            offset += chunk.len() as u64;
        }
        let parsed: serde_json::Value = serde_json::from_slice(&json)
            .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err.to_string()))?;
        if !parsed.is_object() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid safetensors header"));
        }
        hasher.update(&header_len.to_le_bytes());
        hasher.update(&json);
        let mut header_hasher = Sha256::new();
        header_hasher.update(&header_len_buf);
        header_hasher.update(&json);
        header_digests.push(header_hasher.finalize());
        let data_start = 8u64.saturating_add(header_len);
        spans.push((file, data_start, size));
    }
    let digests = crate::weight_digest::digest_files_cancellable(&spans, cache_dir, cancel)?;
    let mut regions = Vec::with_capacity(digests.len());
    for (((_, start, end), header_sha256), sha256) in
        spans.iter().zip(header_digests).zip(digests)
    {
        hasher.update(&start.to_le_bytes());
        hasher.update(&end.to_le_bytes());
        hasher.update(&sha256);
        regions.push(RegionDigest {
            start: *start,
            end: *end,
            sha256,
            header_sha256: Some(header_sha256),
        });
    }
    Ok(regions)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn session_cache_gguf_external_mtp_identity_includes_path_and_content() {
        use crate::gguf::{Checkpoint, mtp_tests::Fixture};

        let fixture = Fixture::new();
        let other_dir = fixture.dir.join("other");
        fs::create_dir(&other_dir).unwrap();
        let other = other_dir.join(fixture.head.file_name().unwrap());
        fs::copy(&fixture.head, &other).unwrap();
        let cache = fixture.dir.join("cache");
        let fingerprints = |head: &Path| {
            let checkpoint = Checkpoint::open_with_mtp(&fixture.main, head).unwrap();
            let source = PinnedSource::gguf(&fixture.main, Some(&checkpoint)).unwrap();
            assert_eq!(source.files.len(), 2);
            assert_eq!(source.files[1].0.as_path(), head);
            let key = checkpoint.cache_path(&cache, true).unwrap();
            (key, source.fingerprint(Some(&cache)).unwrap())
        };
        let first = fingerprints(&fixture.head);
        assert_eq!(first, fingerprints(&fixture.head));
        let moved = fingerprints(&other);
        assert_ne!(first.0, moved.0);
        assert_ne!(first.1, moved.1);

        let replacement = fixture.dir.join("replacement.gguf");
        fixture.write_head(&replacement, 1);
        assert_eq!(
            fs::metadata(&replacement).unwrap().len(),
            fs::metadata(&other).unwrap().len()
        );
        fs::rename(replacement, &other).unwrap();
        let changed = fingerprints(&other);
        assert_ne!(moved.0, changed.0);
        assert_ne!(moved.1, changed.1);
    }

    #[test]
    fn paged_restore_reads_hot_regions_and_invalidates_failed_cells() {
        use crate::context_store::segment::PAGE_BYTES;

        let dir = std::env::temp_dir().join(format!("vf-paged-restore-{}", std::process::id()));
        let cache = Arc::new(SessionCache::open(&dir).unwrap());
        let scope = CacheScope::durable(cache.clone());
        let domain = Domain::new([13; 32], vec![1]);
        let tokens = vec![2; 512];
        let cells = QSA_CELLS_PER_LAYER;
        let make_record = |start: u8| {
            let mut record = vec![0; PAGE_BYTES];
            for cell in 0..cells {
                record.resize(record.len() + CELL_BYTES, start + cell as u8);
            }
            record
        };
        let records = [make_record(10), make_record(20)];
        scope.store(&domain, &tokens, 512, |ends, sink| {
            ends.iter().zip(&records).all(|(&end, bytes)| {
                sink(SnapshotRecord::Block { end: end as usize, bytes, cells })
            }) && sink(SnapshotRecord::Anchor { end: 512, bytes: b"anchor" })
        }).unwrap();
        drop(scope);
        Arc::into_inner(cache).unwrap().finish().unwrap();

        let cache = Arc::new(SessionCache::open(&dir).unwrap());
        let scope = CacheScope::durable(cache.clone());
        let plan = scope.probe(&domain, &tokens, &[512]).unwrap();
        let before = cache.store().io_counters().read_bytes;
        let paged = scope.load_with_paging(&plan, Some(true)).unwrap();
        // load_with_paging reads only the anchor, and blocks stream on demand.
        assert_eq!(cache.store().io_counters().read_bytes - before, PAGE_BYTES as u64);
        assert_eq!(paged.block_count(), 2);
        assert_eq!((*paged.read_block(0).unwrap()).as_ref(), &records[0][..PAGE_BYTES]);
        assert_eq!((*paged.read_block(1).unwrap()).as_ref(), &records[1][..PAGE_BYTES]);
        assert_eq!(cache.store().io_counters().read_bytes - before, 3 * PAGE_BYTES as u64);
        assert_eq!(paged.anchor(), b"anchor");
        let resident = scope.load_with_paging(&plan, Some(false)).unwrap();
        assert_eq!((*resident.read_block(0).unwrap()).as_ref(), records[0].as_slice());
        assert_eq!((*resident.read_block(1).unwrap()).as_ref(), records[1].as_slice());

        let provider = paged.paging.as_ref().unwrap();
        let requests = [
            SnapshotCell { block_index: 1, cell_index: 4 },
            SnapshotCell { block_index: 0, cell_index: 0 },
            SnapshotCell { block_index: 0, cell_index: 6 },
        ];
        let mut output: Vec<_> = requests.iter().map(|_| {
            vec![MaybeUninit::<u8>::uninit(); CELL_BYTES]
        }).collect();
        let outputs: Vec<_> = output.iter_mut().map(|cell| cell.as_mut_ptr().cast::<u8>()).collect();
        let context = (provider as *const PagedFaultContext).cast_mut().cast();
        let fault = || unsafe {
            fault_snapshot_cells(context, requests.as_ptr(), requests.len(), outputs.as_ptr())
        };
        assert!(fault());
        for (cell, expected) in output.iter().zip([24, 10, 16]) {
            // SAFETY: The successful callback initialized every cell.
            assert!(cell.iter().all(|byte| unsafe { byte.assume_init() } == expected));
        }

        let segment = fs::read_dir(&dir).unwrap().map(|item| item.unwrap().path())
            .find(|path| path.extension().is_some_and(|ext| ext == "seg")).unwrap();
        // The first cell follows the segment header, record directory and hot region.
        fs::OpenOptions::new().write(true).open(segment).unwrap()
            .write_all_at(&[255], 3 * PAGE_BYTES as u64).unwrap();
        assert!(!fault());
        assert!(scope.lease(plan.blocks[0]).is_none());
        assert!(scope.lease(plan.blocks[1]).is_some());
        assert_eq!(provider.lease_at(0).unwrap().read_hot().unwrap_err().kind(), io::ErrorKind::InvalidData);
        assert!(scope.load_with_paging(&plan, Some(true)).is_none());

        // An invalidated lease must not remove the replacement under the same key.
        scope.store(&domain, &tokens, 512, |ends, sink| {
            assert_eq!(ends, [256]);
            sink(SnapshotRecord::Block { end: 256, bytes: &records[0], cells })
                && sink(SnapshotRecord::Anchor { end: 512, bytes: b"anchor" })
        }).unwrap();
        scope.invalidate(&provider.lease_at(0).unwrap());
        drop(resident);
        drop(paged);
        drop(scope);
        Arc::into_inner(cache).unwrap().finish().unwrap();
        let reopened = Arc::new(SessionCache::open(&dir).unwrap());
        let scope = CacheScope::durable(reopened.clone());
        let loaded = scope.load_with_paging(&plan, Some(false)).unwrap();
        assert_eq!((*loaded.read_block(0).unwrap()).as_ref(), records[0].as_slice());
        assert_eq!((*loaded.read_block(1).unwrap()).as_ref(), records[1].as_slice());
        drop(loaded);
        drop(scope);
        Arc::into_inner(reopened).unwrap().finish().unwrap();
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    #[ignore = "requires a Flash-Next or Qwen4 checkpoint and Metal"]
    fn paged_qsa_snapshot_matches_resident_continuation_and_rollback() {
        use crate::context_store::segment::PAGE_BYTES;
        use crate::precision::{ModelKind, Plan, PrecisionMode};
        use crate::text::TextModel;

        let checkpoint = std::env::var_os("VESPERFORGE_TEST_QSA_CHECKPOINT")
            .expect("set VESPERFORGE_TEST_QSA_CHECKPOINT to the checkpoint directory");
        let model = TextModel::load(PathBuf::from(checkpoint)).unwrap();
        assert!(matches!(model.kind(), ModelKind::FlashNext | ModelKind::Qwen4Moe35B));
        let boundaries = model.layout().prefill_boundaries(32769);
        let first = boundaries[0];
        let second = boundaries[1];
        let tokens: Vec<u32> = (0..second + 1).map(|i| (i % 97 + 1) as u32).collect();
        let new_session = || {
            let mut session = model.session(second + 64).unwrap();
            session.set_precision_mode(PrecisionMode::Exact);
            session.set_plan(Plan::EXACT).unwrap();
            session
        };
        let dir = std::env::temp_dir().join(format!("vf-qsa-snapshot-{}", std::process::id()));
        let cache = Arc::new(SessionCache::open(&dir).unwrap());
        let scope = CacheScope::durable(cache.clone());
        let mut session = new_session();
        let domain = model.session_cache_domain([8; 32], &session);
        session.start_text_prefill(tokens[..first + 1].to_vec()).unwrap();
        assert_eq!(session.prefill_step_greedy().unwrap(), None);
        assert_eq!(session.snapshot_boundary(), Some((first, true)));
        scope.capture(&domain, &mut session, &tokens).unwrap().unwrap();
        drop(session);
        drop(scope);
        Arc::into_inner(cache).unwrap().finish().unwrap();

        let cache = Arc::new(SessionCache::open(&dir).unwrap());
        let scope = CacheScope::durable(cache.clone());
        let plan = scope.probe(&domain, &tokens, &[first]).unwrap();
        let resident = scope.load_with_paging(&plan, Some(false)).unwrap();
        let paged = scope.load_with_paging(&plan, Some(true)).unwrap();
        assert!(paged.paging.is_some());
        let mut resident_session = new_session();
        let mut paged_session = new_session();
        resident.start(&mut resident_session, tokens.clone()).unwrap();
        paged.start(&mut paged_session, tokens.clone()).unwrap();
        assert_eq!(resident_session.prefill_step_greedy().unwrap(), None);
        assert_eq!(paged_session.prefill_step_greedy().unwrap(), None);
        let mut appended = Vec::new();
        resident_session.export_snapshot(second, &[second as u64], false, |record| {
            if let SnapshotRecord::Block { bytes, cells, .. } = record {
                assert!(cells > 0);
                appended.extend_from_slice(bytes);
            }
            true
        }).unwrap();
        paged_session.export_snapshot(second, &[second as u64], false, |record| {
            if let SnapshotRecord::Block { bytes, .. } = record {
                assert_eq!(bytes, appended);
            }
            true
        }).unwrap();

        let mut seed = resident_session.prefill_step_greedy().unwrap().unwrap();
        assert_eq!(paged_session.prefill_step_greedy().unwrap(), Some(seed));
        for _ in 0..3 {
            let resident_savepoint = resident_session.savepoint().unwrap();
            let paged_savepoint = paged_session.savepoint().unwrap();
            let baseline = resident_session.decode(seed).unwrap();
            let candidate = paged_session.decode(seed).unwrap();
            assert_eq!(candidate.token_id, baseline.token_id);
            assert!(candidate.logits.iter().map(|x| x.to_bits()).eq(baseline.logits.iter().map(|x| x.to_bits())));
            resident_session.rollback(resident_savepoint).unwrap();
            paged_session.rollback(paged_savepoint).unwrap();
            assert_eq!(resident_session.decode(seed).unwrap().token_id, baseline.token_id);
            assert_eq!(paged_session.decode(seed).unwrap().token_id, baseline.token_id);
            resident_session.commit(resident_savepoint).unwrap();
            paged_session.commit(paged_savepoint).unwrap();
            seed = baseline.token_id;
        }

        // Reimport discards resident cells from the live page pools.
        paged.start(&mut paged_session, tokens.clone()).unwrap();
        let first_segment = dir.join("context-0000000000000000.seg");
        let first_cell = 2 * PAGE_BYTES + (*paged.read_block(0).unwrap()).as_ref().len();
        let file = fs::OpenOptions::new().read(true).write(true).open(first_segment).unwrap();
        let mut byte = [0];
        file.read_exact_at(&mut byte, first_cell as u64).unwrap();
        file.write_all_at(&[byte[0] ^ 1], first_cell as u64).unwrap();
        assert!(paged_session.prefill_step_greedy().unwrap_err().is_snapshot_fault());
        paged_session.start_text_prefill(tokens).unwrap();
        assert_eq!(paged_session.prefill_step_greedy().unwrap(), None);
        assert!(scope.lease(plan.blocks[0]).is_none());

        drop(paged_session);
        drop(paged);
        drop(scope);
        Arc::into_inner(cache).unwrap().finish().unwrap();
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn split_anchor_queues_its_first_part_last() {
        use crate::context_store::segment::PAGE_BYTES;

        let dir = std::env::temp_dir().join(format!("vf-anchor-order-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        // The ring fits the block and a first part of one full payload, but not the second
        // part as well while the writer is stopped.
        let ring_bytes = (PAGE_BYTES + MAX_PAYLOAD_BYTES) as u64;
        let cache = Arc::new(SessionCache::with_ring_capacity(ContextStore::open(&dir).unwrap(), ring_bytes).unwrap());
        let scope = CacheScope::durable(cache.clone());
        let domain = Domain::new([5; 32], vec![2]);
        let tokens: Vec<u32> = (0..256).collect();
        let parent = domain.blocks(&tokens, 256)[0].key;
        let anchor = vec![7; MAX_PAYLOAD_BYTES];
        let writer = cache.store().hold_writer();
        let tip = scope.store(&domain, &tokens, 256, |ends, sink| {
            ends.iter().all(|&end| sink(SnapshotRecord::Block { end: end as usize, bytes: b"block", cells: 0 }))
                && sink(SnapshotRecord::Anchor { end: 256, bytes: &anchor })
        });
        drop(writer);
        drop(scope);
        Arc::into_inner(cache).unwrap().finish().unwrap();

        let store = ContextStore::open(&dir).unwrap();
        assert_eq!(tip, None);
        assert!(store.contains(domain.anchor(parent, 256, 1).key));
        assert!(!store.contains(domain.anchor(parent, 256, 0).key));
        drop(store);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn waiting_scope_keeps_a_snapshot_larger_than_the_ring() {
        use crate::context_store::segment::PAGE_BYTES;

        let dir = std::env::temp_dir().join(format!("vf-ring-wait-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let ring_bytes = 2 * PAGE_BYTES as u64;
        let cache = Arc::new(SessionCache::with_ring_capacity(ContextStore::open(&dir).unwrap(), ring_bytes).unwrap());
        let domain = Domain::new([8; 32], vec![4]);
        let tokens: Vec<u32> = (0..1024).collect();
        // Four blocks and the anchor take five ring pages.
        let tip = CacheScope::durable(cache.clone()).waiting_for_ring().store(&domain, &tokens, 1024, |ends, sink| {
            ends.iter().all(|&end| sink(SnapshotRecord::Block { end: end as usize, bytes: b"block", cells: 0 }))
                && sink(SnapshotRecord::Anchor { end: 1024, bytes: b"anchor" })
        });
        Arc::into_inner(cache).unwrap().finish().unwrap();

        let scope = CacheScope::durable(Arc::new(SessionCache::open(&dir).unwrap()));
        let plan = scope.probe(&domain, &tokens, &[1024]).expect("a complete snapshot");
        assert_eq!(Some(plan.tip), tip);
        assert_eq!(scope.load(&plan).unwrap().anchor(), b"anchor");
        drop(scope);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn failed_anchor_part_keeps_its_first_part_unwritten() {
        let dir = std::env::temp_dir().join(format!("vf-anchor-failed-part-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        // The first part fills the whole ring, so it waits until the batch with the second
        // part has failed and is queued in a later batch.
        let cache = Arc::new(
            SessionCache::with_ring_capacity(ContextStore::open(&dir).unwrap(), MAX_PAYLOAD_BYTES as u64).unwrap(),
        );
        let domain = Domain::new([10; 32], vec![6]);
        let tokens: Vec<u32> = (0..256).collect();
        let parent = domain.blocks(&tokens, 256)[0].key;
        cache.store().fail_writes_of(domain.anchor(parent, 256, 1).key);
        let anchor = vec![3; MAX_PAYLOAD_BYTES];
        let queued = CacheScope::durable(cache.clone()).waiting_for_ring().store(&domain, &tokens, 256, |ends, sink| {
            ends.iter().all(|&end| sink(SnapshotRecord::Block { end: end as usize, bytes: b"block", cells: 0 }))
                && sink(SnapshotRecord::Anchor { end: 256, bytes: &anchor })
        });
        Arc::into_inner(cache).unwrap().finish().unwrap();

        let scope = CacheScope::durable(Arc::new(SessionCache::open(&dir).unwrap()));
        let tip_stored = scope.lease(domain.anchor(parent, 256, 0).key).is_some();
        let plan = scope.probe(&domain, &tokens, &[256]);
        drop(scope);
        fs::remove_dir_all(dir).unwrap();
        assert!(queued.is_some());
        assert!(!tip_stored);
        assert!(plan.is_none());
    }

    #[test]
    fn streaming_load_does_not_prefetch_blocks_and_handles_corrupt_mid_block() {
        let dir = std::env::temp_dir().join(format!("vf-stream-corrupt-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let cache = Arc::new(SessionCache::open(&dir).unwrap());
        let scope = CacheScope::durable(cache.clone());
        let domain = Domain::new([41; 32], vec![7]);
        let tokens = vec![3; 512];
        let b0 = vec![0x11u8; 4096];
        let b1 = vec![0x22u8; 4096];
        scope
            .store(&domain, &tokens, 512, |ends, sink| {
                ends == [256, 512]
                    && sink(SnapshotRecord::Block { end: 256, bytes: &b0, cells: 0 })
                    && sink(SnapshotRecord::Block { end: 512, bytes: &b1, cells: 0 })
                    && sink(SnapshotRecord::Anchor { end: 512, bytes: b"anchor" })
            })
            .unwrap();
        drop(scope);
        Arc::into_inner(cache).unwrap().finish().unwrap();

        let cache = Arc::new(SessionCache::open(&dir).unwrap());
        let scope = CacheScope::durable(cache.clone());
        let plan = scope.probe(&domain, &tokens, &[512]).unwrap();
        let before = cache.store().io_counters().read_bytes;
        let restored = scope.load(&plan).unwrap();
        let after_load = cache.store().io_counters().read_bytes;
        assert_eq!(restored.block_count(), 2);
        // Only the anchor was read on load, while blocks stay on disk until streamed.
        assert!(after_load > before);
        assert_eq!((*restored.read_block(0).unwrap()).as_ref(), b0.as_slice());
        let after_b0 = cache.store().io_counters().read_bytes;
        assert!(after_b0 > after_load);

        // Corrupt the second block on disk before streaming it and verify read_block returns None.
        let segment = fs::read_dir(&dir)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .find(|path| path.extension().is_some_and(|ext| ext == "seg"))
            .unwrap();
        let len = fs::metadata(&segment).unwrap().len();
        let file = fs::OpenOptions::new().read(true).write(true).open(&segment).unwrap();
        let mut buf = vec![0u8; len as usize];
        file.read_exact_at(&mut buf, 0).unwrap();
        let pos = buf
            .windows(b1.len())
            .position(|window| window == b1.as_slice())
            .expect("second block payload in segment");
        file.write_all_at(&[0xFF], pos as u64).unwrap();
        assert!(restored.read_block(1).is_none());

        drop(restored);
        drop(scope);
        Arc::into_inner(cache).unwrap().finish().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn inkling2_tampered_persisted_block_fails_sha256_before_native_import() {
        let dir = std::env::temp_dir().join(format!("vf-inkling-sha256-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let cache = Arc::new(SessionCache::open(&dir).unwrap());
        let scope = CacheScope::durable(cache.clone());
        let domain = Domain::new([77; 32], vec![5]);
        let tokens = vec![11; 256];
        let mut block = b"VFB5".to_vec();
        block.extend_from_slice(&vec![0x5Au8; 4092]);
        let mut anchor = b"VFA5".to_vec();
        anchor.extend_from_slice(&vec![0x3Cu8; 124]);
        scope
            .store(&domain, &tokens, 256, |ends, sink| {
                ends == [256]
                    && sink(SnapshotRecord::Block { end: 256, bytes: &block, cells: 0 })
                    && sink(SnapshotRecord::Anchor { end: 256, bytes: &anchor })
            })
            .unwrap();
        drop(scope);
        Arc::into_inner(cache).unwrap().finish().unwrap();

        // Flip a byte inside the persisted VFB5 payload on disk.
        let segment = fs::read_dir(&dir)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .find(|path| path.extension().is_some_and(|ext| ext == "seg"))
            .unwrap();
        let len = fs::metadata(&segment).unwrap().len();
        let file = fs::OpenOptions::new().read(true).write(true).open(&segment).unwrap();
        let mut buf = vec![0u8; len as usize];
        file.read_exact_at(&mut buf, 0).unwrap();
        let pos = buf
            .windows(block.len())
            .position(|window| window == block.as_slice())
            .expect("VFB5 block payload in segment");
        file.write_all_at(&[0xA5], (pos + 64) as u64).unwrap();

        // ContextStore SHA-256 verification must reject the tampered block before native import runs.
        let cache = Arc::new(SessionCache::open(&dir).unwrap());
        let scope = CacheScope::durable(cache.clone());
        let plan = scope.probe(&domain, &tokens, &[256]).unwrap();
        let restored = scope.load(&plan).unwrap();
        assert!(restored.read_block(0).is_none());

        drop(restored);
        drop(scope);
        Arc::into_inner(cache).unwrap().finish().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_only_probe_keeps_files_collection_and_damaged_records() {
        use crate::context_store::gc::Watermarks;
        use crate::context_store::segment::PAGE_BYTES;

        let canonical = Domain::new([7; 32], vec![0]);
        let ragged = Domain::new([7; 32], vec![0, 1]);
        let tokens: Vec<u32> = (0..2048).collect();
        let boundaries = [256, 512, 768, 1024, 1280, 1536, 1792, 2048];
        let export = |anchor: &'static [u8], at: usize| move |missing: &[u64], sink: &mut dyn FnMut(SnapshotRecord<'_>) -> bool| {
            missing.iter().all(|&end| {
                sink(SnapshotRecord::Block { end: end as usize, bytes: &[(end / 256) as u8; 16], cells: 0 })
            }) && sink(SnapshotRecord::Anchor { end: at, bytes: anchor })
        };
        // A canonical snapshot at 1024 and a ragged one at 1536 that reuses its blocks,
        // reopened one collection generation later so no record carries the current one.
        let open = |name: &str| {
            let dir = std::env::temp_dir().join(format!("vf-read-only-{name}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            let cache = Arc::new(SessionCache::open(&dir).unwrap());
            let scope = CacheScope::durable(cache.clone());
            scope.store(&canonical, &tokens, 1024, export(b"canonical", 1024)).unwrap();
            scope.store_ragged(&canonical, &ragged, 1024, &tokens, 1536, export(b"ragged", 1536)).unwrap();
            drop(scope);
            Arc::into_inner(cache).unwrap().finish().unwrap();
            let cache = Arc::new(SessionCache::open(&dir).unwrap());
            let keep_all = Watermarks { high_bytes: u64::MAX, low_bytes: u64::MAX, keep_generations: 2 };
            cache.store().collect_maintenance(keep_all).unwrap();
            (dir, cache)
        };
        let collect = |cache: &SessionCache| {
            let evict = Watermarks { high_bytes: 0, low_bytes: 0, keep_generations: 2 };
            cache.store().collect_maintenance(evict).unwrap();
        };
        let plans = |scope: &CacheScope| (
            scope.probe(&canonical, &tokens, &boundaries).map(|plan| (plan.end, plan.canonical_prefix)),
            scope.probe_ragged(&canonical, &ragged, &tokens, &boundaries).map(|plan| (plan.end, plan.canonical_prefix)),
        );
        // Sizes, modification times and the written head of every file in the store.
        let files = |dir: &Path| {
            let mut files: Vec<_> = fs::read_dir(dir).unwrap().map(|entry| {
                let path = entry.unwrap().path();
                let meta = fs::metadata(&path).unwrap();
                let mut head = vec![0; (meta.len() as usize).min(256 * PAGE_BYTES)];
                File::open(&path).unwrap().read_exact_at(&mut head, 0).unwrap();
                (path, meta.len(), meta.modified().unwrap(), head)
            }).collect();
            files.sort();
            files
        };
        let close = |dir: PathBuf, cache: Arc<SessionCache>| {
            Arc::into_inner(cache).unwrap().finish().unwrap();
            fs::remove_dir_all(dir).unwrap();
        };
        let found = (Some((1024, 1024)), Some((1536, 1024)));

        // Collection without any probe drops every record of the earlier generation.
        let (dir, cache) = open("none");
        collect(&cache);
        assert_eq!(plans(&CacheScope::durable(cache.clone())), (None, None));
        close(dir, cache);

        // A read-only probe finds the same plans, writes nothing and leaves collection as is.
        let (dir, cache) = open("peek");
        let before = (files(&dir), cache.store().io_counters().written_bytes);
        assert_eq!(plans(&CacheScope::durable(cache.clone()).read_only()), found);
        assert!(before == (files(&dir), cache.store().io_counters().written_bytes));
        collect(&cache);
        assert_eq!(plans(&CacheScope::durable(cache.clone())), (None, None));
        close(dir, cache);

        // A normal probe finds the same plans and touches them, so collection keeps them.
        let (dir, cache) = open("touch");
        assert_eq!(plans(&CacheScope::durable(cache.clone())), found);
        collect(&cache);
        assert_eq!(plans(&CacheScope::durable(cache.clone())), found);
        close(dir, cache);

        // A damaged ragged prefix record is a miss that only a normal read invalidates.
        let (dir, cache) = open("damage");
        let parent = ragged.blocks(&tokens, 1536)[5].key;
        let meta = ragged.anchor(parent, 1536, RAGGED_META_PART).key;
        let segment = fs::read_dir(&dir).unwrap().map(|entry| entry.unwrap().path())
            .find(|path| path.extension().is_some_and(|ext| ext == "seg")).unwrap();
        let (_, _, _, head) = files(&dir).into_iter().find(|file| file.0 == segment).unwrap();
        let pages: Vec<_> = head.chunks_exact(PAGE_BYTES).enumerate().filter(|(_, page)| {
            page[..RAGGED_META_BYTES] == 1024u64.to_le_bytes() && page[RAGGED_META_BYTES..].iter().all(|&byte| byte == 0)
        }).map(|(index, _)| index).collect();
        assert_eq!(pages.len(), 1, "one page holds the ragged prefix record");
        File::options().write(true).open(&segment).unwrap()
            .write_all_at(&[0xff], (pages[0] * PAGE_BYTES) as u64).unwrap();
        let peek = CacheScope::durable(cache.clone()).read_only();
        assert_eq!(plans(&peek), (Some((1024, 1024)), None));
        assert!(cache.store().indexed(meta));
        assert_eq!(plans(&CacheScope::durable(cache.clone())), (Some((1024, 1024)), None));
        assert!(!cache.store().indexed(meta));
        drop(peek);
        close(dir, cache);
    }

    #[test]
    fn deepseek_pinned_shard_fingerprint_ignores_atomic_replacement() {
        let dir = std::env::temp_dir().join(format!("vf-dsv41-pin-fp-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let root = fs::canonicalize(&dir).unwrap();
        let write_shard = |path: &Path, byte: u8| {
            let header = br#"{"w":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}"#;
            let mut raw = Vec::new();
            raw.extend_from_slice(&(header.len() as u64).to_le_bytes());
            raw.extend_from_slice(header);
            raw.extend_from_slice(&[byte; 4]);
            fs::write(path, raw).unwrap();
        };
        let shard = root.join("model.safetensors");
        let staged = root.join("model.safetensors.new");
        write_shard(&shard, 0x11);
        let pinned = File::open(&shard).unwrap();
        let config_bytes = br#"{"model_type":"deepseek_v41"}"#;
        let engram_digest = [0x22u8; 32];
        let cache = root.join("cache");

        let before = deepseek_weights_fingerprint_from_files(
            &root,
            Some(&cache),
            config_bytes,
            None,
            engram_digest,
            &[(shard.as_path(), &pinned)],
            None,
        )
        .unwrap();

        // Atomically replace the shard on disk while keeping the original fd open.
        write_shard(&staged, 0x33);
        fs::rename(&staged, &shard).unwrap();

        let from_pinned = deepseek_weights_fingerprint_from_files(
            &root,
            Some(&cache),
            config_bytes,
            None,
            engram_digest,
            &[(shard.as_path(), &pinned)],
            None,
        )
        .unwrap();
        assert_eq!(from_pinned, before);

        let reopened = File::open(&shard).unwrap();
        let from_reopened = deepseek_weights_fingerprint_from_files(
            &root,
            Some(&cache),
            config_bytes,
            None,
            engram_digest,
            &[(shard.as_path(), &reopened)],
            None,
        )
        .unwrap();
        assert_ne!(from_reopened, before);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pinned_source_opens_only_referenced_shards_beside_broken_unreferenced_links() {
        use std::os::unix::fs::symlink;

        let write_shard = |path: &Path, byte: u8| {
            let header = br#"{"w":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}"#;
            let mut raw = Vec::new();
            raw.extend_from_slice(&(header.len() as u64).to_le_bytes());
            raw.extend_from_slice(header);
            raw.extend_from_slice(&[byte; 4]);
            fs::write(path, raw).unwrap();
        };
        let index = br#"{"weight_map":{"a":"model-00002-of-00002.safetensors","b":"model-00001-of-00002.safetensors","c":"model-00001-of-00002.safetensors"}}"#;
        let cases: [(&str, Option<&[u8]>, &[&str]); 2] = [
            ("single", None, &["model.safetensors"]),
            ("indexed", Some(index), &["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]),
        ];
        for (label, index, shards) in cases {
            let dir = std::env::temp_dir().join(format!("vf-pinned-unreferenced-{label}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join("config.json"), br#"{"model_type":"qwen3_5"}"#).unwrap();
            if let Some(index) = index {
                fs::write(dir.join("model.safetensors.index.json"), index).unwrap();
            }
            for (i, shard) in shards.iter().enumerate() {
                write_shard(&dir.join(shard), 0x10 + i as u8);
            }
            let cache = dir.join("digests");
            let clean = weights_fingerprint_in_cache(&dir, Some(&cache)).unwrap();

            // A broken adapter link and an unreferenced shard must neither fail nor change the load.
            symlink(dir.join("missing.safetensors"), dir.join("adapter_model.safetensors")).unwrap();
            write_shard(&dir.join("lora.safetensors"), 0x7f);
            let source = PinnedSource::open(&dir).unwrap_or_else(|err| panic!("{label}: {err}"));
            let pinned: Vec<_> = source.files.iter().map(|(name, _)| name.to_str().unwrap()).collect();
            assert_eq!(pinned, shards, "{label}");
            assert!(source.shard(&dir.join("adapter_model.safetensors")).is_err(), "{label}");
            assert_eq!(source.fingerprint(Some(&cache)).unwrap(), clean, "{label}");
            assert_eq!(weights_fingerprint_in_cache(&dir, Some(&cache)).unwrap(), clean, "{label}");
            let _ = fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn nax_snapshot_epoch_separates_non_nax_and_invalidates_v1_cache() {
        const V1_DIALECT: &[u8] = b"vesperforge/session-snapshot/v1";
        const V3_DIALECT: &[u8] = b"vesperforge/session-snapshot/v3-nax";
        let domain = Domain::new([42; 32], vec![1, 2, 3]);
        let tokens = [7_u32; SNAPSHOT_BLOCK];
        let v1 = domain
            .keys_for_dialect(V1_DIALECT)
            .attention(None, SNAPSHOT_BLOCK as u64, &tokens, &[])
            .unwrap();
        let v3 = domain
            .keys_for_dialect(V3_DIALECT)
            .attention(None, SNAPSHOT_BLOCK as u64, &tokens, &[])
            .unwrap();
        let nax = domain
            .keys_for_dialect(snapshot_dialect_for(true, true))
            .attention(None, SNAPSHOT_BLOCK as u64, &tokens, &[])
            .unwrap();
        let nax_fp32 = domain
            .keys_for_dialect(snapshot_dialect_for(true, false))
            .attention(None, SNAPSHOT_BLOCK as u64, &tokens, &[])
            .unwrap();
        let non_nax = domain
            .keys_for_dialect(snapshot_dialect_for(false, false))
            .attention(None, SNAPSHOT_BLOCK as u64, &tokens, &[])
            .unwrap();
        assert_eq!(snapshot_dialect_for(true, true), DIALECT);
        assert_eq!(snapshot_dialect_for(true, false), NAX_FP32_DIALECT);
        assert_eq!(snapshot_dialect_for(false, false), NON_NAX_DIALECT);
        assert_eq!(snapshot_dialect_for(false, true), NON_NAX_DIALECT);
        // Process-baseline TF32 detection matches MLX's std::atoi(MLX_ENABLE_TF32) != 0
        // on NAX GPUs and stays stable across concurrent snapshot_dialect() probes.
        let env_tf32 = std::env::var("MLX_ENABLE_TF32").map_or(true, |raw| {
            let s = raw.trim_start();
            let (sign, rest) = if let Some(r) = s.strip_prefix('-') {
                (-1i64, r)
            } else if let Some(r) = s.strip_prefix('+') {
                (1i64, r)
            } else {
                (1i64, s)
            };
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            digits.parse::<i64>().map_or(0, |n| sign * n) != 0
        });
        let expected_tf32 = unsafe { vf_mlx_is_nax_available() } && env_tf32;
        assert_eq!(unsafe { vf_mlx_use_nax_tf32() }, expected_tf32);
        let expected_dialect = snapshot_dialect_for(unsafe { vf_mlx_is_nax_available() }, expected_tf32);
        let threads: Vec<_> = (0..4)
            .map(|_| std::thread::spawn(snapshot_dialect))
            .collect();
        for handle in threads {
            assert_eq!(handle.join().unwrap(), expected_dialect);
        }
        assert_ne!(nax.key, v1.key);
        assert_ne!(nax.key, v3.key);
        assert_ne!(nax_fp32.key, v1.key);
        assert_ne!(nax_fp32.key, v3.key);
        assert_ne!(non_nax.key, v1.key);
        assert_ne!(non_nax.key, v3.key);
        assert_ne!(nax.key, nax_fp32.key);
        assert_ne!(nax.key, non_nax.key);
        assert_ne!(nax_fp32.key, non_nax.key);

        let dir = std::env::temp_dir().join(format!("vf-epoch-invalidation-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let cache = Arc::new(SessionCache::open(&dir).unwrap());
        let scope = CacheScope::durable(cache.clone());
        let v1_domain = domain.keys_for_dialect(V1_DIALECT);
        let v1_block = v1_domain.attention(None, SNAPSHOT_BLOCK as u64, &tokens, &[]).unwrap();
        let mut anchor_feature = [0; 32];
        anchor_feature[..8].copy_from_slice(&0_u64.to_le_bytes());
        let v1_anchor = v1_domain
            .anchor(Some(v1_block.key), SNAPSHOT_BLOCK as u64, &[], &[anchor_feature])
            .unwrap();
        let mut queued = HashMap::new();
        assert!(scope.enqueue(&mut queued, 0, [0; 32], v1_block, b"legacy-v1-block", 0, &[], &|_| false).is_some());
        assert!(scope.enqueue(&mut queued, 0, [0; 32], v1_anchor, b"legacy-v1-anchor", 0, &[], &|_| false).is_some());
        drop(queued);
        drop(scope);
        Arc::into_inner(cache).unwrap().finish().unwrap();

        let reopened = Arc::new(SessionCache::open(&dir).unwrap());
        let scope = CacheScope::durable(reopened.clone());
        assert!(scope.present(v1_block.key));
        assert!(scope.present(v1_anchor.key));

        let nax_domain = domain.keys_for_dialect(snapshot_dialect_for(true, true));
        let nax_block = nax_domain.attention(None, SNAPSHOT_BLOCK as u64, &tokens, &[]).unwrap();
        let nax_anchor = nax_domain
            .anchor(Some(nax_block.key), SNAPSHOT_BLOCK as u64, &[], &[anchor_feature])
            .unwrap();
        assert!(!scope.present(nax_block.key));
        assert!(!scope.present(nax_anchor.key));

        let nax_fp32_domain = domain.keys_for_dialect(snapshot_dialect_for(true, false));
        let nax_fp32_block = nax_fp32_domain.attention(None, SNAPSHOT_BLOCK as u64, &tokens, &[]).unwrap();
        assert!(!scope.present(nax_fp32_block.key));

        let non_nax_domain = domain.keys_for_dialect(snapshot_dialect_for(false, false));
        let non_nax_block = non_nax_domain.attention(None, SNAPSHOT_BLOCK as u64, &tokens, &[]).unwrap();
        assert!(!scope.present(non_nax_block.key));

        drop(scope);
        Arc::into_inner(reopened).unwrap().finish().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn inkling2_pinned_source_pins_single_shard_quant_config_and_mtp_sidecar() {
        let dir = std::env::temp_dir().join(format!("vf-inkling2-pinned-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let write_shard = |path: &Path, byte: u8| {
            let header = br#"{"w":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}"#;
            let mut raw = Vec::new();
            raw.extend_from_slice(&(header.len() as u64).to_le_bytes());
            raw.extend_from_slice(header);
            raw.extend_from_slice(&[byte; 4]);
            fs::write(path, raw).unwrap();
        };
        fs::write(
            dir.join("config.json"),
            br#"{"model_type":"inkling2_loop","architectures":["Inkling2LoopForConditionalGeneration"]}"#,
        )
        .unwrap();
        fs::write(dir.join("hf_quant_config.json"), br#"{"producer":{"name":"modelopt"}}"#).unwrap();
        write_shard(&dir.join("model-00001-of-00001.safetensors"), 0x11);
        write_shard(&dir.join("mtp.safetensors"), 0x22);

        let cache = dir.join("digests");
        let source = PinnedSource::open(&dir).unwrap();
        let pinned: Vec<_> = source.files.iter().map(|(name, _)| name.to_str().unwrap()).collect();
        assert_eq!(pinned, vec!["model-00001-of-00001.safetensors", "mtp.safetensors"]);
        let baseline = source.fingerprint(Some(&cache)).unwrap();
        assert_eq!(weights_fingerprint_in_cache(&dir, Some(&cache)).unwrap(), baseline);

        // Mutating the sidecar mtp.safetensors must change the fingerprint.
        write_shard(&dir.join("mtp.safetensors"), 0x33);
        let after_mtp = weights_fingerprint_in_cache(&dir, Some(&cache)).unwrap();
        assert_ne!(after_mtp, baseline);

        // Mutating hf_quant_config.json must also change the fingerprint.
        fs::write(dir.join("hf_quant_config.json"), br#"{"producer":{"name":"modelopt","v":2}}"#).unwrap();
        let after_quant = weights_fingerprint_in_cache(&dir, Some(&cache)).unwrap();
        assert_ne!(after_quant, after_mtp);

        // Removing the optional mtp.safetensors still succeeds and changes the fingerprint.
        fs::remove_file(dir.join("mtp.safetensors")).unwrap();
        let without_mtp = PinnedSource::open(&dir).unwrap();
        let names: Vec<_> = without_mtp.files.iter().map(|(name, _)| name.to_str().unwrap()).collect();
        assert_eq!(names, vec!["model-00001-of-00001.safetensors"]);
        assert_ne!(without_mtp.fingerprint(Some(&cache)).unwrap(), after_quant);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn block_chain_incremental_matches_full_blocks_across_growth_reset_and_truncation() {
        let domain = Domain::new([42; 32], vec![1, 2, 3]);
        let tokens: Vec<u32> = (0..(SNAPSHOT_BLOCK * 6 + 37)).map(|i| (i as u32).wrapping_mul(31) ^ 7).collect();
        let mut chain = BlockChain::default();

        for chunks in 1..=6 {
            let end = chunks * SNAPSHOT_BLOCK;
            let expected = domain.blocks(&tokens, end);
            let actual = chain.extend_to(&domain, &tokens, end);
            assert_eq!(actual, expected.as_slice(), "mismatch at chunk {chunks}");
        }

        // Calling with the same end is a no-op and stays bit-exact.
        let end_6 = 6 * SNAPSHOT_BLOCK;
        assert_eq!(chain.extend_to(&domain, &tokens, end_6), domain.blocks(&tokens, end_6).as_slice());

        // Truncating back to an earlier boundary reuses the exact prefix.
        let end_2 = 2 * SNAPSHOT_BLOCK;
        assert_eq!(chain.extend_to(&domain, &tokens, end_2), domain.blocks(&tokens, end_2).as_slice());

        // Growing again after truncation matches full recomputation.
        let end_4 = 4 * SNAPSHOT_BLOCK;
        assert_eq!(chain.extend_to(&domain, &tokens, end_4), domain.blocks(&tokens, end_4).as_slice());

        // Anchors stay lazy during extend_to and match full derivation when requested.
        assert!(chain.anchors.is_empty());
        let expected: Vec<BlockKey> = chain
            .blocks
            .iter()
            .map(|block| domain.anchor(block.key, block.end as usize, 0).key)
            .collect();
        assert_eq!(chain.ensure_anchors(&domain), expected.as_slice());

        // Clearing and rebuilding for a new prompt matches full recomputation.
        let other: Vec<u32> = (0..(SNAPSHOT_BLOCK * 3)).map(|i| (i as u32) + 999).collect();
        chain.clear();
        let end_3 = 3 * SNAPSHOT_BLOCK;
        assert_eq!(chain.extend_to(&domain, &other, end_3), domain.blocks(&other, end_3).as_slice());

        // Non-block-aligned suffix is ignored just like Domain::blocks.
        assert_eq!(chain.extend_to(&domain, &other, SNAPSHOT_BLOCK - 1), &[]);
    }

    /// A snapshot store under test: a context store directory or a bounded memory store.
    enum Backend {
        Disk { dir: PathBuf, cache: Option<Arc<SessionCache>> },
        Memory(Arc<MemoryStore>),
    }

    impl Backend {
        fn each(name: &str) -> [Self; 2] {
            let dir = std::env::temp_dir().join(format!("vf-{name}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            [Self::Disk { dir, cache: None }, Self::Memory(MemoryStore::new(1 << 30))]
        }

        fn scope(&mut self) -> CacheScope {
            match self {
                Self::Disk { dir, cache } => {
                    CacheScope::durable(cache.get_or_insert_with(|| Arc::new(SessionCache::open(dir).unwrap())).clone())
                }
                Self::Memory(store) => CacheScope::memory(store.clone()),
            }
        }

        /// Make every queued record durable and start a new scope over the same records.
        fn reopen(&mut self) -> CacheScope {
            if let Self::Disk { cache, .. } = self
                && let Some(cache) = cache.take()
            {
                Arc::into_inner(cache).unwrap().finish().unwrap();
            }
            self.scope()
        }

        fn disk_reads(&self) -> u64 {
            match self {
                Self::Disk { cache: Some(cache), .. } => cache.store().io_counters().read_bytes,
                _ => 0,
            }
        }

        fn finish(mut self) {
            self.reopen();
            if let Self::Disk { dir, cache } = self {
                drop(cache);
                let _ = fs::remove_dir_all(dir);
            }
        }
    }

    #[test]
    fn storing_a_stored_snapshot_again_reads_no_payload() {
        for mut backend in Backend::each("anchor-noread") {
            let domain = Domain::new([9; 32], vec![5]);
            let tokens: Vec<u32> = (0..512).collect();
            let tip = backend.scope().store(&domain, &tokens, 512, |ends, sink| {
                ends.iter().all(|&end| sink(SnapshotRecord::Block { end: end as usize, bytes: b"block", cells: 0 }))
                    && sink(SnapshotRecord::Anchor { end: 512, bytes: b"anchor" })
            });
            // A second lane over the same prompt finds every record stored without reading one.
            let scope = backend.reopen();
            let before = backend.disk_reads();
            let again = scope.store(&domain, &tokens, 512, |_, _| {
                panic!("a stored snapshot should not export again");
            });
            assert_eq!(backend.disk_reads(), before);
            assert!(tip.is_some());
            assert_eq!(again, tip);
            drop(scope);
            backend.finish();
        }
    }

    #[test]
    fn mixed_writer_keeps_a_complete_pure_ragged_snapshot() {
        for mut backend in Backend::each("ragged-pure") {
            let scope = backend.scope();
            let canonical = Domain::new([7; 32], vec![0]);
            let ragged = Domain::new([7; 32], vec![0, 1]);
            let tokens: Vec<u32> = (0..512).collect();
            let export = |blocks: &[u64], sink: &mut dyn FnMut(SnapshotRecord<'_>) -> bool| {
                blocks.iter().all(|&end| sink(SnapshotRecord::Block {
                    end: end as usize, bytes: b"block", cells: 0,
                })) && sink(SnapshotRecord::Anchor { end: 512, bytes: b"anchor" })
            };
            scope.store(&canonical, &tokens, 512, export).unwrap();
            let tip = scope.store(&ragged, &tokens, 512, export).unwrap();
            drop(scope);

            let scope = backend.reopen();
            let reused = scope.store_ragged(&canonical, &ragged, 256, &tokens, 512, |_, _| {
                panic!("a complete ragged snapshot should not export again");
            });
            assert_eq!(reused, Some(tip));
            let plan = scope.probe_ragged(&canonical, &ragged, &tokens, &[512]).unwrap();
            assert_eq!(plan.canonical_prefix, 0);
            assert_eq!(scope.load(&plan).unwrap().anchor(), b"anchor");
            drop(scope);
            backend.finish();
        }
    }

    #[test]
    fn ragged_snapshot_reuses_canonical_prefix_and_exports_only_suffix() {
        for mut backend in Backend::each("ragged-prefix") {
            let scope = backend.scope();
            let canonical = Domain::new([7; 32], vec![0]);
            let ragged = Domain::new([7; 32], vec![0, 1]);
            let tokens: Vec<u32> = (0..2048).collect();

            // Canonical prefill stores four blocks through token 1024.
            let mut exported_canon = Vec::new();
            assert!(scope.store(&canonical, &tokens, 1024, |missing, sink| {
                exported_canon = missing.to_vec();
                missing.iter().all(|&end| {
                    let b = vec![(end / 256) as u8; 16];
                    sink(SnapshotRecord::Block { end: end as usize, bytes: &b, cells: 0 })
                }) && sink(SnapshotRecord::Anchor { end: 1024, bytes: b"canon-1024" })
            }).is_some());
            assert_eq!(exported_canon, [256, 512, 768, 1024]);

            // The ragged snapshot reuses four canonical blocks and exports the two suffix blocks.
            let mut exported_rag1 = Vec::new();
            assert!(scope.store_ragged(&canonical, &ragged, 1024, &tokens, 1536, |missing, sink| {
                exported_rag1 = missing.to_vec();
                missing.iter().all(|&end| {
                    let b = vec![100 + (end / 256) as u8; 16];
                    sink(SnapshotRecord::Block { end: end as usize, bytes: &b, cells: 0 })
                }) && sink(SnapshotRecord::Anchor { end: 1536, bytes: b"rag-1536" })
            }).is_some());
            assert_eq!(exported_rag1, [1280, 1536]);
            drop(scope);

            let scope = backend.reopen();
            let boundaries = [256, 512, 768, 1024, 1280, 1536, 1792, 2048];
            // An exact lane finds the canonical snapshot at token 1024.
            let c_plan = scope.probe(&canonical, &tokens, &boundaries).unwrap();
            assert_eq!(c_plan.end, 1024);
            assert_eq!(c_plan.canonical_prefix, 1024);
            // An auto lane finds the ragged snapshot at token 1536 with a canonical prefix of 1024 tokens.
            let r_plan = scope.probe_ragged(&canonical, &ragged, &tokens, &boundaries).unwrap();
            assert_eq!(r_plan.end, 1536);
            assert_eq!(r_plan.canonical_prefix, 1024);
            let restored = scope.load(&r_plan).unwrap();
            assert_eq!(restored.anchor(), b"rag-1536");
            assert_eq!(restored.block_count(), 6);
            assert_eq!((*restored.read_block(0).unwrap()).as_ref(), &[1u8; 16]);
            assert_eq!((*restored.read_block(3).unwrap()).as_ref(), &[4u8; 16]);
            assert_eq!((*restored.read_block(4).unwrap()).as_ref(), &[105u8; 16]);
            assert_eq!((*restored.read_block(5).unwrap()).as_ref(), &[106u8; 16]);

            // Extending the ragged snapshot to token 2048 exports two more blocks.
            let mut exported_rag2 = Vec::new();
            assert!(scope.store_ragged(&canonical, &ragged, restored.canonical_prefix, &tokens, 2048, |missing, sink| {
                exported_rag2 = missing.to_vec();
                missing.iter().all(|&end| {
                    let b = vec![100 + (end / 256) as u8; 16];
                    sink(SnapshotRecord::Block { end: end as usize, bytes: &b, cells: 0 })
                }) && sink(SnapshotRecord::Anchor { end: 2048, bytes: b"rag-2048" })
            }).is_some());
            assert_eq!(exported_rag2, [1792, 2048]);
            drop(restored);
            drop(scope);
            backend.finish();
        }
    }

    #[test]
    fn vision_pad_tokens_are_structurally_excluded_from_snapshot_store_and_probe() {
        for mut backend in Backend::each("sc-vision-gate") {
            let qwen_scope = backend.scope().with_vision_pad_tokens([248056, 248057]);
            let domain = Domain::new([7u8; 32], b"qwen-test".to_vec());
            let ragged = Domain::new([7u8; 32], b"qwen-test-ragged".to_vec());

            // Image pad placed in the tail AFTER SNAPSHOT_BLOCK must still block prefix store/probe.
            let mut tail_media: Vec<u32> = (0..(SNAPSHOT_BLOCK * 2)).map(|i| i as u32 + 1).collect();
            tail_media[SNAPSHOT_BLOCK + 5] = 248056;
            assert!(qwen_scope.store(&domain, &tail_media, SNAPSHOT_BLOCK, |_, _| true).is_none());
            assert!(qwen_scope.probe(&domain, &tail_media, &[SNAPSHOT_BLOCK]).is_none());
            assert!(qwen_scope.probe_ragged(&domain, &ragged, &tail_media, &[SNAPSHOT_BLOCK]).is_none());

            // GLM's 154854/154855 are ordinary text tokens on Qwen and must NOT be blocked.
            let mut qwen_text: Vec<u32> = (0..(SNAPSHOT_BLOCK * 2)).map(|i| i as u32 + 1).collect();
            qwen_text[10] = 154854;
            assert!(!qwen_scope.has_vision_pad(&qwen_text));
            drop(qwen_scope);
            backend.finish();
        }
    }

    fn store_snapshot(scope: &CacheScope, domain: &Domain, tokens: &[u32], anchor: &[u8]) -> Option<BlockKey> {
        let end = tokens.len();
        scope.store(domain, tokens, end, |ends, sink| {
            ends.iter().all(|&end| sink(SnapshotRecord::Block { end: end as usize, bytes: b"block", cells: 0 }))
                && sink(SnapshotRecord::Anchor { end, bytes: anchor })
        })
    }

    #[test]
    fn memory_scope_exports_each_block_once_when_the_chain_outgrows_the_limit() {
        use crate::context_store::segment::PAGE_BYTES;

        // The limit holds three of the ten blocks a long prefill exports boundary by boundary.
        let store = MemoryStore::new(3 * PAGE_BYTES as u64);
        let scope = CacheScope::memory(store.clone());
        let domain = Domain::new([13; 32], vec![1]);
        let tokens: Vec<u32> = (0..2560).collect();
        let mut chain = BlockChain::default();
        let mut exported = 0_usize;
        let mut stopped = None;
        for boundary in 1..=10 {
            let stored = scope.store_parts(&domain, Some(&mut chain), None, &tokens, boundary * 256, false, |missing, sink| {
                missing.iter().all(|&end| {
                    exported += PAGE_BYTES;
                    sink(SnapshotRecord::Block { end: end as usize, bytes: &[boundary as u8; PAGE_BYTES], cells: 0 })
                })
            });
            if stored.is_none() && stopped.is_none() {
                stopped = Some(boundary);
            }
        }
        // Once the chain fills the store, the next block does not fit without evicting the
        // chain itself, so the lane stops and never copies more than its chain.
        assert!(exported <= 10 * PAGE_BYTES, "exported {exported} bytes");
        assert_eq!(stopped, Some(4));
        assert_eq!(store.stats().evictions, 0);
        assert!(chain.abandoned);
        chain.clear();
        assert!(!chain.abandoned && chain.stored == 0);
    }

    #[test]
    fn memory_temporary_scope_reads_shared_records_and_drops_its_own() {
        let store = MemoryStore::new(1 << 30);
        let shared = CacheScope::memory(store.clone());
        let domain = Domain::new([11; 32], vec![1]);
        let first: Vec<u32> = (0..512).collect();
        let second: Vec<u32> = (1000..1512).collect();
        assert!(store_snapshot(&shared, &domain, &first, b"shared").is_some());

        let id = store.open_scope();
        let temporary = CacheScope::memory_scope(store.clone(), id);
        // A temporary scope reads shared records and writes only its own.
        assert_eq!(temporary.find(&domain, &first, &[512]).unwrap().anchor(), b"shared");
        assert!(store_snapshot(&temporary, &domain, &second, b"private").is_some());
        assert!(shared.probe(&domain, &second, &[512]).is_none());
        assert_eq!(temporary.find(&domain, &second, &[512]).unwrap().anchor(), b"private");
        // Another temporary scope never sees it, and releasing the scope drops it.
        let other = CacheScope::memory_scope(store.clone(), store.open_scope());
        assert!(other.probe(&domain, &second, &[512]).is_none());
        store.release_scope(id);
        assert!(temporary.probe(&domain, &second, &[512]).is_none());
        assert!(temporary.probe(&domain, &first, &[512]).is_some());
    }

    #[test]
    fn memory_scope_skips_captures_under_pressure_and_misses_after_eviction() {
        let store = MemoryStore::new(1 << 30);
        let scope = CacheScope::memory(store.clone());
        let domain = Domain::new([12; 32], vec![1]);
        let tokens: Vec<u32> = (0..768).collect();
        store.set_paused(true);
        assert!(store_snapshot(&scope, &domain, &tokens, b"paused").is_none());
        assert_eq!(store.stats().records, 0);
        store.set_paused(false);
        let tip = store_snapshot(&scope, &domain, &tokens, b"anchor");
        assert!(tip.is_some());
        let plan = scope.probe(&domain, &tokens, &[768]).unwrap();
        // Evicting any block or the anchor turns the snapshot into a miss, never a partial restore.
        store.reclaim(1);
        assert!(scope.probe(&domain, &tokens, &[768]).is_none() || scope.load(&plan).is_none());
        assert!(store.clear() > 0);
        assert!(scope.load(&plan).is_none());
        assert_eq!(store_snapshot(&scope, &domain, &tokens, b"anchor"), tip);
        assert!(store.clear_weights(domain.weights) > 0);
        assert!(scope.probe(&domain, &tokens, &[768]).is_none());
    }


    /// Two turns of one conversation in a memory store of `limit` bytes: the first stores a
    /// snapshot at 512, the second restores it and stores one at 1024 boundary by boundary.
    /// Return the store, its scope, the domain, the tokens and whether the second turn stored.
    fn two_turns(limit: u64) -> (Arc<MemoryStore>, CacheScope, Domain, Vec<u32>, bool) {
        let tokens: Vec<u32> = (0..1280).collect();
        let store = MemoryStore::new(limit);
        let scope = CacheScope::memory(store.clone());
        let domain = Domain::new([14; 32], vec![1]);
        assert!(store_snapshot(&scope, &domain, &tokens[..512], b"first").is_some());
        let plan = scope.probe(&domain, &tokens[..1024], &[256, 512, 768]).unwrap();
        assert_eq!(plan.end, 512);
        assert!(scope.load(&plan).is_some());
        let mut chain = BlockChain::default();
        let mut stored = true;
        for end in [768, 1024] {
            let export = |missing: &[u64], sink: &mut dyn FnMut(SnapshotRecord<'_>) -> bool| {
                missing.iter().all(|&end| sink(SnapshotRecord::Block { end: end as usize, bytes: b"block", cells: 0 }))
                    && sink(SnapshotRecord::Anchor { end, bytes: b"second" })
            };
            stored &= scope.store_parts(&domain, Some(&mut chain), None, &tokens, end, end == 1024, export).is_some();
        }
        (store, scope, domain, tokens, stored)
    }

    #[test]
    fn memory_eviction_takes_the_deepest_snapshot_first_and_keeps_shallower_prefixes() {
        use crate::context_store::segment::PAGE_BYTES;

        let boundaries = [256, 512, 768, 1024];
        // Reclaimed records and the deepest prefix a later turn still restores. Every record is
        // one page. The second turn leaves the anchor at 1024, blocks 4 and 3, the anchor at
        // 512 and blocks 2 and 1 in eviction order.
        for (reclaimed, expected) in [(0, Some(1024)), (1, Some(512)), (2, Some(512)), (3, Some(512)), (4, None)] {
            let (store, scope, domain, tokens, stored) = two_turns(1 << 30);
            assert!(stored);
            assert_eq!(store.stats().records, 6);
            assert_eq!(store.reclaim(reclaimed * PAGE_BYTES as u64), reclaimed * PAGE_BYTES as u64);
            let hit = scope.probe(&domain, &tokens, &boundaries);
            assert_eq!(hit.as_ref().map(|plan| plan.end), expected, "after reclaiming {reclaimed} records");
            if let Some(plan) = hit {
                assert!(scope.load(&plan).is_some());
            }
        }
    }

    #[test]
    fn memory_reclaims_old_anchors_before_the_previous_prompt_snapshot() {
        use crate::context_store::segment::PAGE_BYTES;

        let lengths = [
            4283, 4493, 4714, 4924, 5145, 5355, 5576, 5786, 6007, 6217, 6438, 6648, 6869, 7079,
            9182, 11211, 13385, 15458, 17534, 19611, 21743, 23829, 25917, 27957, 30076, 32166, 34243,
        ];
        // Scale a 17 MiB attention block to one page and a 147 MiB anchor to nine pages.
        const PREFILL_CHUNK: usize = 1024;
        let page = PAGE_BYTES as u64;
        let store = MemoryStore::new(482 * page);
        let scope = CacheScope::memory(store.clone());
        let domain = Domain::new([19; 32], vec![1]);
        let block = [5; PAGE_BYTES];
        let anchor = vec![7; 9 * PAGE_BYTES - ANCHOR_HEADER];
        let mut previous = 0;
        let mut hits = Vec::new();
        let mut expected = Vec::new();
        let tokens: Vec<u32> = (0..lengths[lengths.len() - 1] as u32).collect();
        for (turn, length) in lengths.into_iter().enumerate() {
            // Admission can reclaim bytes even when the store has room for another snapshot.
            // These bursts are large enough to evict two anchors under deepest-first eviction.
            if [20, 22, 24, 26].contains(&turn) {
                assert!(store.reclaim(25 * page) >= 25 * page);
            }
            let prompt = &tokens[..length];
            let boundaries: Vec<_> = (PREFILL_CHUNK..length).step_by(PREFILL_CHUNK).collect();
            let tip = *boundaries.last().unwrap();
            let restored = scope.probe(&domain, prompt, &boundaries).map_or(0, |plan| {
                let restored = scope.load(&plan).unwrap();
                assert_eq!(restored.anchor(), anchor);
                assert!((0..restored.block_count()).all(|index| restored.read_block(index).is_some()));
                plan.end
            });
            hits.push(restored);
            expected.push(previous);
            let mut chain = BlockChain::default();
            for end in boundaries.into_iter().filter(|&end| end > restored) {
                let write_anchor = end == tip || shared_prefix_boundary(end);
                let capture = scope.store_parts(
                    &domain, Some(&mut chain), None, prompt, end, write_anchor,
                    |missing, sink| {
                        missing.iter().all(|&end| {
                            sink(SnapshotRecord::Block { end: end as usize, bytes: &block, cells: 0 })
                        }) && (!write_anchor || sink(SnapshotRecord::Anchor { end, bytes: &anchor }))
                    },
                );
                assert!(capture.is_some(), "capture at {end} for {length} tokens");
            }
            previous = tip;
        }
        assert_eq!(hits, expected);
        let mut branch = tokens[..6144].to_vec();
        branch[4096..].fill(u32::MAX);
        assert_eq!(scope.probe(&domain, &branch, &[2048, 4096, 5120]).unwrap().end, 4096);
    }

    #[test]
    fn memory_reclaims_old_anchors_before_the_latest_snapshot_and_its_blocks() {
        use crate::context_store::segment::PAGE_BYTES;

        let page = PAGE_BYTES as u64;
        let store = MemoryStore::new(8 * page);
        let scope = CacheScope::memory(store.clone());
        let domain = Domain::new([20; 32], vec![1]);
        let tokens: Vec<u32> = (0..1024).collect();
        let boundaries = [256, 512, 768, 1024];
        let anchors = boundaries.map(|end| store_snapshot(&scope, &domain, &tokens[..end], b"anchor").unwrap());
        assert_eq!(scope.probe(&domain, &tokens, &boundaries).unwrap().end, 1024);
        assert_eq!(store.stats().records, 8);

        for (step, evicted) in [1, 0, 3].into_iter().enumerate() {
            assert_eq!(store.reclaim(page), page);
            assert_eq!(store.stats().records, 7 - step as u64);
            assert!(!store.contains(SHARED_SCOPE, anchors[evicted]), "anchor {}", boundaries[evicted]);
        }
        let plan = scope.probe(&domain, &tokens, &boundaries).unwrap();
        assert_eq!(plan.end, 768);
        assert_eq!(scope.load(&plan).unwrap().anchor(), b"anchor");
    }

    #[test]
    fn memory_restore_reads_leave_the_root_block_last_in_eviction_order() {
        use crate::context_store::segment::PAGE_BYTES;

        let (store, scope, domain, tokens, _) = two_turns(1 << 30);
        let plan = scope.probe(&domain, &tokens, &[1024]).unwrap();
        let restored = scope.load(&plan).unwrap();
        // A restore streams the blocks from the root. Reading changes no eviction order.
        for index in 0..restored.block_count() {
            assert!(restored.read_block(index).is_some());
        }
        drop(restored);
        assert_eq!(store.reclaim(5 * PAGE_BYTES as u64), 5 * PAGE_BYTES as u64);
        assert_eq!(store.stats().records, 1);
        assert!(store.contains(SHARED_SCOPE, plan.blocks[0]));
    }

    #[test]
    fn memory_capture_into_a_full_store_never_leaves_a_broken_snapshot() {
        use crate::context_store::segment::PAGE_BYTES;

        // Four pages hold the first snapshot and one more block. The second turn cannot fit
        // without evicting the snapshot it extends, so it stops and keeps 512.
        // Five pages hold the second snapshot once its anchor replaces the anchor at 512.
        for (pages, stored, expected) in [(4, false, 512), (5, true, 1024)] {
            let (store, scope, domain, tokens, done) = two_turns(pages * PAGE_BYTES as u64);
            assert_eq!(done, stored, "{pages} pages");
            let plan = scope.probe(&domain, &tokens, &[256, 512, 768, 1024]).expect("a restorable prefix");
            assert_eq!(plan.end, expected, "{pages} pages");
            assert!(scope.load(&plan).is_some());
            // A capture that stopped wrote no anchor at 1024.
            let tip = domain.anchor(domain.blocks(&tokens, 1024)[3].key, 1024, 0).key;
            assert_eq!(store.contains(SHARED_SCOPE, tip), stored, "{pages} pages");
            assert_eq!(store.stats().records, pages, "{pages} pages");
            if !stored {
                // The block past the last anchor goes first, so pressure keeps 512.
                assert_eq!(store.reclaim(PAGE_BYTES as u64), PAGE_BYTES as u64);
                let plan = scope.probe(&domain, &tokens, &[256, 512, 768, 1024]).expect("512 after pressure");
                assert_eq!(plan.end, 512);
            }
        }
    }

    #[test]
    fn memory_ragged_capture_into_a_full_store_keeps_the_canonical_snapshot() {
        use crate::context_store::segment::PAGE_BYTES;

        // Five pages hold the canonical snapshot at 512 and the two ragged blocks. The ragged
        // metadata and anchor need two more pages, and only the canonical anchor could make
        // room, so the store takes neither and keeps 512.
        let tokens: Vec<u32> = (0..1280).collect();
        let store = MemoryStore::new(5 * PAGE_BYTES as u64);
        let scope = CacheScope::memory(store.clone());
        let canonical = Domain::new([16; 32], b"canonical".to_vec());
        let ragged = Domain::new([16; 32], b"ragged".to_vec());
        assert!(store_snapshot(&scope, &canonical, &tokens[..512], b"canonical").is_some());
        let export = |missing: &[u64], sink: &mut dyn FnMut(SnapshotRecord<'_>) -> bool| {
            missing.iter().all(|&end| sink(SnapshotRecord::Block { end: end as usize, bytes: b"block", cells: 0 }))
                && sink(SnapshotRecord::Anchor { end: 1024, bytes: b"ragged" })
        };
        assert!(scope.store_ragged(&canonical, &ragged, 512, &tokens, 1024, export).is_none());
        let parent = ragged.blocks(&tokens, 1024)[3].key;
        for part in [0, RAGGED_META_PART] {
            assert!(!store.contains(SHARED_SCOPE, ragged.anchor(parent, 1024, part).key));
        }
        assert_eq!(scope.probe(&canonical, &tokens, &[256, 512, 768, 1024]).map(|plan| plan.end), Some(512));
        assert_eq!(store.stats().evictions, 0);
    }

    #[test]
    fn memory_probe_hit_survives_admission_pressure_before_its_load() {
        use crate::context_store::segment::PAGE_BYTES;

        let store = MemoryStore::new(1 << 30);
        let scope = CacheScope::memory(store.clone());
        let domain = Domain::new([17; 32], vec![1]);
        let older: Vec<u32> = (0..512).collect();
        let newer: Vec<u32> = (5000..5512).collect();
        assert!(store_snapshot(&scope, &domain, &older, b"older").is_some());
        assert!(store_snapshot(&scope, &domain, &newer, b"newer").is_some());
        // The older conversation returns. Its hit outlives the newer chain under pressure.
        let plan = scope.probe(&domain, &older, &[256, 512]).unwrap();
        assert_eq!(store.reclaim(PAGE_BYTES as u64), PAGE_BYTES as u64);
        assert_eq!(scope.load(&plan).unwrap().anchor(), b"older");
        assert!(scope.probe(&domain, &newer, &[256, 512]).is_none());
    }

    #[test]
    fn memory_ragged_snapshot_keeps_its_canonical_prefix_anchor_under_pressure() {
        use crate::context_store::segment::PAGE_BYTES;

        let tokens: Vec<u32> = (0..1280).collect();
        let boundaries = [256, 512, 768, 1024];
        let export = |missing: &[u64], sink: &mut dyn FnMut(SnapshotRecord<'_>) -> bool| {
            missing.iter().all(|&end| sink(SnapshotRecord::Block { end: end as usize, bytes: b"block", cells: 0 }))
                && sink(SnapshotRecord::Anchor { end: 1024, bytes: b"ragged" })
        };
        // Reclaimed records and the deepest canonical and ragged hits. The ragged snapshot at
        // 1024 shares the canonical blocks below 512 and leaves its anchor and metadata, its
        // own blocks 4 and 3, the canonical anchor at 512 and blocks 2 and 1 in eviction order.
        for (reclaimed, canonical_hit, ragged_hit) in
            [(0, Some(512), Some(1024)), (1, Some(512), None), (4, Some(512), None), (5, None, None)]
        {
            let store = MemoryStore::new(1 << 30);
            let scope = CacheScope::memory(store.clone());
            let canonical = Domain::new([15; 32], b"canonical".to_vec());
            let ragged = Domain::new([15; 32], b"ragged".to_vec());
            assert!(store_snapshot(&scope, &canonical, &tokens[..512], b"canonical").is_some());
            assert!(scope.store_ragged(&canonical, &ragged, 512, &tokens, 1024, export).is_some());
            assert_eq!(store.stats().records, 7);
            let plan = scope.probe_ragged(&canonical, &ragged, &tokens, &boundaries).unwrap();
            assert_eq!((plan.end, plan.canonical_prefix), (1024, 512));
            assert!(scope.load(&plan).is_some());
            assert_eq!(store.reclaim(reclaimed * PAGE_BYTES as u64), reclaimed * PAGE_BYTES as u64);
            let exact = scope.probe(&canonical, &tokens, &boundaries).map(|plan| plan.end);
            let auto = scope.probe_ragged(&canonical, &ragged, &tokens, &boundaries).map(|plan| plan.end);
            assert_eq!((exact, auto), (canonical_hit, ragged_hit), "after reclaiming {reclaimed} records");
        }
    }

    #[test]
    fn memory_reclaims_old_canonical_anchors_before_a_ragged_snapshot() {
        use crate::context_store::segment::PAGE_BYTES;

        let page = PAGE_BYTES as u64;
        let store = MemoryStore::new(1 << 30);
        let scope = CacheScope::memory(store.clone());
        let canonical = Domain::new([21; 32], b"canonical".to_vec());
        let ragged = Domain::new([21; 32], b"ragged".to_vec());
        let canonical_prefix = 19456;
        let ragged_end = 21504;
        let tokens: Vec<u32> = (0..ragged_end as u32).collect();
        let anchor = vec![7; 9 * PAGE_BYTES - ANCHOR_HEADER];
        let older = [5120, 9216, 15360].map(|end| {
            store_snapshot(&scope, &canonical, &tokens[..end], &anchor).unwrap()
        });
        assert!(store_snapshot(&scope, &canonical, &tokens[..canonical_prefix], &anchor).is_some());
        let export = |missing: &[u64], sink: &mut dyn FnMut(SnapshotRecord<'_>) -> bool| {
            missing.iter().all(|&end| sink(SnapshotRecord::Block { end: end as usize, bytes: b"block", cells: 0 }))
                && sink(SnapshotRecord::Anchor { end: ragged_end, bytes: &anchor })
        };
        assert!(scope.store_ragged(&canonical, &ragged, canonical_prefix, &tokens, ragged_end, export).is_some());
        assert_eq!(store.reclaim(25 * page), 27 * page);
        assert!(older.into_iter().all(|key| !store.contains(SHARED_SCOPE, key)));

        let boundaries = [canonical_prefix, ragged_end];
        let plan = scope.probe_ragged(&canonical, &ragged, &tokens, &boundaries).unwrap();
        assert_eq!((plan.end, plan.canonical_prefix), (ragged_end, canonical_prefix));
        assert_eq!(scope.load(&plan).unwrap().anchor(), anchor);
        let exact = scope.probe(&canonical, &tokens, &boundaries).unwrap();
        assert_eq!(exact.end, canonical_prefix);
        assert_eq!(scope.load(&exact).unwrap().anchor(), anchor);
    }

    #[test]
    fn should_use_paged_restore_respects_host_metal_and_inflight_budgets() {
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;

        // (cold, host available, metal headroom, reserved in flight, host reserve, metal reserve, paged)
        let cases: [(u64, Option<u64>, Option<u64>, u64, u64, u64, bool); 13] = [
            // 64 GiB host, Qwen4 200K: 3.79 GiB cold, 15.2 GiB available, 18.5 GiB headroom and
            // 10.4 GiB low watermark leave 4.9 GiB -> Resident.
            (3_880 * MIB, Some(15_590 * MIB), Some(18_975 * MIB), 0, 10_617 * MIB, 10_617 * MIB, false),
            // The cold K/V fills the tighter budget exactly -> Resident. One byte more -> Paged.
            (20 * GIB, Some(30 * GIB), Some(28 * GIB), 0, 8 * GIB, 8 * GIB, false),
            (20 * GIB + 1, Some(30 * GIB), Some(28 * GIB), 0, 8 * GIB, 8 * GIB, true),
            // 64 GiB host, Qwen4 1M (20 GiB) with 26 GiB available and 8 GiB reserve -> 18 GiB -> Paged.
            (20 * GIB, Some(26 * GIB), Some(40 * GIB), 0, 8 * GIB, 8 * GIB, true),
            // XNU memory pressure warning/critical (mapped to Some(0)) forces Paged.
            (4 * GIB, Some(0), Some(150 * GIB), 0, 20 * GIB, 20 * GIB, true),
            // Metal headroom after the watermark reserve is the tighter budget: 40 - 16 < 25 -> Paged.
            (25 * GIB, Some(80 * GIB), Some(40 * GIB), 0, 16 * GIB, 16 * GIB, true),
            // In-flight resident restores count against both budgets: 56 - 12 - 30 < 20 -> Paged.
            (20 * GIB, Some(56 * GIB), Some(60 * GIB), 30 * GIB, 12 * GIB, 12 * GIB, true),
            // 256 GiB host: Flash-Next 1M (24 GiB) within 150 - 20 GiB -> Resident.
            (24 * GIB, Some(160 * GIB), Some(150 * GIB), 0, 20 * GIB, 20 * GIB, false),
            // Both telemetry sources unavailable: conservative 8 GiB fallback shared with
            // resident restores already in flight.
            (8 * GIB, None, None, 0, 0, 0, false),
            (8 * GIB + 1, None, None, 0, 0, 0, true),
            (4 * GIB, None, None, 4 * GIB, 0, 0, false),
            (4 * GIB, None, None, 4 * GIB + 1, 0, 0, true),
            (1, None, None, u64::MAX, 0, 0, true),
        ];
        for (index, &(cold, host, metal, inflight, host_reserve, metal_reserve, paged)) in cases.iter().enumerate() {
            assert_eq!(
                should_use_paged_restore(cold, host, metal, inflight, host_reserve, metal_reserve),
                paged,
                "case {index}"
            );
        }

        // A VM sample with no reclaimable bytes under warning pressure keeps the host budget at
        // zero, so ample Metal headroom cannot admit a resident restore.
        for sample in [Some((0, 1)), Some((0, 4)), Some((64 * GIB, 2)), Some((64 * GIB, 4))] {
            let host = restore_host_available(sample);
            assert_eq!(host, Some(0), "{sample:?}");
            assert!(should_use_paged_restore(4 * GIB, host, Some(150 * GIB), 0, 20 * GIB, 20 * GIB));
        }
        assert_eq!(restore_host_available(Some((32 * GIB, 1))), Some(32 * GIB));
        assert_eq!(restore_host_available(None), None);

        // Without telemetry, reservations that would overflow fall back to Paged.
        let full = std::sync::atomic::AtomicU64::new(u64::MAX);
        assert!(!try_reserve_resident_bytes(&full, 1, Some(u64::MAX), Some(u64::MAX), 0, 0));
        assert_eq!(full.load(std::sync::atomic::Ordering::Acquire), u64::MAX);

        // W=4 concurrent CAS reservation: 80 GiB tight budget (after 20 GiB reserve), 20 GiB per lane.
        // Four lanes fill the budget exactly. A fifth lane falls back to Paged.
        let counter = std::sync::atomic::AtomicU64::new(0);
        for lane in 0..5 {
            let ok = try_reserve_resident_bytes(
                &counter,
                20 * GIB,
                Some(100 * GIB),
                Some(100 * GIB),
                20 * GIB,
                20 * GIB,
            );
            assert_eq!(ok, lane < 4, "lane {lane}");
        }
        assert_eq!(counter.load(std::sync::atomic::Ordering::Acquire), 80 * GIB);

        // RAII guard Drop releases reserved bytes cleanly back to zero.
        static TEST_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        assert!(try_reserve_resident_bytes(
            &TEST_COUNTER,
            12 * GIB,
            Some(100 * GIB),
            Some(100 * GIB),
            20 * GIB,
            20 * GIB,
        ));
        assert_eq!(TEST_COUNTER.load(std::sync::atomic::Ordering::Acquire), 12 * GIB);
        {
            let _guard = ResidentRestoreGuard {
                counter: &TEST_COUNTER,
                bytes: 12 * GIB,
            };
        }
        assert_eq!(TEST_COUNTER.load(std::sync::atomic::Ordering::Acquire), 0);
    }

    #[test]
    fn memory_load_accepts_disk_probed_plan_without_anchors() {
        let dir = std::env::temp_dir().join(format!("vf-cross-store-load-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let cache = Arc::new(SessionCache::open(&dir).unwrap());
        let disk_scope = CacheScope::durable(Arc::clone(&cache)).waiting_for_ring();
        let mem_store = MemoryStore::new(1 << 24);
        let mem_scope = CacheScope::memory(mem_store);
        let domain = Domain::new([0x33; 32], b"cross-store-load".to_vec());
        let tokens: Vec<u32> = (0..(SNAPSHOT_BLOCK * 2)).map(|i| i as u32 + 7).collect();
        let end = SNAPSHOT_BLOCK * 2;

        let write_all = |scope: &CacheScope| {
            scope.store(&domain, &tokens, end, |ends, sink| {
                ends.iter().all(|&b| sink(SnapshotRecord::Block { end: b as usize, bytes: b"blk", cells: 0 }))
                    && sink(SnapshotRecord::Anchor { end, bytes: b"anc" })
            })
        };
        assert!(write_all(&disk_scope).is_some());
        let ring = cache.ring();
        assert!(ring.wait_for_space(ring.capacity_bytes() as usize));
        assert!(write_all(&mem_scope).is_some());

        let disk_plan = disk_scope.probe(&domain, &tokens, &[SNAPSHOT_BLOCK, end]).unwrap();
        assert!(disk_plan.anchors.is_empty());
        let restored = mem_scope.load(&disk_plan).expect("memory scope loads disk-probed plan without panicking");
        assert_eq!(restored.end, end);
        assert_eq!(restored.anchor, b"anc");

        drop(disk_scope);
        Arc::into_inner(cache).unwrap().finish().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn store_parts_reexports_evicted_disk_block_and_memory_truncation_keeps_capturing() {
        let dir = std::env::temp_dir().join(format!("vf-store-parts-reexport-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let cache = Arc::new(SessionCache::open(&dir).unwrap());
        let scope = CacheScope::durable(Arc::clone(&cache)).waiting_for_ring();
        let domain = Domain::new([0x22; 32], b"reexport-test".to_vec());
        let tokens: Vec<u32> = (0..(SNAPSHOT_BLOCK * 4)).map(|i| i as u32 + 1).collect();
        let mut chain = BlockChain::default();

        // Store blocks 1..=2 and wait until durable on disk.
        let first = scope.store_parts(
            &domain,
            Some(&mut chain),
            None,
            &tokens,
            SNAPSHOT_BLOCK * 2,
            false,
            |ends, sink| {
                assert_eq!(ends, &[SNAPSHOT_BLOCK as u64, (SNAPSHOT_BLOCK * 2) as u64]);
                ends.iter().all(|&end| {
                    sink(SnapshotRecord::Block { end: end as usize, bytes: b"blk", cells: 0 })
                })
            },
        );
        assert!(first.is_some());
        assert_eq!(chain.stored, 2);
        let ring = cache.ring();
        assert!(ring.wait_for_space(ring.capacity_bytes() as usize));

        // Evict block 2 from disk and verify store_parts re-exports it along with blocks 3..=4.
        let block2_key = chain.blocks[1].key;
        let lease = scope.lease(block2_key).expect("block 2 is durable before invalidation");
        scope.invalidate(&lease);
        drop(lease);
        assert!(!scope.present(block2_key));

        let mut seen_ends = Vec::new();
        let second = scope.store_parts(
            &domain,
            Some(&mut chain),
            None,
            &tokens,
            SNAPSHOT_BLOCK * 4,
            true,
            |ends, sink| {
                seen_ends = ends.to_vec();
                ends.iter().all(|&end| {
                    sink(SnapshotRecord::Block { end: end as usize, bytes: b"blk", cells: 0 })
                }) && sink(SnapshotRecord::Anchor { end: SNAPSHOT_BLOCK * 4, bytes: b"anc" })
            },
        );
        assert!(second.is_some());
        assert_eq!(
            seen_ends,
            vec![(SNAPSHOT_BLOCK * 2) as u64, (SNAPSHOT_BLOCK * 3) as u64, (SNAPSHOT_BLOCK * 4) as u64],
        );
        assert_eq!(chain.stored, 4);
        drop(scope);
        Arc::into_inner(cache).unwrap().finish().unwrap();
        let _ = fs::remove_dir_all(&dir);

        // In memory scope, truncating a chain and extending with a new suffix must not mark it abandoned.
        let mem_store = MemoryStore::new(1 << 24);
        let mem_scope = CacheScope::memory(mem_store);
        let mut mem_chain = BlockChain::default();
        let stored_a = mem_scope.store_parts(
            &domain,
            Some(&mut mem_chain),
            None,
            &tokens,
            SNAPSHOT_BLOCK * 2,
            false,
            |ends, sink| {
                ends.iter().all(|&end| {
                    sink(SnapshotRecord::Block { end: end as usize, bytes: b"blk", cells: 0 })
                })
            },
        );
        assert!(stored_a.is_some());
        assert_eq!(mem_chain.stored, 2);
        assert!(!mem_chain.abandoned);

        mem_chain.extend_to(&domain, &tokens, SNAPSHOT_BLOCK);
        assert_eq!(mem_chain.stored, 1);

        let mut alt_tokens = tokens[..SNAPSHOT_BLOCK].to_vec();
        alt_tokens.extend((0..(SNAPSHOT_BLOCK * 2)).map(|i| 50_000 + i as u32));
        let mut alt_ends = Vec::new();
        let stored_b = mem_scope.store_parts(
            &domain,
            Some(&mut mem_chain),
            None,
            &alt_tokens,
            SNAPSHOT_BLOCK * 3,
            true,
            |ends, sink| {
                alt_ends = ends.to_vec();
                ends.iter().all(|&end| {
                    sink(SnapshotRecord::Block { end: end as usize, bytes: b"blk", cells: 0 })
                }) && sink(SnapshotRecord::Anchor { end: SNAPSHOT_BLOCK * 3, bytes: b"anc" })
            },
        );
        assert!(stored_b.is_some());
        assert!(!mem_chain.abandoned);
        assert_eq!(alt_ends, vec![(SNAPSHOT_BLOCK * 2) as u64, (SNAPSHOT_BLOCK * 3) as u64]);
        assert_eq!(mem_chain.stored, 3);
    }

    fn make_paged_block_payload(block_idx: usize, cells_per_block: usize) -> Vec<u8> {
        // Hot header aligned to PAGE_BYTES + `cells_per_block` deterministic 64 KiB cells.
        let hot_len = crate::context_store::segment::PAGE_BYTES;
        let mut payload = vec![0u8; hot_len + cells_per_block * CELL_BYTES];
        payload[..8].copy_from_slice(&(block_idx as u64).to_le_bytes());
        for cell in 0..cells_per_block {
            let start = hot_len + cell * CELL_BYTES;
            let tag = ((block_idx * 31 + cell * 7 + 1) & 0xff) as u8;
            payload[start..start + CELL_BYTES].fill(tag);
            payload[start..start + 8].copy_from_slice(&(block_idx as u64).to_le_bytes());
            payload[start + 8..start + 16].copy_from_slice(&(cell as u64).to_le_bytes());
        }
        payload
    }

    #[test]
    fn qsa_paged_live_prefill_promote_and_evict_bit_exact() {
        let dir = std::env::temp_dir().join(format!(
            "vf-qsa-live-prefill-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let cache = Arc::new(SessionCache::open(&dir).unwrap());
        let scope = CacheScope::durable(Arc::clone(&cache)).waiting_for_ring();
        assert!(scope.is_disk_backed());

        let layers = 2;
        let cells_per_block = layers * QSA_CELLS_PER_LAYER;
        let total_blocks = 16; // 4096 tokens = 128 pages/layer
        let domain = Domain::new([0x41; 32], b"qsa-live-prefill".to_vec());
        let tokens: Vec<u32> = (0..(SNAPSHOT_BLOCK * total_blocks)).map(|i| i as u32 + 10).collect();
        let mut chain = BlockChain::default();
        let live_ctx = PagedFaultContext::new_live(scope.clone(), layers);
        let mut payloads = Vec::with_capacity(total_blocks);
        for b in 0..total_blocks {
            payloads.push(make_paged_block_payload(b, cells_per_block));
        }

        // Write 512 tokens (2 blocks) per chunk, flush to .seg, lease, and append to live context.
        let mut promoted = 0usize;
        for chunk_blocks in (2..=total_blocks).step_by(2) {
            let end = chunk_blocks * SNAPSHOT_BLOCK;
            let stored = scope.store_parts(
                &domain,
                Some(&mut chain),
                None,
                &tokens,
                end,
                false,
                |ends, sink| {
                    ends.iter().all(|&block_end| {
                        let idx = block_end as usize / SNAPSHOT_BLOCK - 1;
                        sink(SnapshotRecord::Block {
                            end: block_end as usize,
                            bytes: &payloads[idx],
                            cells: cells_per_block,
                        })
                    })
                },
            );
            assert!(stored.is_some());
            let keys = chain.keys_range(promoted, chunk_blocks);
            let leases = scope
                .flush_and_lease_blocks(&keys)
                .expect("flushed blocks must be leasable from disk segment");
            assert_eq!(leases.len(), 2);
            assert!(live_ctx.append_leases(promoted, leases));
            promoted = chunk_blocks;
            assert_eq!(live_ctx.lease_len(), promoted);
        }

        // Fault back early blocks (0..8) and late blocks (8..16) via FFI callback and verify 0-ULP bytes.
        let ctx_ptr = (&live_ctx as *const PagedFaultContext).cast_mut().cast();
        for block_idx in [0u32, 3, 7, 8, 15] {
            let reqs = [
                SnapshotCell { block_index: block_idx, cell_index: 0 },
                SnapshotCell { block_index: block_idx, cell_index: (cells_per_block - 1) as u32 },
            ];
            let mut buf0 = vec![0u8; CELL_BYTES];
            let mut buf1 = vec![0u8; CELL_BYTES];
            let outs = [buf0.as_mut_ptr(), buf1.as_mut_ptr()];
            let ok = unsafe { fault_snapshot_cells(ctx_ptr, reqs.as_ptr(), reqs.len(), outs.as_ptr()) };
            assert!(ok, "fault_snapshot_cells failed for block {block_idx}");
            let expected = &payloads[block_idx as usize];
            let hot_len = expected.len() - cells_per_block * CELL_BYTES;
            assert_eq!(&buf0[..], &expected[hot_len..hot_len + CELL_BYTES]);
            let last_off = hot_len + (cells_per_block - 1) * CELL_BYTES;
            assert_eq!(&buf1[..], &expected[last_off..last_off + CELL_BYTES]);
        }

        drop(live_ctx);
        drop(scope);
        Arc::into_inner(cache).unwrap().finish().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn qsa_paged_post_restore_dirty_promote() {
        let dir = std::env::temp_dir().join(format!(
            "vf-qsa-post-restore-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let cache = Arc::new(SessionCache::open(&dir).unwrap());
        let scope = CacheScope::durable(Arc::clone(&cache)).waiting_for_ring();

        let layers = 2;
        let cells_per_block = layers * QSA_CELLS_PER_LAYER;
        let base_blocks = 4; // 1024 tokens
        let total_blocks = 12; // +2048 dirty tokens
        let domain = Domain::new([0x42; 32], b"qsa-post-restore".to_vec());
        let tokens: Vec<u32> = (0..(SNAPSHOT_BLOCK * total_blocks)).map(|i| i as u32 + 100).collect();
        let payloads: Vec<Vec<u8>> = (0..total_blocks)
            .map(|b| make_paged_block_payload(b, cells_per_block))
            .collect();

        // Store initial 4-block snapshot with anchor and flush.
        let mut chain = BlockChain::default();
        let base_tip = scope.store_parts(
            &domain,
            Some(&mut chain),
            None,
            &tokens,
            base_blocks * SNAPSHOT_BLOCK,
            true,
            |ends, sink| {
                ends.iter().all(|&block_end| {
                    let idx = block_end as usize / SNAPSHOT_BLOCK - 1;
                    sink(SnapshotRecord::Block {
                        end: block_end as usize,
                        bytes: &payloads[idx],
                        cells: cells_per_block,
                    })
                }) && sink(SnapshotRecord::Anchor {
                    end: base_blocks * SNAPSHOT_BLOCK,
                    bytes: b"anchor-base",
                })
            },
        );
        assert!(base_tip.is_some());
        let ring = cache.ring();
        assert!(ring.wait_for_space(ring.capacity_bytes() as usize));

        let plan = scope
            .probe(&domain, &tokens, &[base_blocks * SNAPSHOT_BLOCK])
            .expect("base snapshot must be found");
        let restored = scope
            .load_with_paging(&plan, Some(true))
            .expect("base snapshot must load in paged mode");
        let ctx = restored.paging.clone().expect("paged context must be present");
        assert_eq!(ctx.lease_len(), base_blocks);

        // Append 8 more blocks (2048 tokens) and promote dynamically.
        let mut promoted = base_blocks;
        for chunk_blocks in (base_blocks + 2..=total_blocks).step_by(2) {
            let end = chunk_blocks * SNAPSHOT_BLOCK;
            let stored = scope.store_parts(
                &domain,
                Some(&mut chain),
                None,
                &tokens,
                end,
                false,
                |ends, sink| {
                    ends.iter().all(|&block_end| {
                        let idx = block_end as usize / SNAPSHOT_BLOCK - 1;
                        sink(SnapshotRecord::Block {
                            end: block_end as usize,
                            bytes: &payloads[idx],
                            cells: cells_per_block,
                        })
                    })
                },
            );
            assert!(stored.is_some());
            let keys = chain.keys_range(promoted, chunk_blocks);
            let leases = scope.flush_and_lease_blocks(&keys).expect("new blocks must flush and lease");
            assert!(ctx.append_leases(promoted, leases));
            promoted = chunk_blocks;
        }
        assert_eq!(ctx.lease_len(), total_blocks);

        // Verify both restored prefix (block 1) and newly promoted tail (block 11) read bit-exact.
        let ctx_ptr = (&ctx as *const PagedFaultContext).cast_mut().cast();
        for block_idx in [1u32, 3, 4, 11] {
            let req = SnapshotCell { block_index: block_idx, cell_index: 5 };
            let mut buf = vec![0u8; CELL_BYTES];
            let out = buf.as_mut_ptr();
            let ok = unsafe { fault_snapshot_cells(ctx_ptr, &req, 1, &out) };
            assert!(ok);
            let expected = &payloads[block_idx as usize];
            let hot_len = expected.len() - cells_per_block * CELL_BYTES;
            let off = hot_len + 5 * CELL_BYTES;
            assert_eq!(&buf[..], &expected[off..off + CELL_BYTES]);
        }

        drop(ctx);
        drop(restored);
        drop(scope);
        Arc::into_inner(cache).unwrap().finish().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn qsa_paged_lease_failure_and_admission_guards() {
        const GIB: u64 = 1 << 30;
        // Ample-memory (>64G) host must never activate paged prefill by default.
        assert!(!should_use_paged_prefill(
            true,
            None,
            4 * GIB,
            Some(128 * GIB),
            Some(128 * GIB),
            0,
            16 * GIB,
            16 * GIB,
        ));
        // Tight-memory host activates paged prefill when projected cold KV exceeds budget.
        assert!(should_use_paged_prefill(
            true,
            None,
            8 * GIB,
            Some(20 * GIB),
            Some(20 * GIB),
            0,
            16 * GIB,
            16 * GIB,
        ));
        // Explicit env overrides work on disk-backed scopes, but never on non-disk scopes.
        assert!(should_use_paged_prefill(true, Some(true), 64 * 1024, Some(256 * GIB), Some(256 * GIB), 0, 16 * GIB, 16 * GIB));
        assert!(!should_use_paged_prefill(true, Some(false), 64 * GIB, Some(8 * GIB), Some(8 * GIB), 0, 16 * GIB, 16 * GIB));
        assert!(!should_use_paged_prefill(false, Some(true), 64 * GIB, Some(8 * GIB), Some(8 * GIB), 0, 16 * GIB, 16 * GIB));

        // MemoryStore scope is never disk-backed and never flushes/leases for live paging.
        let mem_scope = CacheScope::memory(MemoryStore::new(1 << 20));
        assert!(!mem_scope.is_disk_backed());
        assert!(mem_scope.flush_and_lease_blocks(&[BlockKey([1; 32])]).is_none());

        // Missing block key on disk scope returns None without advancing leases.
        let dir = std::env::temp_dir().join(format!(
            "vf-qsa-lease-fail-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let cache = Arc::new(SessionCache::open(&dir).unwrap());
        let disk_scope = CacheScope::durable(Arc::clone(&cache));
        assert!(disk_scope.is_disk_backed());
        assert!(disk_scope.flush_and_lease_blocks(&[BlockKey([0x99; 32])]).is_none());

        let ctx = PagedFaultContext::new_live(disk_scope.clone(), 2);
        assert!(!ctx.append_leases(1, Vec::new())); // Continuity guard rejects gap.
        assert_eq!(ctx.lease_len(), 0);

        drop(ctx);
        drop(disk_scope);
        Arc::into_inner(cache).unwrap().finish().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn qsa_paged_nonblocking_online_prefix_and_memory_only_guard() {
        use crate::context_store::EphemeralColdPolicy;

        let dir = std::env::temp_dir().join(format!(
            "vf-qsa-nonblock-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let cache = Arc::new(SessionCache::open(&dir).unwrap());
        let online_scope = CacheScope::durable(Arc::clone(&cache));
        assert!(online_scope.can_persist_cold_blocks());

        // Ephemeral MemoryOnly scope is disk-typed but must NEVER be treated as persistable.
        let mem_only = Arc::new(cache.store().ephemeral(EphemeralColdPolicy::MemoryOnly).unwrap());
        let mem_only_scope = CacheScope::ephemeral(Arc::clone(&cache), mem_only);
        assert!(mem_only_scope.is_disk_backed());
        assert!(!mem_only_scope.can_persist_cold_blocks());
        assert!(!mem_only_scope.should_use_paged_prefill(1 << 30));
        assert!(mem_only_scope.flush_and_lease_blocks(&[BlockKey([0x55; 32])]).is_none());

        // Store block 0 and let it become durable on disk.
        let layers = 2;
        let cells_per_block = layers * QSA_CELLS_PER_LAYER;
        let domain = Domain::new([0x51; 32], b"qsa-nonblock".to_vec());
        let tokens: Vec<u32> = (0..(SNAPSHOT_BLOCK * 2)).map(|i| i as u32 + 1).collect();
        let p0 = make_paged_block_payload(0, cells_per_block);
        let p1 = make_paged_block_payload(1, cells_per_block);
        let mut chain = BlockChain::default();

        assert!(
            online_scope
                .store_parts(&domain, Some(&mut chain), None, &tokens, SNAPSHOT_BLOCK, false, |ends, sink| {
                    ends == [SNAPSHOT_BLOCK as u64]
                        && sink(SnapshotRecord::Block { end: SNAPSHOT_BLOCK, bytes: &p0, cells: cells_per_block })
                })
                .is_some()
        );
        assert!(cache.ring().wait_for_space(cache.ring().capacity_bytes() as usize));

        // Pause the next disk write so block 1 stays in-flight in the ring.
        let gate = cache.store().pause_next_write();
        assert!(
            online_scope
                .store_parts(&domain, Some(&mut chain), None, &tokens, SNAPSHOT_BLOCK * 2, false, |ends, sink| {
                    ends == [(SNAPSHOT_BLOCK * 2) as u64]
                        && sink(SnapshotRecord::Block {
                            end: SNAPSHOT_BLOCK * 2,
                            bytes: &p1,
                            cells: cells_per_block,
                        })
                })
                .is_some()
        );
        let keys = chain.exported_keys_range(0, 2);
        assert_eq!(keys.len(), 2);
        // Wait for the writer to enter `write_batch` and pause on the barrier.
        gate.wait();

        // Online scope (!wait_for_ring) must NOT block on the paused writer and returns only prefix [block 0].
        let partial = online_scope
            .flush_and_lease_blocks(&keys)
            .expect("already-durable prefix block 0 must lease without blocking");
        assert_eq!(partial.len(), 1);

        // Resume the disk writer and drain; block 1 is now leasable.
        gate.wait();
        assert!(cache.ring().wait_for_space(cache.ring().capacity_bytes() as usize));
        let rest = online_scope
            .flush_and_lease_blocks(&keys[1..])
            .expect("block 1 must lease once durable");
        assert_eq!(rest.len(), 1);

        // Verify fork_for_session isolates mutable suffix leases across sessions.
        let base_ctx = PagedFaultContext::with_leases(online_scope.clone(), partial, cells_per_block);
        let fork_a = base_ctx.fork_for_session();
        let fork_b = base_ctx.fork_for_session();
        assert!(fork_a.append_leases(1, rest.clone()));
        assert_eq!(fork_a.lease_len(), 2);
        assert_eq!(fork_b.lease_len(), 1);
        assert_eq!(base_ctx.lease_len(), 1);
        assert!(fork_b.append_leases(1, rest));
        assert_eq!(fork_b.lease_len(), 2);

        drop(fork_a);
        drop(fork_b);
        drop(base_ctx);
        drop(mem_only_scope);
        drop(online_scope);
        Arc::into_inner(cache).unwrap().finish().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn qsa_paged_short_prefix_hit_on_long_prompt_tracks_full_prompt_tokens() {
        let dir = std::env::temp_dir().join(format!(
            "vf-qsa-short-prefix-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let cache = Arc::new(SessionCache::open(&dir).unwrap());
        let scope = CacheScope::durable(Arc::clone(&cache)).waiting_for_ring();

        let layers = 2;
        let cells_per_block = layers * QSA_CELLS_PER_LAYER;
        let prefix_tokens = 4096; // 16 blocks
        let total_tokens = 262_144; // 1024 blocks
        let domain = Domain::new([0x52; 32], b"qsa-short-prefix".to_vec());
        let tokens: Vec<u32> = (0..total_tokens).map(|i| (i % 1000) as u32 + 1).collect();
        let payloads: Vec<Vec<u8>> = (0..(prefix_tokens / SNAPSHOT_BLOCK))
            .map(|b| make_paged_block_payload(b, cells_per_block))
            .collect();

        let mut chain = BlockChain::default();
        assert!(
            scope
                .store_parts(&domain, Some(&mut chain), None, &tokens, prefix_tokens, true, |ends, sink| {
                    ends.iter().all(|&end| {
                        let idx = end as usize / SNAPSHOT_BLOCK - 1;
                        sink(SnapshotRecord::Block {
                            end: end as usize,
                            bytes: &payloads[idx],
                            cells: cells_per_block,
                        })
                    }) && sink(SnapshotRecord::Anchor { end: prefix_tokens, bytes: b"anc-4k" })
                })
                .is_some()
        );
        assert!(cache.ring().wait_for_space(cache.ring().capacity_bytes() as usize));

        // Probe with the full 262K prompt; plan must record prompt_tokens == 262_144.
        let plan = scope
            .probe(&domain, &tokens, &[prefix_tokens])
            .expect("4K prefix must hit");
        assert_eq!(plan.end, prefix_tokens);
        assert_eq!(plan.prompt_tokens, total_tokens);

        // With 12 QSA layers, 4K prefix is 96 MiB (fits 4 GiB tight budget) whereas 262K total is 6 GiB (exceeds it).
        const GIB: u64 = 1 << 30;
        let prefix_bytes = (prefix_tokens / SNAPSHOT_BLOCK) as u64 * (12 * QSA_CELLS_PER_LAYER) as u64 * CELL_BYTES as u64;
        let full_bytes = (total_tokens / SNAPSHOT_BLOCK) as u64 * (12 * QSA_CELLS_PER_LAYER) as u64 * CELL_BYTES as u64;
        assert!(!should_use_paged_restore(prefix_bytes, Some(20 * GIB), Some(20 * GIB), 0, 16 * GIB, 16 * GIB));
        assert!(should_use_paged_restore(full_bytes, Some(20 * GIB), Some(20 * GIB), 0, 16 * GIB, 16 * GIB));

        drop(scope);
        Arc::into_inner(cache).unwrap().finish().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn qsa_paged_partial_enqueue_still_promotes_durable_prefix() {
        let dir = std::env::temp_dir().join(format!(
            "vf-qsa-partial-enqueue-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let cache = Arc::new(SessionCache::open(&dir).unwrap());
        let online_scope = CacheScope::durable(Arc::clone(&cache));

        let layers = 2;
        let cells_per_block = layers * QSA_CELLS_PER_LAYER;
        let domain = Domain::new([0x53; 32], b"qsa-partial".to_vec());
        let tokens: Vec<u32> = (0..(SNAPSHOT_BLOCK * 4)).map(|i| i as u32 + 1).collect();
        let payloads: Vec<Vec<u8>> = (0..4)
            .map(|b| make_paged_block_payload(b, cells_per_block))
            .collect();
        let mut chain = BlockChain::default();

        // Enqueue blocks 0..3, then simulate block 3 failing to enqueue so store_parts returns None.
        let tip = online_scope.store_parts(
            &domain,
            Some(&mut chain),
            None,
            &tokens,
            SNAPSHOT_BLOCK * 4,
            false,
            |ends, sink| {
                assert_eq!(ends.len(), 4);
                for &end in &ends[..3] {
                    let idx = end as usize / SNAPSHOT_BLOCK - 1;
                    assert!(sink(SnapshotRecord::Block {
                        end: end as usize,
                        bytes: &payloads[idx],
                        cells: cells_per_block,
                    }));
                }
                false
            },
        );
        assert!(tip.is_none());
        let keys = chain.exported_keys_range(0, 4);
        assert_eq!(keys.len(), 4, "partial disk export must still publish chain keys");

        // Let blocks 0..3 reach disk, then verify online promotion leases the 3-block durable prefix.
        assert!(cache.ring().wait_for_space(cache.ring().capacity_bytes() as usize));
        let leased = online_scope
            .flush_and_lease_blocks(&keys)
            .expect("durable prefix of 3 blocks must lease even when block 4 failed");
        assert_eq!(leased.len(), 3);
        let live_ctx = PagedFaultContext::new_live(online_scope.clone(), layers);
        assert!(live_ctx.append_leases(0, leased));
        assert_eq!(live_ctx.lease_len(), 3);

        // Memory scopes must not copy last_chain_keys on capture.
        let mem_scope = CacheScope::memory(MemoryStore::new(1 << 22));
        let mut mem_chain = BlockChain::default();
        assert!(
            mem_scope
                .store_parts(&domain, Some(&mut mem_chain), None, &tokens, SNAPSHOT_BLOCK, false, |ends, sink| {
                    ends == [SNAPSHOT_BLOCK as u64]
                        && sink(SnapshotRecord::Block { end: SNAPSHOT_BLOCK, bytes: b"m", cells: 0 })
                })
                .is_some()
        );
        assert!(mem_chain.exported_keys_range(0, 1).is_empty());

        drop(live_ctx);
        drop(online_scope);
        Arc::into_inner(cache).unwrap().finish().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn durable_capture_and_verify_plan_roundtrip_and_reject_memory_store() {
        let dir = std::env::temp_dir().join(format!(
            "vf-session-cache-durable-spill-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let cache = Arc::new(SessionCache::open(&dir).unwrap());
        let disk_scope = CacheScope::durable(cache.clone());
        assert!(disk_scope.is_disk_backed());
        assert!(disk_scope.can_persist_cold_blocks());

        let mem_store = MemoryStore::new(16 * 1024 * 1024);
        let mem_scope = CacheScope::memory(mem_store);
        assert!(!mem_scope.is_disk_backed());
        assert!(!mem_scope.can_persist_cold_blocks());

        let eph_mem = Arc::new(
            cache
                .store()
                .ephemeral(crate::context_store::EphemeralColdPolicy::MemoryOnly)
                .unwrap(),
        );
        let eph_mem_scope = CacheScope::ephemeral(cache.clone(), eph_mem);
        assert!(!eph_mem_scope.can_persist_cold_blocks());

        let domain = Domain::new([11; 32], b"spill-test".to_vec());
        let tokens: Vec<u32> = (0..(SNAPSHOT_BLOCK * 2) as u32).collect();
        let mut chain = BlockChain::default();

        // Memory scope refuses durable capture.
        assert!(
            mem_scope
                .store_durable_with_chains(
                    &domain,
                    Some(&mut chain),
                    None,
                    &tokens,
                    SNAPSHOT_BLOCK * 2,
                    Duration::from_secs(5),
                    |_, _| true,
                )
                .is_none()
        );

        let plan = disk_scope
            .store_durable_with_chains(
                &domain,
                Some(&mut chain),
                None,
                &tokens,
                SNAPSHOT_BLOCK * 2,
                Duration::from_secs(5),
                |ends, sink| {
                    ends.iter().all(|&end| {
                        sink(SnapshotRecord::Block {
                            end: end as usize,
                            bytes: &[end as u8; 64],
                            cells: 0,
                        })
                    }) && sink(SnapshotRecord::Anchor {
                        end: SNAPSHOT_BLOCK * 2,
                        bytes: b"durable-anchor-payload",
                    })
                },
            )
            .expect("disk scope must persist plan durably");

        assert_eq!(plan.end, SNAPSHOT_BLOCK * 2);
        assert!(disk_scope.verify_durable_plan(&plan));
        assert!(!mem_scope.verify_durable_plan(&plan));

        let restored = disk_scope.load(&plan).expect("load verified durable plan");
        assert_eq!(restored.end, SNAPSHOT_BLOCK * 2);
        assert_eq!(restored.anchor(), b"durable-anchor-payload");
        assert_eq!((*restored.read_block(0).unwrap()).as_ref(), &[0u8; 64]);

        // Corrupting a non-tip block on disk must fail verify_durable_plan even while the tip
        // remains intact.
        let block0_lease = disk_scope.lease(plan.blocks[0]).unwrap();
        disk_scope.invalidate(&block0_lease);
        drop(block0_lease);
        assert!(
            !disk_scope.verify_durable_plan(&plan),
            "verify_durable_plan must reject a plan with a missing or corrupted non-tip block"
        );

        // Re-store block 0 + anchor, then invalidate the anchor tip and confirm rejection.
        let plan2 = disk_scope
            .store_durable_with_chains(
                &domain,
                Some(&mut chain),
                None,
                &tokens,
                SNAPSHOT_BLOCK * 2,
                Duration::from_secs(5),
                |ends, sink| {
                    ends.iter().all(|&end| {
                        sink(SnapshotRecord::Block {
                            end: end as usize,
                            bytes: &[end as u8; 64],
                            cells: 0,
                        })
                    }) && sink(SnapshotRecord::Anchor {
                        end: SNAPSHOT_BLOCK * 2,
                        bytes: b"durable-anchor-payload",
                    })
                },
            )
            .expect("re-store plan after invalidating block 0");
        assert!(disk_scope.verify_durable_plan(&plan2));
        let tip_lease = disk_scope.lease(plan2.tip).unwrap();
        disk_scope.invalidate(&tip_lease);
        drop(tip_lease);
        assert!(!disk_scope.verify_durable_plan(&plan2));
        drop(disk_scope);
        drop(cache);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_paged_forces_paged_context_even_when_resident_would_fit() {
        let dir = std::env::temp_dir().join(format!(
            "vf-load-paged-force-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let store = ContextStore::open(&dir).unwrap();
        let cache = Arc::new(SessionCache::new(store).unwrap());
        let scope = CacheScope::durable(cache.clone());
        let domain = Domain::new([41; 32], b"load-paged-force".to_vec());
        let tokens: Vec<u32> = (0..SNAPSHOT_BLOCK as u32).collect();
        let mut chain = BlockChain::default();
        let block_payload = make_paged_block_payload(0, QSA_CELLS_PER_LAYER);
        let plan = scope
            .store_durable_with_chains(
                &domain,
                Some(&mut chain),
                None,
                &tokens,
                SNAPSHOT_BLOCK,
                Duration::from_secs(5),
                |ends, sink| {
                    ends.iter().all(|&end| {
                        sink(SnapshotRecord::Block {
                            end: end as usize,
                            bytes: &block_payload,
                            cells: QSA_CELLS_PER_LAYER,
                        })
                    }) && sink(SnapshotRecord::Anchor {
                        end: SNAPSHOT_BLOCK,
                        bytes: b"anchor",
                    })
                },
            )
            .expect("durable paged block");

        let restored = scope.load_paged(&plan).expect("load_paged must succeed");
        assert!(
            restored.paging.is_some(),
            "load_paged must always attach PagedFaultContext for pageable blocks"
        );
        assert_eq!(restored.paging.as_ref().unwrap().layers(), 1);
        drop(restored);

        let resident = scope.load_resident(&plan).expect("load_resident must succeed");
        assert!(
            resident.paging.is_none(),
            "load_resident must never attach PagedFaultContext even for pageable blocks"
        );
        drop(resident);
        drop(scope);
        drop(cache);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resident_restore_pins_block_leases_against_concurrent_gc() {
        use crate::context_store::gc::Watermarks;

        let dir = std::env::temp_dir().join(format!(
            "vf-resident-pin-gc-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let store = ContextStore::open(&dir).unwrap();
        let cache = Arc::new(SessionCache::new(store).unwrap());
        let scope = CacheScope::durable(cache.clone());
        let domain = Domain::new([47; 32], b"resident-pin-gc".to_vec());
        let tokens: Vec<u32> = (0..(SNAPSHOT_BLOCK * 3) as u32).collect();
        let mut chain = BlockChain::default();
        let plan = scope
            .store_durable_with_chains(
                &domain,
                Some(&mut chain),
                None,
                &tokens,
                SNAPSHOT_BLOCK * 3,
                Duration::from_secs(5),
                |ends, sink| {
                    ends.iter().all(|&end| {
                        let tag = (end / SNAPSHOT_BLOCK as u64) as u8;
                        sink(SnapshotRecord::Block {
                            end: end as usize,
                            bytes: &[tag; 128],
                            cells: 0,
                        })
                    }) && sink(SnapshotRecord::Anchor {
                        end: SNAPSHOT_BLOCK * 3,
                        bytes: b"resident-pin-anchor",
                    })
                },
            )
            .expect("durable multi-block plan");

        let restored = scope.load_resident(&plan).expect("load_resident must succeed");
        assert!(restored.paging.is_none());
        assert_eq!(restored.block_count(), 3);
        assert_eq!(restored.resident_leases.len(), 3);

        // Advance generation and force GC across all segments while Restored is alive.
        cache.store().advance_generation();
        let pinned_gc = cache
            .store()
            .collect(Watermarks {
                high_bytes: 0,
                low_bytes: 0,
                keep_generations: 1,
            })
            .expect("gc while pinned");
        assert!(
            pinned_gc.leased_segments >= 1,
            "resident_leases must keep backing segments leased during GC"
        );
        assert_eq!(
            pinned_gc.segments_removed, 0,
            "GC must not remove segments pinned by resident_leases"
        );

        // Every block must remain readable through its pinned lease.
        for index in 0..restored.block_count() {
            let expected = [(index + 1) as u8; 128];
            let payload = restored
                .read_block(index)
                .expect("pinned resident block must remain readable after GC");
            assert_eq!((*payload).as_ref(), &expected);
        }

        // Dropping Restored releases every BlockLease so GC reclaims the old segment.
        drop(restored);
        let unpinned_gc = cache
            .store()
            .collect(Watermarks {
                high_bytes: 0,
                low_bytes: 0,
                keep_generations: 1,
            })
            .expect("gc after drop");
        assert_eq!(unpinned_gc.leased_segments, 0);
        assert!(
            unpinned_gc.segments_removed >= 1,
            "old segment must be reclaimed once Restored drops"
        );

        drop(scope);
        drop(cache);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn five_agent_session_cache_refresh_protects_idle_lead_prefix_and_tip() {
        use crate::context_store::segment::PAGE_BYTES;

        let page = PAGE_BYTES as u64;
        // Budget leaves room for shared prefix, idle lead tip and active worker tips in the
        // protected half while worker older anchors churn in the normal tier.
        let store = MemoryStore::new(96 * page);
        let scope = CacheScope::memory(store.clone());
        let domain = Domain::new([31; 32], vec![1]);

        let shared_prefix: Vec<u32> = (0..2048).collect();
        let mut lead_tokens = shared_prefix.clone();
        lead_tokens.extend(10_000..10_512);

        // Capture the shared early prefix (2048) and the lead tip (2560), then leave lead idle.
        assert!(store_snapshot(&scope, &domain, &lead_tokens[..2048], b"shared-2048").is_some());
        assert!(store_snapshot(&scope, &domain, &lead_tokens[..2560], b"lead-tip").is_some());

        // Four concurrent workers share the 2048 prefix and run multiple turns producing many
        // historical intermediate anchors that overflow the store capacity.
        let worker_ends = [2304, 2560, 2816, 3072, 3328, 3584];
        for worker in 0..4u32 {
            let mut tokens = shared_prefix.clone();
            let base = 20_000 + worker * 10_000;
            tokens.extend(base..(base + 1536));
            for &end in &worker_ends {
                assert!(
                    store_snapshot(&scope, &domain, &tokens[..end], b"worker-anchor").is_some(),
                    "worker {worker} end {end}"
                );
            }
        }

        // Apply moderate reclaim pressure that should evict normal older anchors first.
        assert!(store.reclaim(8 * page) >= 8 * page);

        // Both the shared 2048 prefix and the idle lead's 2560 tip remain restorable.
        let shared_plan = scope
            .probe(&domain, &lead_tokens, &[2048])
            .expect("shared 2048 prefix must remain cached");
        assert_eq!(shared_plan.end, 2048);
        assert_eq!(scope.load(&shared_plan).unwrap().anchor(), b"shared-2048");

        let lead_plan = scope
            .probe(&domain, &lead_tokens, &[2048, 2560])
            .expect("idle lead tip must remain cached");
        assert_eq!(lead_plan.end, 2560);
        assert_eq!(scope.load(&lead_plan).unwrap().anchor(), b"lead-tip");
    }
}
