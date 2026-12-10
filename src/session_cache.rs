//! Text session snapshots in the context store.
//!
//! A snapshot at `L` tokens is a key chain of 256-token attention records (the K/V, index,
//! latent and pool rows those tokens added) and one anchor (recurrent states, convolution
//! tails, unfinished blocks, PLE history and MTP head inputs at `L`). A block key covers the
//! weights, the snapshot identity of the session and every token before the block's end,
//! so prompts that share a prefix share its blocks. An anchor that does not fit in one
//! segment payload is split into parts keyed by their index.
//!
//! Snapshots are taken only at the start of the last chunk of a text prefill and restored
//! only at chunk boundaries of the new prompt. The restored session then runs the same
//! chunks, so its outputs match a prefill from zero bit for bit. Decoded rows never enter a
//! snapshot: a decode step runs other kernels than the prefill chunk a later prompt runs.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use crate::context_store::ring::{CaptureStatus, CaptureTicket, Enqueue, WriteBehindRing};
use crate::context_store::segment::{MAX_PAYLOAD_BYTES, Payload};
use crate::context_store::{
    BlockKey, BlockLease, ContextStore, EphemeralStore, KeyDomain, RecordId,
};
use crate::deepseek41_loader::{PinnedShard, RegionDigest};
use crate::moss_lora::Sha256;
use crate::quant_config::{QuantSpec, Source};
use crate::text::{SNAPSHOT_BLOCK, SnapshotRecord, TextError, TextSession};

const DIALECT: &[u8] = b"vesperforge/session-snapshot/v2-nax";
const NAX_FP32_DIALECT: &[u8] = b"vesperforge/session-snapshot/v2-nax-fp32";
const NON_NAX_DIALECT: &[u8] = b"vesperforge/session-snapshot/v2-non-nax";
const ANCHOR_HEADER: usize = 8;

unsafe extern "C" {
    fn vf_mlx_is_nax_available() -> bool;
    fn vf_mlx_use_nax_tf32() -> bool;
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
/// encrypted store and reads both its own and durable records.
#[derive(Clone)]
pub struct CacheScope {
    cache: Arc<SessionCache>,
    ephemeral: Option<Arc<EphemeralStore>>,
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

    fn keys(&self) -> KeyDomain<'_> {
        self.keys_for_dialect(snapshot_dialect())
    }

    fn keys_for_dialect<'a>(&'a self, dialect: &'a [u8]) -> KeyDomain<'a> {
        KeyDomain { weights: self.weights, precision_plan: &self.identity, dialect }
    }

    /// Chained keys of the blocks that end at 256, 512, ... up to `end`.
    fn blocks(&self, tokens: &[u32], end: usize) -> Vec<RecordId> {
        let domain = self.keys();
        let mut parent = None;
        let mut out = Vec::with_capacity(end / SNAPSHOT_BLOCK);
        for chunk in tokens[..end].chunks_exact(SNAPSHOT_BLOCK) {
            let block: &[u32; SNAPSHOT_BLOCK] = chunk.try_into().expect("exact chunk");
            let stop = (out.len() + 1) * SNAPSHOT_BLOCK;
            let id = domain
                .attention(parent, stop as u64, block, &[])
                .expect("aligned block keys are valid");
            parent = Some(id.key);
            out.push(id);
        }
        out
    }

    fn anchor(&self, parent: BlockKey, end: usize, part: u64) -> RecordId {
        let mut feature = [0; 32];
        feature[..8].copy_from_slice(&part.to_le_bytes());
        self.keys()
            .anchor(Some(parent), end as u64, &[], &[feature])
            .expect("aligned anchor keys are valid")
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
    domain: Domain,
    parent: BlockKey,
    blocks: Vec<BlockKey>,
}

/// A snapshot read from the store, ready to restore into a session.
pub struct Restored {
    pub end: usize,
    pub tip: BlockKey,
    /// Leading tokens whose attention blocks live under the canonical domain.
    pub canonical_prefix: usize,
    blocks: Vec<Arc<Payload>>,
    anchor: Vec<u8>,
}

impl Restored {
    /// Block records in token order.
    pub fn blocks(&self) -> Vec<&[u8]> {
        self.blocks.iter().map(|block| (**block).as_ref()).collect()
    }

    pub fn anchor(&self) -> &[u8] {
        &self.anchor
    }

    /// Restore the snapshot and start a prefill of the rest of `tokens`.
    pub fn start(&self, session: &mut TextSession<'_>, tokens: Vec<u32>) -> Result<(), TextError> {
        session.start_text_prefill_restored(tokens, self.end, &self.blocks(), &self.anchor)
    }
}

impl CacheScope {
    pub fn durable(cache: Arc<SessionCache>) -> Self {
        Self { cache, ephemeral: None }
    }

    pub fn ephemeral(cache: Arc<SessionCache>, store: Arc<EphemeralStore>) -> Self {
        Self { cache, ephemeral: Some(store) }
    }

    fn target(&self) -> usize {
        self.ephemeral.as_ref().map_or(0, |store| Arc::as_ptr(store) as usize)
    }

    /// Pin an indexed block for hot and cell reads in this request's scope.
    pub fn lease(&self, key: BlockKey) -> Option<BlockLease> {
        self.ephemeral
            .as_ref()
            .and_then(|store| store.lease(key))
            .or_else(|| self.cache.store.lease(key))
    }

    /// Queue a hot region followed by contiguous cells in this request's scope.
    pub fn try_enqueue_paged(
        &self,
        id: RecordId,
        bytes: &[u8],
        cell_count: usize,
        ticket: &CaptureTicket,
    ) -> Enqueue {
        match &self.ephemeral {
            Some(store) => self
                .cache
                .ring
                .try_enqueue_ephemeral_paged(store, id, bytes, cell_count, ticket),
            None => self
                .cache
                .ring
                .try_enqueue_paged(id, bytes, cell_count, ticket),
        }
    }

    fn present(&self, key: BlockKey) -> bool {
        self.ephemeral.as_ref().is_some_and(|store| store.contains(key))
            || self.cache.store.lease(key).is_some()
    }

    fn read(&self, key: BlockKey) -> Option<Arc<Payload>> {
        if let Some(store) = &self.ephemeral
            && let Ok(Some(payload)) = store.restore(key)
        {
            return Some(payload);
        }
        self.cache.store.restore(key).ok().flatten()
    }

    /// Locate the deepest canonical snapshot of `tokens` that ends at one of `boundaries`
    /// without reading any block or anchor payload bytes.
    pub fn probe(&self, domain: &Domain, tokens: &[u32], boundaries: &[usize]) -> Option<SnapshotPlan> {
        let deepest = *boundaries.iter().max()?;
        let chain = domain.blocks(tokens, deepest);
        let mut ends = boundaries.to_vec();
        ends.sort_unstable_by(|a, b| b.cmp(a));
        ends.into_iter().find_map(|end| {
            let slice = &chain[..end / SNAPSHOT_BLOCK];
            let parent = slice.last()?.key;
            let tip = domain.anchor(parent, end, 0).key;
            if !self.present(tip) || !slice.iter().all(|block| self.present(block.key)) {
                return None;
            }
            Some(SnapshotPlan {
                end,
                tip,
                canonical_prefix: end,
                domain: domain.clone(),
                parent,
                blocks: slice.iter().map(|block| block.key).collect(),
            })
        })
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
        let deepest = *boundaries.iter().max()?;
        let ragged_chain = ragged.blocks(tokens, deepest);
        let mut canonical_chain: Option<Vec<RecordId>> = None;
        let mut ends = boundaries.to_vec();
        ends.sort_unstable_by(|a, b| b.cmp(a));
        ends.into_iter().find_map(|end| {
            let n = end / SNAPSHOT_BLOCK;
            let r_slice = &ragged_chain[..n];
            let parent = r_slice.last()?.key;
            let tip = ragged.anchor(parent, end, 0).key;
            if !self.present(tip) {
                return None;
            }
            let canonical_prefix = self.read_ragged_prefix(ragged, parent, end)?;
            if canonical_prefix > end || !canonical_prefix.is_multiple_of(SNAPSHOT_BLOCK) {
                return None;
            }
            let c_blocks = canonical_prefix / SNAPSHOT_BLOCK;
            if c_blocks > 0 {
                let c_chain = canonical_chain.get_or_insert_with(|| canonical.blocks(tokens, deepest));
                let mut keys = Vec::with_capacity(n);
                keys.extend(c_chain[..c_blocks].iter().map(|block| block.key));
                keys.extend(r_slice[c_blocks..].iter().map(|block| block.key));
                if keys.iter().all(|&key| self.present(key)) {
                    return Some(SnapshotPlan {
                        end,
                        tip,
                        canonical_prefix,
                        domain: ragged.clone(),
                        parent,
                        blocks: keys,
                    });
                }
            }
            let keys: Vec<BlockKey> = r_slice.iter().map(|block| block.key).collect();
            if !keys.iter().all(|&key| self.present(key)) {
                return None;
            }
            Some(SnapshotPlan {
                end,
                tip,
                canonical_prefix: 0,
                domain: ragged.clone(),
                parent,
                blocks: keys,
            })
        })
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

    /// Read the blocks and anchor of a snapshot previously located with [`probe`] or
    /// [`probe_ragged`].
    pub fn load(&self, plan: &SnapshotPlan) -> Option<Restored> {
        let anchor = self.read_anchor(&plan.domain, plan.parent, plan.end)?;
        let blocks = plan
            .blocks
            .iter()
            .map(|&key| self.read(key))
            .collect::<Option<Vec<_>>>()?;
        Some(Restored {
            end: plan.end,
            tip: plan.tip,
            canonical_prefix: plan.canonical_prefix,
            blocks,
            anchor,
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
            let part = self.read(domain.anchor(parent, end, part).key)?;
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
        let model = session.model();
        let Some((end, _)) = session.snapshot_boundary() else { return Ok(None) };
        model.verify_streaming_weights()?;
        let Some(_capture) = self.cache.store.try_capture() else {
            return Ok(None);
        };
        let tip = self.store_parts(domain, canonical, tokens, end, write_anchor, |ends, sink| {
            session.export_snapshot(end, ends, write_anchor, sink).is_ok()
        });
        // The change flag stays set, so this also reports a change that stopped the export.
        model.verify_streaming_weights()?;
        Ok(tip)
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
        self.store_parts(domain, None, tokens, end, false, export).is_some()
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
        self.store_parts(domain, None, tokens, end, true, export)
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
        self.store_parts(ragged, Some((canonical, canonical_prefix)), tokens, end, true, export)
    }

    fn store_parts(
        &self,
        domain: &Domain,
        canonical: Option<(&Domain, usize)>,
        tokens: &[u32],
        end: usize,
        anchor: bool,
        export: impl FnOnce(&[u64], &mut dyn FnMut(SnapshotRecord<'_>) -> bool) -> bool,
    ) -> Option<BlockKey> {
        let ragged_chain = domain.blocks(tokens, end);
        let parent = ragged_chain.last()?.key;
        let tip = domain.anchor(parent, end, 0);
        let target = self.target();
        let mut queued = self.cache.queued.lock().unwrap();
        queued.retain(|_, ticket| ticket.status() == CaptureStatus::Pending);
        let stored = |key: BlockKey, queued: &HashMap<(usize, BlockKey), CaptureTicket>| {
            self.present(key) || queued.contains_key(&(target, key))
        };
        let meta_id = canonical.map(|_| domain.anchor(parent, end, RAGGED_META_PART));
        let (chain, shared_prefix) = match canonical {
            Some((canon_domain, hint_prefix)) if hint_prefix >= SNAPSHOT_BLOCK => {
                let capped = hint_prefix.min(end) / SNAPSHOT_BLOCK * SNAPSHOT_BLOCK;
                let canon_chain = canon_domain.blocks(tokens, capped);
                // Reuse only the contiguous leading prefix that is still stored in canonical.
                let shared_blocks = canon_chain
                    .iter()
                    .take_while(|block| stored(block.key, &queued))
                    .count();
                if anchor
                    && shared_blocks > 0
                    && meta_id.is_some_and(|id| !stored(id.key, &queued))
                    && self.present(tip.key)
                    && ragged_chain.iter().all(|block| self.present(block.key))
                    && self.anchor_parts(domain, parent, end).is_some_and(|(_, parts)| {
                        (1..parts).all(|part| self.present(domain.anchor(parent, end, part).key))
                    })
                {
                    return Some(tip.key);
                }
                let mut hybrid = Vec::with_capacity(ragged_chain.len());
                hybrid.extend_from_slice(&canon_chain[..shared_blocks]);
                hybrid.extend_from_slice(&ragged_chain[shared_blocks..]);
                (hybrid, shared_blocks * SNAPSHOT_BLOCK)
            }
            _ => (ragged_chain, 0),
        };
        let missing: Vec<u64> = chain
            .iter()
            .filter(|block| !stored(block.key, &queued))
            .map(|block| block.end)
            .collect();
        if !anchor {
            if missing.is_empty() {
                return Some(parent);
            }
            let mut queued_blocks = 0_usize;
            let exported = export(&missing, &mut |record| match record {
                SnapshotRecord::Block { end, bytes } => {
                    let id = chain[end / SNAPSHOT_BLOCK - 1];
                    let ok = self.enqueue(&mut queued, target, id, bytes);
                    if ok {
                        queued_blocks += 1;
                    }
                    ok
                }
                SnapshotRecord::Anchor { .. } => true,
            });
            return (exported && queued_blocks == missing.len()).then_some(parent);
        }
        let meta_stored = meta_id.is_none_or(|id| shared_prefix == 0 || stored(id.key, &queued));
        if stored(tip.key, &queued) && missing.is_empty() && meta_stored {
            return Some(tip.key);
        }
        let mut complete = false;
        let exported = export(&missing, &mut |record| match record {
            SnapshotRecord::Block { end, bytes } => {
                let id = chain[end / SNAPSHOT_BLOCK - 1];
                self.enqueue(&mut queued, target, id, bytes)
            }
            SnapshotRecord::Anchor { bytes, .. } => {
                let head = bytes.len().min(MAX_PAYLOAD_BYTES - ANCHOR_HEADER);
                let parts = 1 + (bytes.len() - head).div_ceil(MAX_PAYLOAD_BYTES);
                let mut first = Vec::with_capacity(head + ANCHOR_HEADER);
                first.extend_from_slice(&(parts as u64).to_le_bytes());
                first.extend_from_slice(&bytes[..head]);
                let meta_ok = match meta_id {
                    Some(id) if shared_prefix > 0 => {
                        self.enqueue(&mut queued, target, id, &(shared_prefix as u64).to_le_bytes())
                    }
                    _ => true,
                };
                complete = meta_ok
                    && self.enqueue(&mut queued, target, tip, &first)
                    && bytes[head..].chunks(MAX_PAYLOAD_BYTES).enumerate().all(|(index, part)| {
                        let id = domain.anchor(parent, end, index as u64 + 1);
                        self.enqueue(&mut queued, target, id, part)
                    });
                complete
            }
        });
        (exported && complete).then_some(tip.key)
    }

    fn enqueue(
        &self,
        queued: &mut HashMap<(usize, BlockKey), CaptureTicket>,
        target: usize,
        id: RecordId,
        bytes: &[u8],
    ) -> bool {
        let ticket = CaptureTicket::default();
        // A busy queue is the writer popping records, which holds the lock for a few
        // instructions. Only a full ring, a closed scope or an invalid size skips the capture.
        let outcome = loop {
            let outcome = self.try_enqueue_paged(id, bytes, 0, &ticket);
            if !matches!(outcome, Enqueue::SkippedBusy) {
                break outcome;
            }
            std::hint::spin_loop();
        };
        let queued_now = matches!(outcome, Enqueue::Queued);
        if queued_now {
            queued.insert((target, id.key), ticket);
        }
        queued_now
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
    /// Each file by its name in `root`, in fingerprint order.
    files: Vec<(PathBuf, PinnedShard)>,
    gguf: bool,
    fingerprint: OnceLock<[u8; 32]>,
}

impl PinnedSource {
    /// Pin `config.json`, `model.safetensors.index.json` when present and the shards of `dir`
    /// that the index names, or `model.safetensors` without an index. Other files in `dir`,
    /// such as adapters or broken links, never block a load.
    pub(crate) fn open(dir: &Path) -> io::Result<Self> {
        let config = fs::read(dir.join("config.json"))?;
        let index = match fs::read(dir.join("model.safetensors.index.json")) {
            Ok(bytes) => Some(bytes),
            Err(err) if err.kind() == io::ErrorKind::NotFound => None,
            Err(err) => return Err(err),
        };
        let names = match &index {
            Some(index) => indexed_shard_names(index)?,
            None => vec![PathBuf::from("model.safetensors")],
        };
        let files = names
            .into_iter()
            .map(|name| {
                let shard = PinnedShard::open(&dir.join(&name))?;
                Ok((name, shard))
            })
            .collect::<io::Result<_>>()?;
        Ok(Self {
            root: dir.to_path_buf(),
            config,
            index,
            files,
            gguf: false,
            fingerprint: OnceLock::new(),
        })
    }

    /// Pin the GGUF shards of `path`, reusing the descriptors of `checkpoint` when given.
    pub(crate) fn gguf(path: &Path, checkpoint: Option<&crate::gguf::Checkpoint>) -> io::Result<Self> {
        let paths = crate::gguf::shard_paths(path)?;
        let files = match checkpoint {
            Some(checkpoint) if checkpoint.shards.len() == paths.len() => {
                checkpoint.shards.iter().map(|shard| shard.pin.clone()).collect()
            }
            Some(_) => {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "GGUF shard set changed"));
            }
            None => paths.iter().map(|path| PinnedShard::open(path)).collect::<io::Result<Vec<_>>>()?,
        };
        let names = paths.iter().map(|path| PathBuf::from(path.file_name().unwrap_or_default()));
        Ok(Self {
            root: path.parent().unwrap_or(Path::new("")).to_path_buf(),
            config: Vec::new(),
            index: None,
            files: names.zip(files).collect(),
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
    fn mixed_writer_keeps_a_complete_pure_ragged_snapshot() {
        let dir = std::env::temp_dir().join(format!("vf-ragged-pure-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let cache = Arc::new(SessionCache::open(&dir).unwrap());
        let scope = CacheScope::durable(cache.clone());
        let canonical = Domain::new([7; 32], vec![0]);
        let ragged = Domain::new([7; 32], vec![0, 1]);
        let tokens: Vec<u32> = (0..512).collect();
        let export = |blocks: &[u64], sink: &mut dyn FnMut(SnapshotRecord<'_>) -> bool| {
            blocks.iter().all(|&end| sink(SnapshotRecord::Block {
                end: end as usize, bytes: b"block",
            })) && sink(SnapshotRecord::Anchor { end: 512, bytes: b"anchor" })
        };
        scope.store(&canonical, &tokens, 512, export).unwrap();
        let tip = scope.store(&ragged, &tokens, 512, export).unwrap();
        drop(scope);
        Arc::into_inner(cache).unwrap().finish().unwrap();

        let scope = CacheScope::durable(Arc::new(SessionCache::open(&dir).unwrap()));
        let reused = scope.store_ragged(&canonical, &ragged, 256, &tokens, 512, |_, _| {
            panic!("a complete ragged snapshot should not export again");
        });
        assert_eq!(reused, Some(tip));
        let plan = scope.probe_ragged(&canonical, &ragged, &tokens, &[512]).unwrap();
        assert_eq!(plan.canonical_prefix, 0);
        assert_eq!(scope.load(&plan).unwrap().anchor(), b"anchor");
        drop(scope);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn ragged_snapshot_reuses_canonical_prefix_and_exports_only_suffix() {
        let dir = std::env::temp_dir().join(format!("vf-ragged-prefix-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let cache = Arc::new(SessionCache::open(&dir).unwrap());
        let scope = CacheScope::durable(cache.clone());
        let canonical = Domain::new([7; 32], vec![0]);
        let ragged = Domain::new([7; 32], vec![0, 1]);
        let tokens: Vec<u32> = (0..2048).collect();

        // Canonical prefill stores four blocks through token 1024.
        let mut exported_canon = Vec::new();
        assert!(scope.store(&canonical, &tokens, 1024, |missing, sink| {
            exported_canon = missing.to_vec();
            missing.iter().all(|&end| {
                let b = vec![(end / 256) as u8; 16];
                sink(SnapshotRecord::Block { end: end as usize, bytes: &b })
            }) && sink(SnapshotRecord::Anchor { end: 1024, bytes: b"canon-1024" })
        }).is_some());
        assert_eq!(exported_canon, [256, 512, 768, 1024]);

        // The ragged snapshot reuses four canonical blocks and exports the two suffix blocks.
        let mut exported_rag1 = Vec::new();
        assert!(scope.store_ragged(&canonical, &ragged, 1024, &tokens, 1536, |missing, sink| {
            exported_rag1 = missing.to_vec();
            missing.iter().all(|&end| {
                let b = vec![100 + (end / 256) as u8; 16];
                sink(SnapshotRecord::Block { end: end as usize, bytes: &b })
            }) && sink(SnapshotRecord::Anchor { end: 1536, bytes: b"rag-1536" })
        }).is_some());
        assert_eq!(exported_rag1, [1280, 1536]);

        // Flush to durable segments and reopen cleanly.
        drop(scope);
        Arc::into_inner(cache).unwrap().finish().unwrap();

        let reopened = Arc::new(SessionCache::open(&dir).unwrap());
        let scope = CacheScope::durable(reopened.clone());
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
        assert_eq!(restored.blocks().len(), 6);
        assert_eq!(restored.blocks()[0], &[1u8; 16]);
        assert_eq!(restored.blocks()[3], &[4u8; 16]);
        assert_eq!(restored.blocks()[4], &[105u8; 16]);
        assert_eq!(restored.blocks()[5], &[106u8; 16]);

        // Extending the ragged snapshot to token 2048 exports two more blocks.
        let mut exported_rag2 = Vec::new();
        assert!(scope.store_ragged(&canonical, &ragged, restored.canonical_prefix, &tokens, 2048, |missing, sink| {
            exported_rag2 = missing.to_vec();
            missing.iter().all(|&end| {
                let b = vec![100 + (end / 256) as u8; 16];
                sink(SnapshotRecord::Block { end: end as usize, bytes: &b })
            }) && sink(SnapshotRecord::Anchor { end: 2048, bytes: b"rag-2048" })
        }).is_some());
        assert_eq!(exported_rag2, [1792, 2048]);

        drop(scope);
        Arc::into_inner(reopened).unwrap().finish().unwrap();
        let _ = fs::remove_dir_all(&dir);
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
        let domain = Domain::new([42; 32], vec![1, 2, 3]);
        let tokens = [7_u32; SNAPSHOT_BLOCK];
        let v1 = domain
            .keys_for_dialect(V1_DIALECT)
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
        assert_ne!(nax.key, v1.key);
        assert_ne!(nax_fp32.key, v1.key);
        assert_ne!(non_nax.key, v1.key);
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
        assert!(scope.enqueue(&mut queued, 0, v1_block, b"legacy-v1-block"));
        assert!(scope.enqueue(&mut queued, 0, v1_anchor, b"legacy-v1-anchor"));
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
}
