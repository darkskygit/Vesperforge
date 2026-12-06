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
use std::io::{self, Read};
use std::path::Path;
use std::sync::{Arc, Mutex};

use crate::context_store::ring::{CaptureStatus, CaptureTicket, Enqueue, WriteBehindRing};
use crate::context_store::segment::{MAX_PAYLOAD_BYTES, Payload};
use crate::context_store::{BlockKey, ContextStore, EphemeralStore, KeyDomain, RecordId};
use crate::moss_lora::{SafetensorsHeader, Sha256};
use crate::quant_config::{QuantSpec, Source};
use crate::text::{SNAPSHOT_BLOCK, SnapshotRecord, TextError, TextSession};

const DIALECT: &[u8] = b"vesperforge/session-snapshot/v1";
const ANCHOR_HEADER: usize = 8;
/// Tiny 8-byte metadata record beside a ragged anchor recording how many leading tokens
/// reuse canonical block keys instead of re-exporting them under the ragged domain.
const RAGGED_META_PART: u64 = u64::MAX;
const RAGGED_META_BYTES: usize = 8;
const FINGERPRINT_FULL_BYTES: u64 = 8 * 1024 * 1024;
const FINGERPRINT_SAMPLES: u64 = 64;
const FINGERPRINT_SAMPLE_BYTES: usize = 4096;
const FINGERPRINT_TENSOR_HEAD_BYTES: usize = 64;
const FINGERPRINT_MAX_TENSOR_SAMPLES: usize = 256;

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
        KeyDomain { weights: self.weights, precision_plan: &self.identity, dialect: DIALECT }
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

    fn read_anchor(&self, domain: &Domain, parent: BlockKey, end: usize) -> Option<Vec<u8>> {
        let first = self.read(domain.anchor(parent, end, 0).key)?;
        let first: &[u8] = (*first).as_ref();
        let parts = u64::from_le_bytes(first.get(..ANCHOR_HEADER)?.try_into().ok()?);
        let mut anchor = first[ANCHOR_HEADER..].to_vec();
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
    /// blocking.
    pub fn capture(&self, domain: &Domain, session: &mut TextSession<'_>, tokens: &[u32]) -> Option<BlockKey> {
        let (end, anchor) = session.snapshot_boundary()?;
        let tip = self.store_parts(domain, None, tokens, end, anchor, |ends, sink| {
            session.export_snapshot(end, ends, anchor, sink).is_ok()
        });
        if anchor { tip } else { None }
    }

    /// Export blocks (and, when `write_anchor` is set, the anchor) at the current snapshot
    /// boundary. When `canonical` is `Some((canonical_domain, prefix_tokens))`, leading blocks
    /// already present in `canonical_domain` are reused instead of re-exported under `domain`,
    /// and the anchor records the shared prefix length.
    pub fn capture_at(
        &self,
        domain: &Domain,
        canonical: Option<(&Domain, usize)>,
        session: &mut TextSession<'_>,
        tokens: &[u32],
        write_anchor: bool,
    ) -> Option<BlockKey> {
        let (end, _) = session.snapshot_boundary()?;
        self.store_parts(domain, canonical, tokens, end, write_anchor, |ends, sink| {
            session.export_snapshot(end, ends, write_anchor, sink).is_ok()
        })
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
        let (chain, shared_prefix) = match canonical {
            Some((canon_domain, hint_prefix)) if hint_prefix >= SNAPSHOT_BLOCK => {
                let capped = hint_prefix.min(end) / SNAPSHOT_BLOCK * SNAPSHOT_BLOCK;
                let canon_chain = canon_domain.blocks(tokens, capped);
                // Reuse only the contiguous leading prefix that is still stored in canonical.
                let shared_blocks = canon_chain
                    .iter()
                    .take_while(|block| stored(block.key, &queued))
                    .count();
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
        let meta_id = canonical.map(|_| domain.anchor(parent, end, RAGGED_META_PART));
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
            let outcome = match &self.ephemeral {
                Some(store) => self.cache.ring.try_enqueue_ephemeral(store, id, bytes, &ticket),
                None => self.cache.ring.try_enqueue(id, bytes, &ticket),
            };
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

fn hash_file_region(file: &File, start: u64, end: u64, hasher: &mut Sha256) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    let span = end.saturating_sub(start);
    hasher.update(&start.to_le_bytes());
    hasher.update(&end.to_le_bytes());
    if span == 0 {
        return Ok(());
    }
    if span <= FINGERPRINT_FULL_BYTES {
        let mut buf = vec![0u8; 64 * 1024];
        let mut offset = start;
        while offset < end {
            let want = (end - offset).min(buf.len() as u64) as usize;
            file.read_exact_at(&mut buf[..want], offset)?;
            hasher.update(&buf[..want]);
            offset += want as u64;
        }
        return Ok(());
    }
    let mut page = [0u8; FINGERPRINT_SAMPLE_BYTES];
    let max_offset = end.saturating_sub(FINGERPRINT_SAMPLE_BYTES as u64).max(start);
    let range = max_offset - start;
    for sample in 0..FINGERPRINT_SAMPLES {
        let offset = start + range * sample / (FINGERPRINT_SAMPLES - 1);
        let want = (end - offset).min(FINGERPRINT_SAMPLE_BYTES as u64) as usize;
        file.read_exact_at(&mut page[..want], offset)?;
        hasher.update(&offset.to_le_bytes());
        hasher.update(&page[..want]);
    }
    Ok(())
}

/// Hash the weight payload bytes of one SafeTensors shard deterministically. Small shard
/// bodies are hashed in full so any single-byte edit changes the digest. Larger shard bodies
/// hash evenly spaced 4 KiB windows across the full span plus tensor head slices.
pub(crate) fn hash_safetensors_shard_body(
    path: &Path,
    header: &SafetensorsHeader,
    hasher: &mut Sha256,
) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    let file = File::open(path)?;
    #[cfg(target_os = "macos")]
    {
        use std::os::fd::AsRawFd;
        // Best-effort F_NOCACHE so fingerprinting large shards does not evict page cache.
        unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1) };
    }
    hash_file_region(&file, header.data_start, header.file_len, hasher)?;
    if header.file_len.saturating_sub(header.data_start) > FINGERPRINT_FULL_BYTES
        && !header.tensors.is_empty()
    {
        let stride = header.tensors.len().div_ceil(FINGERPRINT_MAX_TENSOR_SAMPLES);
        let mut head = [0u8; FINGERPRINT_TENSOR_HEAD_BYTES];
        for (idx, meta) in header.tensors.values().enumerate() {
            if idx % stride != 0 {
                continue;
            }
            let want = meta
                .file_offset_end
                .saturating_sub(meta.file_offset_start)
                .min(FINGERPRINT_TENSOR_HEAD_BYTES as u64) as usize;
            if want > 0 {
                file.read_exact_at(&mut head[..want], meta.file_offset_start)?;
                hasher.update(&meta.file_offset_start.to_le_bytes());
                hasher.update(&head[..want]);
            }
        }
    }
    Ok(())
}

/// A digest that names one checkpoint without reading all of its multi-gigabyte weights:
/// `config.json`, `model.safetensors.index.json` when present, and for each safetensors or
/// GGUF shard its name, size, header and deterministic payload digest.
pub fn weights_fingerprint(checkpoint: &Path) -> io::Result<[u8; 32]> {
    let mut hasher = Sha256::new();
    hasher.update(b"vesperforge/weights/v2\0");
    if crate::gguf::is_gguf(checkpoint) {
        for path in crate::gguf::shard_paths(checkpoint)? {
            let mut file = File::open(&path)?;
            let size = file.metadata()?.len();
            hasher.update(path.file_name().unwrap_or_default().as_encoded_bytes());
            hasher.update(&[0]);
            hasher.update(&size.to_le_bytes());
            if size > FINGERPRINT_FULL_BYTES {
                let head = size.min(256 * 1024) as usize;
                let mut header = vec![0; head];
                file.read_exact(&mut header)?;
                hasher.update(&header);
            }
            hash_file_region(&file, 0, size, &mut hasher)?;
        }
        return Ok(hasher.finalize());
    }
    let config = fs::read(checkpoint.join("config.json"))?;
    hasher.update(&(config.len() as u64).to_le_bytes());
    hasher.update(&config);
    let index_path = checkpoint.join("model.safetensors.index.json");
    if index_path.is_file() {
        let index = fs::read(&index_path)?;
        hasher.update(&[1]);
        hasher.update(&(index.len() as u64).to_le_bytes());
        hasher.update(&index);
    } else {
        hasher.update(&[0]);
    }
    let mut shards: Vec<_> = fs::read_dir(checkpoint)?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "safetensors"))
        .collect();
    shards.sort();
    for path in shards {
        let mut file = File::open(&path)?;
        let size = file.metadata()?.len();
        hasher.update(path.file_name().unwrap_or_default().as_encoded_bytes());
        hasher.update(&[0]);
        hasher.update(&size.to_le_bytes());
        let mut header_len_buf = [0; 8];
        file.read_exact(&mut header_len_buf)?;
        let header_len = u64::from_le_bytes(header_len_buf);
        if header_len > size.saturating_sub(8) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid safetensors header"));
        }
        let mut json = vec![0; header_len as usize];
        file.read_exact(&mut json)?;
        hasher.update(&header_len.to_le_bytes());
        hasher.update(&json);
        let parsed = SafetensorsHeader::read(&path)
            .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err.to_string()))?;
        hash_safetensors_shard_body(&path, &parsed, &mut hasher)?;
    }
    Ok(hasher.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ragged_snapshot_reuses_canonical_prefix_and_exports_only_suffix() {
        let dir = std::env::temp_dir().join(format!("vf-ragged-prefix-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let cache = Arc::new(SessionCache::open(&dir).unwrap());
        let scope = CacheScope::durable(cache.clone());
        let canonical = Domain::new([7; 32], vec![0]);
        let ragged = Domain::new([7; 32], vec![0, 1]);
        let tokens: Vec<u32> = (0..2048).collect();

        // Turn 1: canonical prefill stores 0..1024 (4 blocks).
        let mut exported_canon = Vec::new();
        assert!(scope.store(&canonical, &tokens, 1024, |missing, sink| {
            exported_canon = missing.to_vec();
            missing.iter().all(|&end| {
                let b = vec![(end / 256) as u8; 16];
                sink(SnapshotRecord::Block { end: end as usize, bytes: &b })
            }) && sink(SnapshotRecord::Anchor { end: 1024, bytes: b"canon-1024" })
        }).is_some());
        assert_eq!(exported_canon, [256, 512, 768, 1024]);

        // Turn 2: restored canonical 0..1024 and cohort-prefilled 1024..1536 exports only the two suffix blocks.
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
        // Exact lane probing canonical sees only 1024, never ragged 1536.
        let c_plan = scope.probe(&canonical, &tokens, &boundaries).unwrap();
        assert_eq!(c_plan.end, 1024);
        assert_eq!(c_plan.canonical_prefix, 1024);
        // Auto lane probing ragged sees 1536 with shared canonical_prefix=1024.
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

        // Turn 3: restored ragged 0..1536 (canonical_prefix=1024) and cohort-prefilled to 2048 exports only [1792, 2048].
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
}
