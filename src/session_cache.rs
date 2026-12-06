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
use std::path::Path;
use std::sync::{Arc, Mutex};

use crate::context_store::ring::{CaptureStatus, CaptureTicket, Enqueue, WriteBehindRing};
use crate::context_store::segment::{MAX_PAYLOAD_BYTES, Payload};
use crate::context_store::{BlockKey, ContextStore, EphemeralStore, KeyDomain, RecordId};
use crate::moss_lora::Sha256;
use crate::quant_config::{QuantSpec, Source};
use crate::text::{SNAPSHOT_BLOCK, SnapshotRecord, TextError, TextSession};

const DIALECT: &[u8] = b"vesperforge/session-snapshot/v1";
const ANCHOR_HEADER: usize = 8;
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

/// A digest that names one checkpoint from `config.json`, `model.safetensors.index.json`
/// when present, and every SafeTensors or GGUF shard header and full payload SHA-256.
pub fn weights_fingerprint(checkpoint: &Path) -> io::Result<[u8; 32]> {
    weights_fingerprint_in_cache(checkpoint, None)
}

/// Like [`weights_fingerprint`], storing the sidecar digest cache under `cache_dir` when given.
pub fn weights_fingerprint_in_cache(
    checkpoint: &Path,
    cache_dir: Option<&Path>,
) -> io::Result<[u8; 32]> {
    weights_fingerprint_with_manifest(checkpoint, cache_dir, None)
}

/// Compute the DeepSeek checkpoint weights digest from already-opened shard descriptors
/// and pre-read metadata bytes so hashing and model loading share one pinned file identity.
pub(crate) fn deepseek_weights_fingerprint_from_files(
    canonical_root: &Path,
    cache_dir: Option<&Path>,
    config_bytes: &[u8],
    index_bytes: Option<&[u8]>,
    engram_digest: [u8; 32],
    shards: &[(&Path, &File)],
) -> io::Result<[u8; 32]> {
    let mut hasher = Sha256::new();
    hasher.update(b"vesperforge/weights/v3\0");
    hasher.update(&(config_bytes.len() as u64).to_le_bytes());
    hasher.update(config_bytes);
    if let Some(index) = index_bytes {
        hasher.update(&[1]);
        hasher.update(&(index.len() as u64).to_le_bytes());
        hasher.update(index);
    } else {
        hasher.update(&[0]);
    }
    hasher.update(&engram_digest);
    hash_safetensors_files(&mut hasher, canonical_root, true, shards, cache_dir)?;
    Ok(hasher.finalize())
}

fn hash_safetensors_files(
    hasher: &mut Sha256,
    root: &Path,
    deepseek: bool,
    shards: &[(&Path, &File)],
    cache_dir: Option<&Path>,
) -> io::Result<()> {
    let mut spans = Vec::with_capacity(shards.len());
    for &(path, file) in shards {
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
        file.read_exact_at(&mut json, 8)?;
        let parsed: serde_json::Value = serde_json::from_slice(&json)
            .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err.to_string()))?;
        if !parsed.is_object() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid safetensors header"));
        }
        hasher.update(&header_len.to_le_bytes());
        hasher.update(&json);
        let data_start = 8u64.saturating_add(header_len);
        spans.push((file, data_start, size));
    }
    let digests = crate::weight_digest::digest_files(&spans, cache_dir)?;
    for ((_, data_start, file_len), digest) in spans.iter().zip(digests) {
        hasher.update(&data_start.to_le_bytes());
        hasher.update(&file_len.to_le_bytes());
        hasher.update(&digest);
    }
    Ok(())
}

fn weights_fingerprint_with_manifest(
    checkpoint: &Path,
    cache_dir: Option<&Path>,
    deepseek: Option<(&crate::deepseek41_loader::DeepSeek41Manifest, [u8; 32])>,
) -> io::Result<[u8; 32]> {
    let mut hasher = Sha256::new();
    hasher.update(b"vesperforge/weights/v3\0");
    if crate::gguf::is_gguf(checkpoint) {
        let paths = crate::gguf::shard_paths(checkpoint)?;
        let mut sizes = Vec::with_capacity(paths.len());
        for path in &paths {
            sizes.push(fs::metadata(path)?.len());
        }
        let regions: Vec<_> = paths
            .iter()
            .zip(&sizes)
            .map(|(path, &size)| crate::weight_digest::Region::new(path, 0, size))
            .collect();
        let digests = crate::weight_digest::digest_regions(&regions, cache_dir)?;
        for ((path, size), digest) in paths.iter().zip(sizes).zip(digests) {
            hasher.update(path.file_name().unwrap_or_default().as_encoded_bytes());
            hasher.update(&[0]);
            hasher.update(&size.to_le_bytes());
            hasher.update(&0u64.to_le_bytes());
            hasher.update(&size.to_le_bytes());
            hasher.update(&digest);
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
    let recognized = serde_json::from_slice(&config).ok()
        .is_some_and(|raw| crate::deepseek41_loader::DeepSeek41Config::recognizes(&raw));
    let invalid = |err| io::Error::new(io::ErrorKind::InvalidData, err);
    let inspected = if deepseek.is_none() && recognized {
        let manifest = crate::deepseek41_loader::DeepSeek41Manifest::inspect(checkpoint, false)
            .map_err(invalid)?;
        let path = checkpoint.join("tokenizer.json");
        let engram = crate::deepseek41_engram::DeepSeek41EngramHasher::from_tokenizer(
            &path, manifest.config.vocab_size, manifest.config.engram_compressed_vocab_size,
        ).map_err(|err| invalid(format!("{}: {err}", path.display())))?;
        Some((manifest, engram.table_digest()))
    } else {
        None
    };
    let manifest = deepseek.or_else(|| inspected.as_ref().map(|(m, digest)| (m, *digest)));
    if let Some((_, digest)) = manifest {
        hasher.update(&digest);
    }
    let deepseek = manifest.is_some();
    let root = if deepseek { fs::canonicalize(checkpoint)? } else { checkpoint.to_path_buf() };
    let mut shards: Vec<_> = if let Some((manifest, _)) = manifest {
        manifest.adopted_files()
    } else {
        fs::read_dir(checkpoint)?
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| path.extension().is_some_and(|ext| ext == "safetensors"))
            .collect()
    };
    shards.sort();
    let mut opened = Vec::with_capacity(shards.len());
    for path in &shards {
        opened.push((path.as_path(), File::open(path)?));
    }
    let refs: Vec<(&Path, &File)> = opened.iter().map(|(path, file)| (*path, file)).collect();
    hash_safetensors_files(&mut hasher, &root, deepseek, &refs, cache_dir)?;
    Ok(hasher.finalize())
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
        )
        .unwrap();
        assert_ne!(from_reopened, before);

        let _ = fs::remove_dir_all(&dir);
    }
}
