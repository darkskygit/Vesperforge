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
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::{Arc, Mutex};

use crate::context_store::crypto::sha256;
use crate::context_store::ring::{CaptureStatus, CaptureTicket, Enqueue, WriteBehindRing};
use crate::context_store::segment::{MAX_PAYLOAD_BYTES, Payload};
use crate::context_store::{BlockKey, ContextStore, EphemeralStore, KeyDomain, RecordId};
use crate::text::{SNAPSHOT_BLOCK, SnapshotRecord, TextError, TextSession};

const DIALECT: &[u8] = b"vesperforge/session-snapshot/v1";
const ANCHOR_HEADER: usize = 8;
const FINGERPRINT_SAMPLES: u64 = 16;
const FINGERPRINT_SAMPLE_BYTES: usize = 4096;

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
pub struct Domain {
    weights: [u8; 32],
    identity: Vec<u8>,
}

impl Domain {
    /// `identity` is [`TextSession::snapshot_identity`] of the sessions that share snapshots.
    pub fn new(weights: [u8; 32], identity: Vec<u8>) -> Self {
        Self { weights, identity }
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

/// A snapshot read from the store, ready to restore into a session.
pub struct Restored {
    pub end: usize,
    pub tip: BlockKey,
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

    /// Read the deepest snapshot of `tokens` that ends at one of `boundaries`.
    pub fn find(&self, domain: &Domain, tokens: &[u32], boundaries: &[usize]) -> Option<Restored> {
        let deepest = *boundaries.iter().max()?;
        let chain = domain.blocks(tokens, deepest);
        let mut ends = boundaries.to_vec();
        ends.sort_unstable_by(|a, b| b.cmp(a));
        ends.into_iter().find_map(|end| {
            let blocks = &chain[..end / SNAPSHOT_BLOCK];
            let tip = domain.anchor(blocks.last()?.key, end, 0).key;
            if !self.present(tip) || !blocks.iter().all(|block| self.present(block.key)) {
                return None;
            }
            let anchor = self.read_anchor(domain, blocks.last()?.key, end)?;
            let blocks = blocks.iter().map(|block| self.read(block.key)).collect::<Option<Vec<_>>>()?;
            Some(Restored { end, tip, blocks, anchor })
        })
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
        let tip = self.store_parts(domain, tokens, end, anchor, |ends, sink| {
            session.export_snapshot(end, ends, anchor, sink).is_ok()
        });
        if anchor { tip } else { None }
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
        self.store_parts(domain, tokens, end, false, export).is_some()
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
        self.store_parts(domain, tokens, end, true, export)
    }

    fn store_parts(
        &self,
        domain: &Domain,
        tokens: &[u32],
        end: usize,
        anchor: bool,
        export: impl FnOnce(&[u64], &mut dyn FnMut(SnapshotRecord<'_>) -> bool) -> bool,
    ) -> Option<BlockKey> {
        let chain = domain.blocks(tokens, end);
        let parent = chain.last()?.key;
        let tip = domain.anchor(parent, end, 0);
        let target = self.target();
        let mut queued = self.cache.queued.lock().unwrap();
        queued.retain(|_, ticket| ticket.status() == CaptureStatus::Pending);
        let stored = |key: BlockKey, queued: &HashMap<(usize, BlockKey), CaptureTicket>| {
            self.present(key) || queued.contains_key(&(target, key))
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
        if stored(tip.key, &queued) && missing.is_empty() {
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
                complete = self.enqueue(&mut queued, target, tip, &first)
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

/// A digest that names one checkpoint without reading all of its weights: `config.json`,
/// and for each safetensors or GGUF shard its name, size, header and evenly spaced sample pages.
pub fn weights_fingerprint(checkpoint: &Path) -> io::Result<[u8; 32]> {
    let mut bytes = b"vesperforge/weights/v1".to_vec();
    if crate::gguf::is_gguf(checkpoint) {
        for path in crate::gguf::shard_paths(checkpoint)? {
            let mut file = File::open(&path)?;
            let size = file.metadata()?.len();
            bytes.extend_from_slice(path.file_name().unwrap_or_default().as_encoded_bytes());
            bytes.extend_from_slice(&size.to_le_bytes());
            let head = size.min(64 * 1024) as usize;
            let mut header = vec![0; head];
            file.read_exact(&mut header)?;
            bytes.extend_from_slice(&header);
            let mut page = vec![0; FINGERPRINT_SAMPLE_BYTES];
            for sample in 0..FINGERPRINT_SAMPLES {
                let offset = size * sample / FINGERPRINT_SAMPLES;
                file.seek(SeekFrom::Start(offset))?;
                let read = file.read(&mut page)?;
                bytes.extend_from_slice(&page[..read]);
            }
        }
        return Ok(sha256(&bytes));
    }
    bytes.extend_from_slice(&fs::read(checkpoint.join("config.json"))?);
    let mut shards: Vec<_> = fs::read_dir(checkpoint)?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "safetensors"))
        .collect();
    shards.sort();
    for path in shards {
        let mut file = File::open(&path)?;
        let size = file.metadata()?.len();
        bytes.extend_from_slice(path.file_name().unwrap_or_default().as_encoded_bytes());
        bytes.extend_from_slice(&size.to_le_bytes());
        let mut header = [0; 8];
        file.read_exact(&mut header)?;
        let header_len = u64::from_le_bytes(header);
        if header_len > size.saturating_sub(8) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid safetensors header"));
        }
        let mut json = vec![0; header_len as usize];
        file.read_exact(&mut json)?;
        bytes.extend_from_slice(&json);
        let body = 8 + header_len;
        let span = size - body;
        let mut page = vec![0; FINGERPRINT_SAMPLE_BYTES];
        for sample in 0..FINGERPRINT_SAMPLES {
            let offset = body + span * sample / FINGERPRINT_SAMPLES;
            file.seek(SeekFrom::Start(offset))?;
            let read = file.read(&mut page)?;
            bytes.extend_from_slice(&page[..read]);
        }
    }
    Ok(sha256(&bytes))
}
