//! Dynamic memory-aware `F_NOCACHE` disk streaming for Engram/PLE and GLM token tables.

use std::{
    alloc::{Layout as AllocLayout, alloc, dealloc},
    cell::RefCell,
    collections::{HashMap, VecDeque},
    ffi::{OsStr, c_void},
    fs::File,
    io,
    mem::MaybeUninit,
    ops::Range,
    os::fd::AsRawFd,
    os::unix::fs::MetadataExt,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Arc, Condvar, Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

use rayon::prelude::*;

use crate::ple::{self, HEADS, Hash, Layout};

pub(crate) const PAGE_SIZE: usize = 16 * 1024;
pub(crate) const MAX_COALESCED_READ: usize = 256 * 1024;
pub(crate) const DEFAULT_PLE_CACHE_MIB: usize = 256;
pub(crate) const DEFAULT_GLM_CACHE_MIB: usize = 64;
pub(crate) const DEFAULT_LOW_WATERMARK_MIB: u64 = 20 * 1024;
pub(crate) const BASE_SAFETY_HEADROOM_BYTES: u64 = 24 << 30;
pub(crate) const STREAM_SAFETY_STEP_BYTES: u64 = 16 << 30;
pub(crate) const PROBE_THROTTLE_NS: u64 = 50_000_000;

const PARALLEL_TOKENS: usize = 32;
const CACHE_WAYS: usize = 8;
const MAX_CACHE_SHARDS: usize = 128;
const CACHE_META_BYTES_PER_SLOT: usize = 16;
const PREFETCH_THREADS: usize = 4;
const MAX_INFLIGHT_PREFETCHES: usize = 32;
const MAX_PREFETCH_TOKENS: usize = 16;

/// Streaming policy selected by `VESPERFORGE_ENGRAM_STREAM=auto|always|never`
/// (default `auto`). When unset, explicit legacy `VESPERFORGE_FLASH_PLE_MMAP`
/// or `VESPERFORGE_GLM_MMAP_EMBED` (`1` or `0`) overrides the default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StreamMode {
    Auto,
    Always,
    Never,
}

impl StreamMode {
    pub(crate) fn from_env(legacy_env: Option<&OsStr>) -> Self {
        Self::parse(
            std::env::var_os("VESPERFORGE_ENGRAM_STREAM").as_deref(),
            legacy_env,
        )
    }

    pub(crate) fn parse(primary: Option<&OsStr>, legacy: Option<&OsStr>) -> Self {
        if let Some(value) = primary.and_then(OsStr::to_str) {
            if value.eq_ignore_ascii_case("always") || value == "1" {
                return Self::Always;
            }
            if value.eq_ignore_ascii_case("never") || value == "0" {
                return Self::Never;
            }
            if value.eq_ignore_ascii_case("auto") {
                return Self::Auto;
            }
        }
        if let Some(value) = legacy {
            return if value == "1" {
                Self::Always
            } else if value == "0" {
                Self::Never
            } else {
                Self::Auto
            };
        }
        Self::Auto
    }
}

pub(crate) fn safety_headroom_bytes(streams: usize) -> u64 {
    BASE_SAFETY_HEADROOM_BYTES
        .saturating_add((streams.saturating_sub(1) as u64).saturating_mul(STREAM_SAFETY_STEP_BYTES))
}

pub(crate) fn should_stream_at_load(
    mode: StreamMode,
    backbone_bytes: u64,
    table_bytes: u64,
    streams: usize,
    limits: Option<[u64; 4]>,
) -> bool {
    match mode {
        StreamMode::Always => true,
        StreamMode::Never => false,
        StreamMode::Auto => {
            let Some([_recommended, reclaimable_bytes, pressure, _override]) = limits else {
                return false;
            };
            let needed = backbone_bytes
                .saturating_add(table_bytes)
                .saturating_add(safety_headroom_bytes(streams));
            reclaimable_bytes < needed || pressure > 1
        }
    }
}

/// Runtime low-watermark threshold in bytes (`VESPERFORGE_STREAM_LOW_WATERMARK_MIB`,
/// default `20480` MiB = 20 GiB).
pub(crate) fn low_watermark_bytes() -> u64 {
    parse_low_watermark_bytes(std::env::var_os("VESPERFORGE_STREAM_LOW_WATERMARK_MIB").as_deref())
}

pub(crate) fn parse_low_watermark_bytes(value: Option<&OsStr>) -> u64 {
    let mib = value
        .and_then(OsStr::to_str)
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(DEFAULT_LOW_WATERMARK_MIB);
    mib.saturating_mul(1 << 20)
}

pub(crate) fn should_evict_at_runtime(
    mode: StreamMode,
    reclaimable_bytes: u64,
    pressure: u64,
    low_watermark_bytes: u64,
) -> bool {
    mode == StreamMode::Auto && (reclaimable_bytes < low_watermark_bytes || pressure > 1)
}

/// Hot-row cache budget in bytes (`VESPERFORGE_STREAM_CACHE_MIB`, in MiB).
/// Resident models keep this cache unallocated (0 B) until streaming activates.
pub(crate) fn cache_limit_bytes(default_mib: usize) -> usize {
    parse_cache_limit_bytes(
        std::env::var_os("VESPERFORGE_STREAM_CACHE_MIB").as_deref(),
        default_mib,
    )
}

pub(crate) fn parse_cache_limit_bytes(value: Option<&OsStr>, default_mib: usize) -> usize {
    let mib = value
        .and_then(OsStr::to_str)
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(default_mib);
    mib.saturating_mul(1 << 20)
}

pub(crate) fn monotonic_now_ns() -> u64 {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64
}

pub(crate) struct NocacheFile {
    file: File,
    len: usize,
    id: usize,
}

impl NocacheFile {
    pub(crate) fn open(file: File, len: usize, id: usize) -> io::Result<Self> {
        let metadata = file.metadata()?;
        if !metadata.is_file() || metadata.len() != len as u64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid safetensors file length",
            ));
        }
        #[cfg(target_os = "macos")]
        {
            // SAFETY: F_NOCACHE with 1 disables OS page-cache retention for this fd.
            let rc = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1) };
            if rc == -1 {
                return Err(io::Error::last_os_error());
            }
        }
        Ok(Self { file, len, id })
    }

    pub(crate) fn id(&self) -> usize {
        self.id
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    fn pread_exact(&self, offset: usize, buf: &mut [u8]) -> io::Result<usize> {
        let mut total = 0;
        while total < buf.len() {
            // SAFETY: buf[total..] is writable and valid for buf.len() - total bytes,
            // and pread is thread-safe without modifying the descriptor cursor.
            let rc = unsafe {
                libc::pread(
                    self.file.as_raw_fd(),
                    buf[total..].as_mut_ptr().cast(),
                    buf.len() - total,
                    (offset + total) as libc::off_t,
                )
            };
            if rc < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(err);
            }
            if rc == 0 {
                break;
            }
            total += rc as usize;
        }
        Ok(total)
    }
}

#[derive(Default)]
pub(crate) struct FilePool {
    by_inode: HashMap<(u64, u64), Arc<NocacheFile>>,
    next_id: usize,
}

impl FilePool {
    pub(crate) fn open(&mut self, file: File, len: usize) -> io::Result<Arc<NocacheFile>> {
        let meta = file.metadata()?;
        let key = (meta.dev(), meta.ino());
        if let Some(existing) = self.by_inode.get(&key) {
            if existing.len() != len {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "safetensors file length changed",
                ));
            }
            return Ok(existing.clone());
        }
        let id = self.next_id;
        self.next_id += 1;
        let nocache = Arc::new(NocacheFile::open(file, len, id)?);
        self.by_inode.insert(key, nocache.clone());
        Ok(nocache)
    }
}

#[derive(Clone)]
pub(crate) struct TensorRange {
    pub(crate) file: Arc<NocacheFile>,
    pub(crate) start: usize,
    pub(crate) row_bytes: usize,
    pub(crate) rows: usize,
}

impl TensorRange {
    pub(crate) fn byte_len(&self) -> u64 {
        (self.row_bytes as u64).saturating_mul(self.rows as u64)
    }

    fn row_offset(&self, row: usize) -> usize {
        self.start + row * self.row_bytes
    }
}

struct AlignedSlab {
    ptr: std::ptr::NonNull<u8>,
    layout: AllocLayout,
}

impl AlignedSlab {
    fn new(size: usize, align: usize) -> Self {
        let size = size.max(align);
        let layout = AllocLayout::from_size_align(size, align).expect("valid aligned slab layout");
        // SAFETY: size > 0 and align is a non-zero power of two.
        let raw = unsafe { alloc(layout) };
        let ptr = std::ptr::NonNull::new(raw).expect("aligned slab allocation failed");
        Self { ptr, layout }
    }

    fn ensure_capacity(&mut self, needed: usize) {
        if needed <= self.layout.size() {
            return;
        }
        *self = Self::new(needed, self.layout.align());
    }

    fn as_slice(&self) -> &[u8] {
        // SAFETY: ptr is valid for layout.size() bytes.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.layout.size()) }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: ptr is uniquely owned and valid for layout.size() bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.layout.size()) }
    }
}

impl Drop for AlignedSlab {
    fn drop(&mut self) {
        // SAFETY: self.ptr was allocated with self.layout.
        unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
    }
}

thread_local! {
    static THREAD_SLAB: RefCell<AlignedSlab> = RefCell::new(AlignedSlab::new(MAX_COALESCED_READ, PAGE_SIZE));
}

#[inline]
fn align_down(value: usize, align: usize) -> usize {
    value & !(align - 1)
}

#[inline]
fn align_up(value: usize, align: usize) -> usize {
    (value + align - 1) & !(align - 1)
}

struct ReadPiece<'a> {
    file_id: usize,
    file: &'a Arc<NocacheFile>,
    byte_start: usize,
    byte_len: usize,
    dst_offset: usize,
}

struct CoalescedIo<'a> {
    file: &'a Arc<NocacheFile>,
    aligned_start: usize,
    aligned_end: usize,
    pieces: Range<usize>,
}

struct SharedBuf {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: Callers guarantee every ReadPiece writes to a strictly disjoint byte
// range within [0..len) of the staging allocation.
unsafe impl Send for SharedBuf {}
unsafe impl Sync for SharedBuf {}

impl SharedBuf {
    unsafe fn write_at(&self, offset: usize, src: &[u8]) {
        debug_assert!(offset + src.len() <= self.len);
        // SAFETY: Caller verified offset..offset+src.len() is disjoint from all
        // other concurrent writes and within bounds.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), self.ptr.add(offset), src.len());
        }
    }
}

#[derive(Default)]
struct StreamCounters {
    cache_hits: AtomicU64,
    cache_misses: AtomicU64,
    cache_evictions: AtomicU64,
    nocache_pread_calls: AtomicU64,
    nocache_pread_bytes: AtomicU64,
    coalesced_batches: AtomicU64,
    prefetches_launched: AtomicU64,
    prefetches_hit: AtomicU64,
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct StreamStatsSnapshot {
    pub(crate) cache_hits: u64,
    pub(crate) cache_misses: u64,
    pub(crate) cache_evictions: u64,
    pub(crate) nocache_pread_calls: u64,
    pub(crate) nocache_pread_bytes: u64,
    pub(crate) coalesced_batches: u64,
    pub(crate) prefetches_launched: u64,
    pub(crate) prefetches_hit: u64,
}

#[cfg(test)]
impl StreamCounters {
    fn snapshot(&self) -> StreamStatsSnapshot {
        StreamStatsSnapshot {
            cache_hits: self.cache_hits.load(Ordering::Relaxed),
            cache_misses: self.cache_misses.load(Ordering::Relaxed),
            cache_evictions: self.cache_evictions.load(Ordering::Relaxed),
            nocache_pread_calls: self.nocache_pread_calls.load(Ordering::Relaxed),
            nocache_pread_bytes: self.nocache_pread_bytes.load(Ordering::Relaxed),
            coalesced_batches: self.coalesced_batches.load(Ordering::Relaxed),
            prefetches_launched: self.prefetches_launched.load(Ordering::Relaxed),
            prefetches_hit: self.prefetches_hit.load(Ordering::Relaxed),
        }
    }
}

fn execute_coalesced_reads(
    pieces: &mut [ReadPiece<'_>],
    staging: &mut [u8],
    counters: &StreamCounters,
) -> io::Result<()> {
    if pieces.is_empty() {
        return Ok(());
    }
    pieces.sort_unstable_by_key(|p| (p.file_id, p.byte_start));

    let mut ios: Vec<CoalescedIo<'_>> = Vec::with_capacity(pieces.len());
    let mut i = 0;
    while i < pieces.len() {
        let file = pieces[i].file;
        let file_id = pieces[i].file_id;
        let aligned_start = align_down(pieces[i].byte_start, PAGE_SIZE);
        let mut aligned_end = align_up(pieces[i].byte_start + pieces[i].byte_len, PAGE_SIZE).min(file.len());
        let start_idx = i;
        i += 1;
        while i < pieces.len() && pieces[i].file_id == file_id {
            let p_start = align_down(pieces[i].byte_start, PAGE_SIZE);
            let p_end =
                align_up(pieces[i].byte_start + pieces[i].byte_len, PAGE_SIZE).min(file.len());
            let merged_end = aligned_end.max(p_end);
            if p_start <= aligned_end && merged_end - aligned_start <= MAX_COALESCED_READ {
                aligned_end = merged_end;
                i += 1;
            } else {
                break;
            }
        }
        ios.push(CoalescedIo {
            file,
            aligned_start,
            aligned_end,
            pieces: start_idx..i,
        });
    }

    counters
        .coalesced_batches
        .fetch_add(ios.len() as u64, Ordering::Relaxed);

    let shared = SharedBuf {
        ptr: staging.as_mut_ptr(),
        len: staging.len(),
    };
    let run_io = |io_op: &CoalescedIo<'_>| -> io::Result<()> {
        let req = io_op.aligned_end - io_op.aligned_start;
        THREAD_SLAB.with(|cell| -> io::Result<()> {
            let mut slab = cell.borrow_mut();
            slab.ensure_capacity(req);
            let buf = &mut slab.as_mut_slice()[..req];
            let got = io_op.file.pread_exact(io_op.aligned_start, buf)?;
            counters.nocache_pread_calls.fetch_add(1, Ordering::Relaxed);
            counters
                .nocache_pread_bytes
                .fetch_add(got as u64, Ordering::Relaxed);
            for piece in &pieces[io_op.pieces.clone()] {
                let rel = piece.byte_start - io_op.aligned_start;
                let end = rel + piece.byte_len;
                if end > got {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "unexpected EOF reading streaming tensor",
                    ));
                }
                // SAFETY: Every piece targets a unique destination slice in staging.
                unsafe { shared.write_at(piece.dst_offset, &slab.as_slice()[rel..end]) };
            }
            Ok(())
        })
    };

    if ios.len() >= 4 {
        ios.par_iter().try_for_each(run_io)
    } else {
        for io_op in &ios {
            run_io(io_op)?;
        }
        Ok(())
    }
}

#[inline]
fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

struct CacheShard {
    sets: usize,
    row_bytes: usize,
    tags: Box<[u64]>,
    refs: Box<[u8]>,
    hands: Box<[u8]>,
    data: Box<[u8]>,
}

impl CacheShard {
    fn new(sets: usize, row_bytes: usize) -> Self {
        let slots = sets * CACHE_WAYS;
        Self {
            sets,
            row_bytes,
            tags: vec![u64::MAX; slots].into_boxed_slice(),
            refs: vec![0; slots].into_boxed_slice(),
            hands: vec![0; sets].into_boxed_slice(),
            data: vec![0; slots * row_bytes].into_boxed_slice(),
        }
    }

    #[cfg(test)]
    fn allocated_bytes(&self) -> usize {
        self.tags.len() * std::mem::size_of::<u64>()
            + self.refs.len()
            + self.hands.len()
            + self.data.len()
    }

    fn get(&mut self, set_idx: usize, key: u64, dst: &mut [u8]) -> bool {
        let base = set_idx * CACHE_WAYS;
        for way in 0..CACHE_WAYS {
            let slot = base + way;
            if self.tags[slot] == key {
                self.refs[slot] = 1;
                let off = slot * self.row_bytes;
                dst.copy_from_slice(&self.data[off..off + self.row_bytes]);
                return true;
            }
        }
        false
    }

    fn put(&mut self, set_idx: usize, key: u64, src: &[u8]) -> bool {
        let base = set_idx * CACHE_WAYS;
        for way in 0..CACHE_WAYS {
            let slot = base + way;
            if self.tags[slot] == key {
                self.refs[slot] = 1;
                let off = slot * self.row_bytes;
                self.data[off..off + self.row_bytes].copy_from_slice(src);
                return false;
            }
        }
        for way in 0..CACHE_WAYS {
            let slot = base + way;
            if self.tags[slot] == u64::MAX {
                self.tags[slot] = key;
                self.refs[slot] = 1;
                let off = slot * self.row_bytes;
                self.data[off..off + self.row_bytes].copy_from_slice(src);
                return false;
            }
        }
        let mut hand = self.hands[set_idx] as usize;
        loop {
            let slot = base + hand;
            if self.refs[slot] == 0 {
                self.tags[slot] = key;
                self.refs[slot] = 1;
                let off = slot * self.row_bytes;
                self.data[off..off + self.row_bytes].copy_from_slice(src);
                self.hands[set_idx] = ((hand + 1) & (CACHE_WAYS - 1)) as u8;
                return true;
            }
            self.refs[slot] = 0;
            hand = (hand + 1) & (CACHE_WAYS - 1);
        }
    }
}

#[repr(align(64))]
struct PaddedShard(Mutex<CacheShard>);

struct HotRowCache {
    shards: Box<[PaddedShard]>,
    row_bytes: usize,
}

impl HotRowCache {
    fn new(max_bytes: usize, row_bytes: usize) -> Option<Self> {
        if max_bytes == 0 || row_bytes == 0 {
            return None;
        }
        let slot_cost = row_bytes + CACHE_META_BYTES_PER_SLOT;
        let total_slots = max_bytes / slot_cost;
        let total_sets = total_slots / CACHE_WAYS;
        if total_sets == 0 {
            return None;
        }
        let num_shards = total_sets.clamp(1, MAX_CACHE_SHARDS);
        let sets_per_shard = (total_sets / num_shards).max(1);
        let shards = (0..num_shards)
            .map(|_| PaddedShard(Mutex::new(CacheShard::new(sets_per_shard, row_bytes))))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Some(Self { shards, row_bytes })
    }

    #[cfg(test)]
    fn allocated_bytes(&self) -> usize {
        self.shards
            .iter()
            .map(|shard| shard.0.lock().unwrap().allocated_bytes())
            .sum()
    }

    fn locate(&self, key: u64, sets: usize) -> (usize, usize) {
        let h = mix64(key);
        let shard = (h as usize) % self.shards.len();
        let set = ((h >> 24) as usize) % sets;
        (shard, set)
    }

    fn get(&self, key: u64, dst: &mut [u8]) -> bool {
        debug_assert_eq!(dst.len(), self.row_bytes);
        let h = mix64(key);
        let shard_idx = (h as usize) % self.shards.len();
        let mut shard = self.shards[shard_idx].0.lock().unwrap();
        let set_idx = ((h >> 24) as usize) % shard.sets;
        shard.get(set_idx, key, dst)
    }

    fn contains(&self, key: u64) -> bool {
        let h = mix64(key);
        let shard_idx = (h as usize) % self.shards.len();
        let shard = self.shards[shard_idx].0.lock().unwrap();
        let set_idx = ((h >> 24) as usize) % shard.sets;
        let base = set_idx * CACHE_WAYS;
        (0..CACHE_WAYS).any(|way| shard.tags[base + way] == key)
    }

    fn put(&self, key: u64, src: &[u8]) -> bool {
        debug_assert_eq!(src.len(), self.row_bytes);
        let (_, _) = (key, src);
        let h = mix64(key);
        let shard_idx = (h as usize) % self.shards.len();
        let mut shard = self.shards[shard_idx].0.lock().unwrap();
        let set_idx = ((h >> 24) as usize) % shard.sets;
        let _ = self.locate(key, shard.sets);
        shard.put(set_idx, key, src)
    }
}

struct LazyHotCache {
    max_bytes: usize,
    row_bytes: usize,
    inner: OnceLock<Option<HotRowCache>>,
}

impl LazyHotCache {
    fn new(max_bytes: usize, row_bytes: usize) -> Self {
        Self {
            max_bytes,
            row_bytes,
            inner: OnceLock::new(),
        }
    }

    fn activate(&self) -> Option<&HotRowCache> {
        self.inner
            .get_or_init(|| HotRowCache::new(self.max_bytes, self.row_bytes))
            .as_ref()
    }

    #[cfg(test)]
    fn is_allocated(&self) -> bool {
        self.inner.get().is_some_and(Option::is_some)
    }

    #[cfg(test)]
    fn allocated_bytes(&self) -> usize {
        self.inner
            .get()
            .and_then(Option::as_ref)
            .map_or(0, HotRowCache::allocated_bytes)
    }
}

struct PrefetchPool {
    queue: Arc<(Mutex<VecDeque<Box<dyn FnOnce() + Send>>>, Condvar)>,
}

impl PrefetchPool {
    fn global() -> &'static Self {
        static POOL: OnceLock<PrefetchPool> = OnceLock::new();
        POOL.get_or_init(|| {
            let queue: Arc<(Mutex<VecDeque<Box<dyn FnOnce() + Send>>>, Condvar)> =
                Arc::new((Mutex::new(VecDeque::new()), Condvar::new()));
            for idx in 0..PREFETCH_THREADS {
                let q = queue.clone();
                std::thread::Builder::new()
                    .name(format!("vf-engram-io-{idx}"))
                    .spawn(move || {
                        loop {
                            let task = {
                                let (lock, cvar) = &*q;
                                let mut guard = lock.lock().unwrap();
                                while guard.is_empty() {
                                    guard = cvar.wait(guard).unwrap();
                                }
                                guard.pop_front()
                            };
                            if let Some(job) = task {
                                job();
                            }
                        }
                    })
                    .expect("spawn engram stream IO worker");
            }
            PrefetchPool { queue }
        })
    }

    fn spawn(&self, job: impl FnOnce() + Send + 'static) {
        let (lock, cvar) = &*self.queue;
        let mut guard = lock.lock().unwrap();
        guard.push_back(Box::new(job));
        cvar.notify_one();
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct PrefetchKey {
    layer_idx: usize,
    eos: u32,
    history: [u32; 2],
    len: u8,
    tokens: [u32; MAX_PREFETCH_TOKENS],
}

impl PrefetchKey {
    fn new(layer_idx: usize, eos: u32, history: [u32; 2], slice: &[u32]) -> Self {
        let mut tokens = [0; MAX_PREFETCH_TOKENS];
        tokens[..slice.len()].copy_from_slice(slice);
        Self {
            layer_idx,
            eos,
            history,
            len: slice.len() as u8,
            tokens,
        }
    }
}

struct PrefetchResult {
    weight: Vec<u8>,
    scales: Vec<u8>,
    biases: Vec<u8>,
    next_history: [u32; 2],
}

struct PrefetchSlot {
    done: Mutex<Option<io::Result<PrefetchResult>>>,
    cvar: Condvar,
}

impl PrefetchSlot {
    fn new() -> Self {
        Self {
            done: Mutex::new(None),
            cvar: Condvar::new(),
        }
    }

    fn complete(&self, res: io::Result<PrefetchResult>) {
        let mut guard = self.done.lock().unwrap();
        *guard = Some(res);
        self.cvar.notify_all();
    }

    fn wait(&self) -> io::Result<PrefetchResult> {
        let mut guard = self.done.lock().unwrap();
        while guard.is_none() {
            guard = self.cvar.wait(guard).unwrap();
        }
        guard.take().unwrap()
    }
}

struct EngramLayerTable {
    layer_idx: usize,
    layout: Layout,
    rows: usize,
    shards: Box<[[TensorRange; 3]]>,
}

impl EngramLayerTable {
    fn row_key(&self, shard: usize, row: usize) -> u64 {
        ((self.layer_idx as u64) << 40) | ((shard as u64) << 28) | (row as u64)
    }

    fn byte_len(&self) -> u64 {
        self.shards
            .iter()
            .flat_map(|comps| comps.iter())
            .map(TensorRange::byte_len)
            .sum()
    }
}

pub(crate) struct EngramLayerContext {
    engine: *const EngramStreamEngine,
    layer_index_pos: usize,
    layer_idx: usize,
    shard_rows: usize,
    layout: Layout,
}

// SAFETY: EngramLayerContext is owned by Box<EngramStreamEngine> and read-only
// through shared engine references after construction.
unsafe impl Send for EngramLayerContext {}
unsafe impl Sync for EngramLayerContext {}

pub(crate) struct EngramLayerBinding {
    pub(crate) layer_idx: usize,
    pub(crate) tables: *const c_void,
    pub(crate) shard_rows: usize,
    pub(crate) head_width: i32,
    pub(crate) group_size: i32,
    pub(crate) bits: i32,
    pub(crate) pack: ple::PackRows,
    pub(crate) prefetch: ple::PrefetchRows,
}

pub(crate) struct EngramStreamEngine {
    _files: Vec<Arc<NocacheFile>>,
    layers: Vec<Arc<EngramLayerTable>>,
    contexts: Vec<EngramLayerContext>,
    cache: LazyHotCache,
    inflight: Mutex<VecDeque<(PrefetchKey, Arc<PrefetchSlot>)>>,
    counters: StreamCounters,
}

// SAFETY: All internal shared state uses Mutex, OnceLock, and Atomics while NocacheFile only
// uses stateless pread on shared immutable descriptors.
unsafe impl Send for EngramStreamEngine {}
unsafe impl Sync for EngramStreamEngine {}

pub(crate) struct EngramStreamBuilder {
    files: FilePool,
    layers: Vec<(usize, Layout, usize, Box<[[TensorRange; 3]]>)>,
    cache_bytes: usize,
}

impl EngramStreamBuilder {
    pub(crate) fn new(cache_bytes: usize) -> Self {
        Self {
            files: FilePool::default(),
            layers: Vec::new(),
            cache_bytes,
        }
    }

    pub(crate) fn files_mut(&mut self) -> &mut FilePool {
        &mut self.files
    }

    pub(crate) fn add_layer(
        &mut self,
        layer_idx: usize,
        layout: Layout,
        rows: usize,
        shards: Box<[[TensorRange; 3]]>,
    ) {
        self.layers.push((layer_idx, layout, rows, shards));
    }

    pub(crate) fn finish(self) -> Option<Box<EngramStreamEngine>> {
        if self.layers.is_empty() {
            return None;
        }
        let max_row_bytes = self
            .layers
            .iter()
            .map(|(_, layout, _, _)| layout.total_row_bytes())
            .max()
            .unwrap_or(0);
        let files: Vec<_> = self.files.by_inode.into_values().collect();
        let layers: Vec<_> = self
            .layers
            .into_iter()
            .map(|(layer_idx, layout, rows, shards)| {
                Arc::new(EngramLayerTable {
                    layer_idx,
                    layout,
                    rows,
                    shards,
                })
            })
            .collect();
        let contexts: Vec<_> = layers
            .iter()
            .enumerate()
            .map(|(pos, layer)| EngramLayerContext {
                engine: std::ptr::null(),
                layer_index_pos: pos,
                layer_idx: layer.layer_idx,
                shard_rows: layer.rows,
                layout: layer.layout,
            })
            .collect();
        let mut engine = Box::new(EngramStreamEngine {
            _files: files,
            layers,
            contexts,
            cache: LazyHotCache::new(self.cache_bytes, max_row_bytes),
            inflight: Mutex::new(VecDeque::with_capacity(MAX_INFLIGHT_PREFETCHES)),
            counters: StreamCounters::default(),
        });
        let engine_ptr: *const EngramStreamEngine = &*engine;
        for ctx in &mut engine.contexts {
            ctx.engine = engine_ptr;
        }
        Some(engine)
    }
}

impl EngramStreamEngine {
    pub(crate) fn activate(&self) {
        let _ = self.cache.activate();
    }

    #[cfg(test)]
    pub(crate) fn is_cache_allocated(&self) -> bool {
        self.cache.is_allocated()
    }

    #[cfg(test)]
    pub(crate) fn cache_allocated_bytes(&self) -> usize {
        self.cache.allocated_bytes()
    }

    pub(crate) fn table_bytes(&self) -> u64 {
        self.layers.iter().map(|l| l.byte_len()).sum()
    }

    #[cfg(test)]
    pub(crate) fn stats(&self) -> StreamStatsSnapshot {
        self.counters.snapshot()
    }

    pub(crate) fn bindings(&self) -> Vec<EngramLayerBinding> {
        self.contexts
            .iter()
            .map(|ctx| EngramLayerBinding {
                layer_idx: ctx.layer_idx,
                tables: (ctx as *const EngramLayerContext).cast(),
                shard_rows: ctx.shard_rows,
                head_width: ctx.layout.head_width() as i32,
                group_size: ctx.layout.group_size(),
                bits: ctx.layout.bits(),
                pack: match ctx.layout {
                    Layout::Q4G32Width160 => pack_rows::<80, 10>,
                    Layout::Q4G32Width128 => pack_rows::<64, 8>,
                    Layout::Q4G64Width128 => pack_rows::<64, 4>,
                },
                prefetch: prefetch_rows,
            })
            .collect()
    }

    fn advance_history(tokens: &[u32], history: [u32; 2]) -> [u32; 2] {
        match tokens {
            [token] => [history[1], *token],
            [.., previous, last] => [*previous, *last],
            [] => history,
        }
    }

    fn hash_token_slots(
        layer: &EngramLayerTable,
        hash: &Hash,
        tokens: &[u32],
        eos: u32,
        initial: [u32; 2],
    ) -> Vec<(usize, usize)> {
        let mut slots = Vec::with_capacity(tokens.len() * HEADS);
        for (idx, &token) in tokens.iter().enumerate() {
            let previous = if idx == 0 {
                initial[1]
            } else {
                tokens[idx - 1]
            };
            let older = if idx < 2 {
                initial[idx]
            } else {
                tokens[idx - 2]
            };
            for index in hash.indices(token, previous, older, eos) {
                slots.push((index / layer.rows, index % layer.rows));
            }
        }
        slots
    }

    fn pack_sync<const W: usize, const G: usize>(
        &self,
        layer: &EngramLayerTable,
        hash: &Hash,
        tokens: &[u32],
        eos: u32,
        history: &mut [u32; 2],
        weight: &mut [MaybeUninit<u8>],
        scales: &mut [MaybeUninit<u8>],
        biases: &mut [MaybeUninit<u8>],
    ) -> io::Result<()> {
        let cache = self.cache.activate();
        let initial = *history;
        let row_total = W + G + G;
        let slot_count = tokens.len() * HEADS;
        debug_assert_eq!(weight.len(), slot_count * W);
        debug_assert_eq!(scales.len(), slot_count * G);
        debug_assert_eq!(biases.len(), slot_count * G);

        let mut misses: Vec<(usize, usize, usize)> = Vec::new();
        let mut unique_map: HashMap<u64, usize> = HashMap::new();
        let mut unique_rows: Vec<(usize, usize, u64)> = Vec::new();

        let probe_token = |tok_idx: usize,
                           w_tok: &mut [MaybeUninit<u8>],
                           s_tok: &mut [MaybeUninit<u8>],
                           b_tok: &mut [MaybeUninit<u8>]| {
            let previous = if tok_idx == 0 {
                initial[1]
            } else {
                tokens[tok_idx - 1]
            };
            let older = if tok_idx < 2 {
                initial[tok_idx]
            } else {
                tokens[tok_idx - 2]
            };
            let mut local_misses = Vec::new();
            let mut row_buf = [0u8; 100];
            for (head_idx, index) in hash.indices(tokens[tok_idx], previous, older, eos).enumerate() {
                let shard = index / layer.rows;
                let row = index % layer.rows;
                let key = layer.row_key(shard, row);
                if let Some(c) = cache {
                    let dst = &mut row_buf[..c.row_bytes];
                    if c.get(key, dst) {
                        self.counters.cache_hits.fetch_add(1, Ordering::Relaxed);
                        let w_dst = &mut w_tok[head_idx * W..(head_idx + 1) * W];
                        let s_dst = &mut s_tok[head_idx * G..(head_idx + 1) * G];
                        let b_dst = &mut b_tok[head_idx * G..(head_idx + 1) * G];
                        copy_to_uninit(&dst[..W], w_dst);
                        copy_to_uninit(&dst[W..W + G], s_dst);
                        copy_to_uninit(&dst[W + G..W + G + G], b_dst);
                        continue;
                    }
                    self.counters.cache_misses.fetch_add(1, Ordering::Relaxed);
                }
                local_misses.push((tok_idx * HEADS + head_idx, shard, row));
            }
            local_misses
        };

        if tokens.len() >= PARALLEL_TOKENS {
            let per_tok: Vec<Vec<(usize, usize, usize)>> = weight
                .par_chunks_exact_mut(HEADS * W)
                .zip(scales.par_chunks_exact_mut(HEADS * G))
                .zip(biases.par_chunks_exact_mut(HEADS * G))
                .with_min_len(8)
                .enumerate()
                .map(|(idx, ((w_t, s_t), b_t))| probe_token(idx, w_t, s_t, b_t))
                .collect();
            for list in per_tok {
                for (slot_idx, shard, row) in list {
                    let key = layer.row_key(shard, row);
                    let uid = *unique_map.entry(key).or_insert_with(|| {
                        let id = unique_rows.len();
                        unique_rows.push((shard, row, key));
                        id
                    });
                    misses.push((slot_idx, uid, shard));
                }
            }
        } else {
            for (idx, ((w_t, s_t), b_t)) in weight
                .chunks_exact_mut(HEADS * W)
                .zip(scales.chunks_exact_mut(HEADS * G))
                .zip(biases.chunks_exact_mut(HEADS * G))
                .enumerate()
            {
                for (slot_idx, shard, row) in probe_token(idx, w_t, s_t, b_t) {
                    let key = layer.row_key(shard, row);
                    let uid = *unique_map.entry(key).or_insert_with(|| {
                        let id = unique_rows.len();
                        unique_rows.push((shard, row, key));
                        id
                    });
                    misses.push((slot_idx, uid, shard));
                }
            }
        }

        if !unique_rows.is_empty() {
            let mut staging = vec![0u8; unique_rows.len() * row_total];
            let mut pieces = Vec::with_capacity(unique_rows.len() * 3);
            for (uid, &(shard, row, _)) in unique_rows.iter().enumerate() {
                let [w_t, s_t, b_t] = &layer.shards[shard];
                let base = uid * row_total;
                pieces.push(ReadPiece {
                    file_id: w_t.file.id(),
                    file: &w_t.file,
                    byte_start: w_t.row_offset(row),
                    byte_len: W,
                    dst_offset: base,
                });
                pieces.push(ReadPiece {
                    file_id: s_t.file.id(),
                    file: &s_t.file,
                    byte_start: s_t.row_offset(row),
                    byte_len: G,
                    dst_offset: base + W,
                });
                pieces.push(ReadPiece {
                    file_id: b_t.file.id(),
                    file: &b_t.file,
                    byte_start: b_t.row_offset(row),
                    byte_len: G,
                    dst_offset: base + W + G,
                });
            }
            execute_coalesced_reads(&mut pieces, &mut staging, &self.counters)?;

            if let Some(c) = cache {
                let mut cache_buf = [0u8; 100];
                for (uid, &(_, _, key)) in unique_rows.iter().enumerate() {
                    let row_slice = &staging[uid * row_total..(uid + 1) * row_total];
                    let evicted = if c.row_bytes == row_total {
                        c.put(key, row_slice)
                    } else {
                        cache_buf[..row_total].copy_from_slice(row_slice);
                        c.put(key, &cache_buf[..c.row_bytes])
                    };
                    if evicted {
                        self.counters.cache_evictions.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }

            let w_shared = SharedBuf {
                ptr: weight.as_mut_ptr().cast(),
                len: weight.len(),
            };
            let s_shared = SharedBuf {
                ptr: scales.as_mut_ptr().cast(),
                len: scales.len(),
            };
            let b_shared = SharedBuf {
                ptr: biases.as_mut_ptr().cast(),
                len: biases.len(),
            };
            let scatter = |&(slot_idx, uid, _): &(usize, usize, usize)| {
                let src = &staging[uid * row_total..(uid + 1) * row_total];
                // SAFETY: Each miss entry owns a distinct slot_idx in the output arrays.
                unsafe {
                    w_shared.write_at(slot_idx * W, &src[..W]);
                    s_shared.write_at(slot_idx * G, &src[W..W + G]);
                    b_shared.write_at(slot_idx * G, &src[W + G..row_total]);
                }
            };
            if misses.len() >= 64 {
                misses.par_iter().for_each(scatter);
            } else {
                misses.iter().for_each(scatter);
            }
        }

        *history = Self::advance_history(tokens, initial);
        Ok(())
    }

    fn prefetch_async(
        &self,
        layer: Arc<EngramLayerTable>,
        hash: &Hash,
        tokens: &[u32],
        eos: u32,
        history: [u32; 2],
    ) {
        if tokens.is_empty() || tokens.len() > MAX_PREFETCH_TOKENS {
            return;
        }
        let cache = self.cache.activate();
        let slots = Self::hash_token_slots(&layer, hash, tokens, eos, history);
        if let Some(c) = cache
            && slots
                .iter()
                .all(|&(shard, row)| c.contains(layer.row_key(shard, row)))
        {
            return;
        }
        let key = PrefetchKey::new(layer.layer_idx, eos, history, tokens);
        {
            let guard = self.inflight.lock().unwrap();
            if guard.iter().any(|(k, _)| *k == key) {
                return;
            }
        }
        let slot = Arc::new(PrefetchSlot::new());
        {
            let mut guard = self.inflight.lock().unwrap();
            if guard.len() >= MAX_INFLIGHT_PREFETCHES {
                guard.pop_front();
            }
            guard.push_back((key, slot.clone()));
        }
        self.counters
            .prefetches_launched
            .fetch_add(1, Ordering::Relaxed);
        let [w_bytes, s_bytes, b_bytes] = layer.layout.row_bytes();
        let total_row_bytes = w_bytes + s_bytes + b_bytes;
        let cache_ptr: *const LazyHotCache = &self.cache;
        let counters_ptr: *const StreamCounters = &self.counters;
        // SAFETY: PrefetchSlot completion is awaited inside pack() or dropped with engine,
        // wait: we must ensure the worker holds Arc<...> or doesn't outlive EngramStreamEngine!
        // Wait: to make lifetime 100% sound even if a speculative prefetch isn't consumed before
        // TextModel::drop, pass owned clones of Arc<EngramLayerTable> and only touch cache/counters
        // through Arc, or drain/complete inflight on Drop! Let's pass Arc clones or wait in Drop.
        let _ = (cache_ptr, counters_ptr);
        let next_history = Self::advance_history(tokens, history);
        let slot_count = slots.len();
        let engine_addr = self as *const EngramStreamEngine as usize;
        PrefetchPool::global().spawn(move || {
            let mut weight = vec![0u8; slot_count * w_bytes];
            let mut scales = vec![0u8; slot_count * s_bytes];
            let mut biases = vec![0u8; slot_count * b_bytes];
            // SAFETY: EngramStreamEngine::drop waits for every inflight PrefetchSlot before
            // tearing down engine memory, so engine_addr stays valid for this job.
            let engine = unsafe { &*(engine_addr as *const EngramStreamEngine) };
            let cache = engine.cache.activate();
            let mut misses = Vec::new();
            let mut unique_map = HashMap::new();
            let mut unique_rows = Vec::new();
            let mut row_buf = [0u8; 100];
            for (slot_idx, &(shard, row)) in slots.iter().enumerate() {
                let key = layer.row_key(shard, row);
                if let Some(c) = cache {
                    let dst = &mut row_buf[..c.row_bytes];
                    if c.get(key, dst) {
                        engine.counters.cache_hits.fetch_add(1, Ordering::Relaxed);
                        weight[slot_idx * w_bytes..(slot_idx + 1) * w_bytes]
                            .copy_from_slice(&dst[..w_bytes]);
                        scales[slot_idx * s_bytes..(slot_idx + 1) * s_bytes]
                            .copy_from_slice(&dst[w_bytes..w_bytes + s_bytes]);
                        biases[slot_idx * b_bytes..(slot_idx + 1) * b_bytes]
                            .copy_from_slice(&dst[w_bytes + s_bytes..total_row_bytes]);
                        continue;
                    }
                    engine.counters.cache_misses.fetch_add(1, Ordering::Relaxed);
                }
                let uid = *unique_map.entry(key).or_insert_with(|| {
                    let id = unique_rows.len();
                    unique_rows.push((shard, row, key));
                    id
                });
                misses.push((slot_idx, uid));
            }
            if !unique_rows.is_empty() {
                let mut staging = vec![0u8; unique_rows.len() * total_row_bytes];
                let mut pieces = Vec::with_capacity(unique_rows.len() * 3);
                for (uid, &(shard, row, _)) in unique_rows.iter().enumerate() {
                    let [wt, st, bt] = &layer.shards[shard];
                    let base = uid * total_row_bytes;
                    pieces.push(ReadPiece {
                        file_id: wt.file.id(),
                        file: &wt.file,
                        byte_start: wt.row_offset(row),
                        byte_len: w_bytes,
                        dst_offset: base,
                    });
                    pieces.push(ReadPiece {
                        file_id: st.file.id(),
                        file: &st.file,
                        byte_start: st.row_offset(row),
                        byte_len: s_bytes,
                        dst_offset: base + w_bytes,
                    });
                    pieces.push(ReadPiece {
                        file_id: bt.file.id(),
                        file: &bt.file,
                        byte_start: bt.row_offset(row),
                        byte_len: b_bytes,
                        dst_offset: base + w_bytes + s_bytes,
                    });
                }
                if let Err(err) = execute_coalesced_reads(&mut pieces, &mut staging, &engine.counters) {
                    slot.complete(Err(err));
                    return;
                }
                if let Some(c) = cache {
                    let mut cache_buf = [0u8; 100];
                    for (uid, &(_, _, key)) in unique_rows.iter().enumerate() {
                        let row_slice = &staging[uid * total_row_bytes..(uid + 1) * total_row_bytes];
                        let evicted = if c.row_bytes == total_row_bytes {
                            c.put(key, row_slice)
                        } else {
                            cache_buf[..total_row_bytes].copy_from_slice(row_slice);
                            c.put(key, &cache_buf[..c.row_bytes])
                        };
                        if evicted {
                            engine
                                .counters
                                .cache_evictions
                                .fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
                for (slot_idx, uid) in misses {
                    let src = &staging[uid * total_row_bytes..(uid + 1) * total_row_bytes];
                    weight[slot_idx * w_bytes..(slot_idx + 1) * w_bytes]
                        .copy_from_slice(&src[..w_bytes]);
                    scales[slot_idx * s_bytes..(slot_idx + 1) * s_bytes]
                        .copy_from_slice(&src[w_bytes..w_bytes + s_bytes]);
                    biases[slot_idx * b_bytes..(slot_idx + 1) * b_bytes]
                        .copy_from_slice(&src[w_bytes + s_bytes..total_row_bytes]);
                }
            }
            slot.complete(Ok(PrefetchResult {
                weight,
                scales,
                biases,
                next_history,
            }));
        });
    }

    fn take_prefetched(&self, key: &PrefetchKey) -> Option<Arc<PrefetchSlot>> {
        let mut guard = self.inflight.lock().unwrap();
        let pos = guard.iter().position(|(k, _)| k == key)?;
        guard.remove(pos).map(|(_, slot)| slot)
    }

    fn pack_with_prefetch<const W: usize, const G: usize>(
        &self,
        layer: &EngramLayerTable,
        hash: &Hash,
        tokens: &[u32],
        eos: u32,
        history: &mut [u32; 2],
        weight: &mut [MaybeUninit<u8>],
        scales: &mut [MaybeUninit<u8>],
        biases: &mut [MaybeUninit<u8>],
    ) -> io::Result<()> {
        if tokens.len() <= MAX_PREFETCH_TOKENS {
            let key = PrefetchKey::new(layer.layer_idx, eos, *history, tokens);
            if let Some(slot) = self.take_prefetched(&key) {
                let res = slot.wait()?;
                self.counters.prefetches_hit.fetch_add(1, Ordering::Relaxed);
                copy_to_uninit(&res.weight, weight);
                copy_to_uninit(&res.scales, scales);
                copy_to_uninit(&res.biases, biases);
                *history = res.next_history;
                return Ok(());
            }
        }
        self.pack_sync::<W, G>(layer, hash, tokens, eos, history, weight, scales, biases)
    }
}

impl Drop for EngramStreamEngine {
    fn drop(&mut self) {
        let pending: Vec<_> = self.inflight.lock().unwrap().drain(..).collect();
        for (_, slot) in pending {
            let _ = slot.wait();
        }
    }
}

#[inline]
fn copy_to_uninit(src: &[u8], dst: &mut [MaybeUninit<u8>]) {
    debug_assert_eq!(src.len(), dst.len());
    // SAFETY: MaybeUninit<u8> has the same layout as u8 and dst is writable.
    unsafe {
        std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().cast::<u8>(), src.len());
    }
}

unsafe extern "C" fn pack_rows<const W: usize, const G: usize>(
    tables: *const c_void,
    hash: *const Hash,
    tokens: *const u32,
    count: usize,
    eos: u32,
    history: *mut u32,
    weight: *mut u8,
    scales: *mut u8,
    biases: *mut u8,
) -> bool {
    if tables.is_null()
        || hash.is_null()
        || history.is_null()
        || (count > 0
            && (tokens.is_null() || weight.is_null() || scales.is_null() || biases.is_null()))
    {
        return false;
    }
    catch_unwind(AssertUnwindSafe(|| -> bool {
        if count == 0 {
            return true;
        }
        // SAFETY: Caller keeps EngramLayerContext and buffers valid for this call.
        unsafe {
            let ctx = &*tables.cast::<EngramLayerContext>();
            let engine = &*ctx.engine;
            let layer = &engine.layers[ctx.layer_index_pos];
            let history = &mut *history.cast::<[u32; 2]>();
            engine
                .pack_with_prefetch::<W, G>(
                    layer,
                    &*hash,
                    std::slice::from_raw_parts(tokens, count),
                    eos,
                    history,
                    std::slice::from_raw_parts_mut(weight.cast(), count * HEADS * W),
                    std::slice::from_raw_parts_mut(scales.cast(), count * HEADS * G),
                    std::slice::from_raw_parts_mut(biases.cast(), count * HEADS * G),
                )
                .is_ok()
        }
    }))
    .unwrap_or(false)
}

unsafe extern "C" fn prefetch_rows(
    tables: *const c_void,
    hash: *const Hash,
    tokens: *const u32,
    count: usize,
    eos: u32,
    history: *const u32,
) {
    if tables.is_null() || hash.is_null() || history.is_null() || count == 0 || tokens.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
        let ctx = &*tables.cast::<EngramLayerContext>();
        let engine = &*ctx.engine;
        let layer = engine.layers[ctx.layer_index_pos].clone();
        let history = *history.cast::<[u32; 2]>();
        engine.prefetch_async(
            layer,
            &*hash,
            std::slice::from_raw_parts(tokens, count),
            eos,
            history,
        );
    }));
}

pub(crate) type GlmStreamLookup = unsafe extern "C" fn(
    tables: *const c_void,
    tokens: *const u32,
    count: usize,
    weight: *mut u8,
    scales: *mut u8,
    biases: *mut u8,
) -> bool;

const GLM_W_BYTES: usize = 4096;
const GLM_G_BYTES: usize = 128;
const GLM_ROW_BYTES: usize = GLM_W_BYTES + GLM_G_BYTES + GLM_G_BYTES;

pub(crate) struct GlmStreamEmbed {
    _files: Vec<Arc<NocacheFile>>,
    components: [TensorRange; 3],
    cache: LazyHotCache,
    counters: StreamCounters,
}

// SAFETY: Internal state uses LazyHotCache (OnceLock/Mutex) and Atomics.
unsafe impl Send for GlmStreamEmbed {}
unsafe impl Sync for GlmStreamEmbed {}

impl GlmStreamEmbed {
    pub(crate) fn new(
        files: FilePool,
        components: [TensorRange; 3],
        cache_bytes: usize,
    ) -> Box<Self> {
        Box::new(Self {
            _files: files.by_inode.into_values().collect(),
            components,
            cache: LazyHotCache::new(cache_bytes, GLM_ROW_BYTES),
            counters: StreamCounters::default(),
        })
    }

    pub(crate) fn activate(&self) {
        let _ = self.cache.activate();
    }

    #[cfg(test)]
    pub(crate) fn is_cache_allocated(&self) -> bool {
        self.cache.is_allocated()
    }

    #[cfg(test)]
    pub(crate) fn cache_allocated_bytes(&self) -> usize {
        self.cache.allocated_bytes()
    }

    pub(crate) fn table_bytes(&self) -> u64 {
        self.components.iter().map(TensorRange::byte_len).sum()
    }

    #[cfg(test)]
    pub(crate) fn stats(&self) -> StreamStatsSnapshot {
        self.counters.snapshot()
    }

    pub(crate) fn lookup_fn() -> GlmStreamLookup {
        glm_lookup_c
    }

    pub(crate) fn lookup(
        &self,
        tokens: &[u32],
        weight: &mut [MaybeUninit<u8>],
        scales: &mut [MaybeUninit<u8>],
        biases: &mut [MaybeUninit<u8>],
    ) -> io::Result<()> {
        if tokens.is_empty() {
            return Ok(());
        }
        let cache = self.cache.activate();
        let mut misses = Vec::new();
        let mut unique_map = HashMap::new();
        let mut unique_tokens = Vec::new();
        let mut row_buf = vec![0u8; GLM_ROW_BYTES];

        for (pos, &token) in tokens.iter().enumerate() {
            let row = token as usize;
            if row >= self.components[0].rows {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "GLM token ID exceeds streamed vocabulary",
                ));
            }
            if let Some(c) = cache {
                if c.get(row as u64, &mut row_buf) {
                    self.counters.cache_hits.fetch_add(1, Ordering::Relaxed);
                    copy_to_uninit(
                        &row_buf[..GLM_W_BYTES],
                        &mut weight[pos * GLM_W_BYTES..(pos + 1) * GLM_W_BYTES],
                    );
                    copy_to_uninit(
                        &row_buf[GLM_W_BYTES..GLM_W_BYTES + GLM_G_BYTES],
                        &mut scales[pos * GLM_G_BYTES..(pos + 1) * GLM_G_BYTES],
                    );
                    copy_to_uninit(
                        &row_buf[GLM_W_BYTES + GLM_G_BYTES..GLM_ROW_BYTES],
                        &mut biases[pos * GLM_G_BYTES..(pos + 1) * GLM_G_BYTES],
                    );
                    continue;
                }
                self.counters.cache_misses.fetch_add(1, Ordering::Relaxed);
            }
            let uid = *unique_map.entry(row).or_insert_with(|| {
                let id = unique_tokens.len();
                unique_tokens.push(row);
                id
            });
            misses.push((pos, uid));
        }

        if !unique_tokens.is_empty() {
            let mut staging = vec![0u8; unique_tokens.len() * GLM_ROW_BYTES];
            let mut pieces = Vec::with_capacity(unique_tokens.len() * 3);
            for (uid, &row) in unique_tokens.iter().enumerate() {
                let base = uid * GLM_ROW_BYTES;
                pieces.push(ReadPiece {
                    file_id: self.components[0].file.id(),
                    file: &self.components[0].file,
                    byte_start: self.components[0].row_offset(row),
                    byte_len: GLM_W_BYTES,
                    dst_offset: base,
                });
                pieces.push(ReadPiece {
                    file_id: self.components[1].file.id(),
                    file: &self.components[1].file,
                    byte_start: self.components[1].row_offset(row),
                    byte_len: GLM_G_BYTES,
                    dst_offset: base + GLM_W_BYTES,
                });
                pieces.push(ReadPiece {
                    file_id: self.components[2].file.id(),
                    file: &self.components[2].file,
                    byte_start: self.components[2].row_offset(row),
                    byte_len: GLM_G_BYTES,
                    dst_offset: base + GLM_W_BYTES + GLM_G_BYTES,
                });
            }
            execute_coalesced_reads(&mut pieces, &mut staging, &self.counters)?;

            if let Some(c) = cache {
                for (uid, &row) in unique_tokens.iter().enumerate() {
                    let src = &staging[uid * GLM_ROW_BYTES..(uid + 1) * GLM_ROW_BYTES];
                    if c.put(row as u64, src) {
                        self.counters.cache_evictions.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }

            let w_shared = SharedBuf {
                ptr: weight.as_mut_ptr().cast(),
                len: weight.len(),
            };
            let s_shared = SharedBuf {
                ptr: scales.as_mut_ptr().cast(),
                len: scales.len(),
            };
            let b_shared = SharedBuf {
                ptr: biases.as_mut_ptr().cast(),
                len: biases.len(),
            };
            let scatter = |&(pos, uid): &(usize, usize)| {
                let src = &staging[uid * GLM_ROW_BYTES..(uid + 1) * GLM_ROW_BYTES];
                // SAFETY: Each miss targets a distinct token position.
                unsafe {
                    w_shared.write_at(pos * GLM_W_BYTES, &src[..GLM_W_BYTES]);
                    s_shared.write_at(pos * GLM_G_BYTES, &src[GLM_W_BYTES..GLM_W_BYTES + GLM_G_BYTES]);
                    b_shared.write_at(
                        pos * GLM_G_BYTES,
                        &src[GLM_W_BYTES + GLM_G_BYTES..GLM_ROW_BYTES],
                    );
                }
            };
            if misses.len() >= 32 {
                misses.par_iter().for_each(scatter);
            } else {
                misses.iter().for_each(scatter);
            }
        }
        Ok(())
    }
}

unsafe extern "C" fn glm_lookup_c(
    tables: *const c_void,
    tokens: *const u32,
    count: usize,
    weight: *mut u8,
    scales: *mut u8,
    biases: *mut u8,
) -> bool {
    if tables.is_null()
        || (count > 0
            && (tokens.is_null() || weight.is_null() || scales.is_null() || biases.is_null()))
    {
        return false;
    }
    catch_unwind(AssertUnwindSafe(|| -> bool {
        if count == 0 {
            return true;
        }
        // SAFETY: Caller keeps GlmStreamEmbed and output MLX buffers valid for this call.
        unsafe {
            let embed = &*tables.cast::<GlmStreamEmbed>();
            embed
                .lookup(
                    std::slice::from_raw_parts(tokens, count),
                    std::slice::from_raw_parts_mut(weight.cast(), count * GLM_W_BYTES),
                    std::slice::from_raw_parts_mut(scales.cast(), count * GLM_G_BYTES),
                    std::slice::from_raw_parts_mut(biases.cast(), count * GLM_G_BYTES),
                )
                .is_ok()
        }
    }))
    .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_and_runtime_memory_policy_decisions() {
        let gib = |n: u64| n << 30;
        // Always and never ignore live limits.
        assert!(should_stream_at_load(
            StreamMode::Always,
            gib(10),
            gib(10),
            1,
            Some([gib(200), gib(200), 1, 0])
        ));
        assert!(!should_stream_at_load(
            StreamMode::Never,
            gib(80),
            gib(29),
            4,
            Some([gib(64), gib(10), 2, 0])
        ));

        // Auto checks needed = backbone + table + 24 GiB + (streams - 1) * 16 GiB.
        assert_eq!(safety_headroom_bytes(1), gib(24));
        assert_eq!(safety_headroom_bytes(2), gib(40));
        assert_eq!(safety_headroom_bytes(4), gib(72));

        // Qwen4 (18 GiB backbone + 12 GiB PLE + 24 GiB headroom = 54 GiB):
        // fits on 256 GiB idle host (200 GiB reclaimable), streams when co-located (40 GiB left).
        assert!(!should_stream_at_load(
            StreamMode::Auto,
            gib(18),
            gib(12),
            1,
            Some([gib(196), gib(200), 1, 0])
        ));
        assert!(should_stream_at_load(
            StreamMode::Auto,
            gib(18),
            gib(12),
            1,
            Some([gib(196), gib(40), 1, 0])
        ));
        // High XNU pressure triggers streaming regardless of reclaimable estimate.
        assert!(should_stream_at_load(
            StreamMode::Auto,
            gib(18),
            gib(12),
            1,
            Some([gib(196), gib(200), 2, 0])
        ));
        // 4-stream Flash-Next (42 + 29 + 72 = 143 GiB) streams if reclaimable drops to 120 GiB.
        assert!(should_stream_at_load(
            StreamMode::Auto,
            gib(42),
            gib(29),
            4,
            Some([gib(196), gib(120), 1, 0])
        ));

        // Runtime eviction watermark checks.
        assert!(!should_evict_at_runtime(
            StreamMode::Auto,
            gib(25),
            1,
            gib(20)
        ));
        assert!(should_evict_at_runtime(
            StreamMode::Auto,
            gib(19),
            1,
            gib(20)
        ));
        assert!(should_evict_at_runtime(
            StreamMode::Auto,
            gib(64),
            2,
            gib(20)
        ));
        assert!(!should_evict_at_runtime(
            StreamMode::Never,
            gib(1),
            4,
            gib(20)
        ));
    }

    #[test]
    fn env_parsing_handles_primary_and_legacy_overrides() {
        assert_eq!(StreamMode::parse(None, None), StreamMode::Auto);
        assert_eq!(
            StreamMode::parse(Some(OsStr::new("always")), Some(OsStr::new("0"))),
            StreamMode::Always
        );
        assert_eq!(
            StreamMode::parse(Some(OsStr::new("never")), Some(OsStr::new("1"))),
            StreamMode::Never
        );
        assert_eq!(
            StreamMode::parse(None, Some(OsStr::new("1"))),
            StreamMode::Always
        );
        assert_eq!(
            StreamMode::parse(None, Some(OsStr::new("0"))),
            StreamMode::Never
        );
        assert_eq!(parse_cache_limit_bytes(None, 256), 256 << 20);
        assert_eq!(parse_cache_limit_bytes(Some(OsStr::new("12")), 256), 12 << 20);
        assert_eq!(parse_cache_limit_bytes(Some(OsStr::new("0")), 256), 0);
        assert_eq!(parse_low_watermark_bytes(None), 20 * (1 << 30));
        assert_eq!(
            parse_low_watermark_bytes(Some(OsStr::new("1024"))),
            1024 << 20
        );
    }

    #[test]
    fn lazy_hot_cache_stays_zero_bytes_until_activated_and_bounds_evictions() {
        let lazy = LazyHotCache::new(4096, 80);
        assert!(!lazy.is_allocated());
        assert_eq!(lazy.allocated_bytes(), 0);

        let cache = lazy.activate().expect("cache allocates on activation");
        assert!(lazy.is_allocated());
        assert!(lazy.allocated_bytes() > 0 && lazy.allocated_bytes() <= 4096);

        let mut evictions = 0usize;
        for i in 0..512u64 {
            let row = [i as u8; 80];
            if cache.put(i, &row) {
                evictions += 1;
            }
        }
        assert!(evictions > 0);
        let mut out = [0u8; 80];
        let mut hits = 0usize;
        for i in 0..512u64 {
            if cache.get(i, &mut out) {
                assert_eq!(out, [i as u8; 80]);
                hits += 1;
            }
        }
        assert!(hits > 0 && hits < 512);
    }

    #[test]
    fn coalesced_pread_merges_adjacent_16k_pages_within_256k_bound() {
        use std::io::Write;
        let path = std::env::temp_dir().join(format!(
            "vesperforge-coalesce-{}.bin",
            std::process::id()
        ));
        let total_len = 512 * 1024;
        let payload: Vec<u8> = (0..total_len).map(|i| (i * 13 + 7) as u8).collect();
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&payload).unwrap();
        }
        let file = File::open(&path).unwrap();
        let mut pool = FilePool::default();
        let nocache = pool.open(file, total_len).unwrap();

        // Four reads across adjacent 16 KiB pages merge into one <= 256 KiB pread,
        // and a fifth read separated by > 16 KiB starts a second batch.
        let mut staging = vec![0u8; 5 * 64];
        let offsets = [100usize, 16_400, 32_900, 48_000, 128_000];
        let mut pieces: Vec<ReadPiece<'_>> = offsets
            .iter()
            .enumerate()
            .map(|(i, &off)| ReadPiece {
                file_id: nocache.id(),
                file: &nocache,
                byte_start: off,
                byte_len: 64,
                dst_offset: i * 64,
            })
            .collect();
        let counters = StreamCounters::default();
        execute_coalesced_reads(&mut pieces, &mut staging, &counters).unwrap();
        let snap = counters.snapshot();
        assert_eq!(snap.coalesced_batches, 2);
        assert_eq!(snap.nocache_pread_calls, 2);
        for (i, &off) in offsets.iter().enumerate() {
            assert_eq!(&staging[i * 64..(i + 1) * 64], &payload[off..off + 64]);
        }
        let _ = std::fs::remove_file(&path);
    }
}
