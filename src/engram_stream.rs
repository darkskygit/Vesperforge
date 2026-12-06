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
    path::{Path, PathBuf},
    sync::{
        Arc, Condvar, Mutex, OnceLock, RwLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

use rayon::prelude::*;

use crate::ple::{self, HEADS, Hash, Layout};

pub(crate) const PAGE_SIZE: usize = 16 * 1024;
pub(crate) const MAX_COALESCE_GAP: usize = 32 * 1024;
pub(crate) const MAX_COALESCED_READ: usize = 256 * 1024;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StreamableTableBytes {
    pub disk: u64,
    pub resident: u64,
}

impl StreamableTableBytes {
    pub(crate) const fn same(bytes: u64) -> Self {
        Self {
            disk: bytes,
            resident: bytes,
        }
    }
}
pub(crate) const DEFAULT_PLE_CACHE_MIB: usize = 256;
pub(crate) const DEFAULT_GLM_CACHE_MIB: usize = 64;
pub(crate) const DEFAULT_LOW_WATERMARK_MIB: u64 = 20 * 1024;
pub(crate) const BASE_SAFETY_HEADROOM_BYTES: u64 = 24 << 30;
pub(crate) const STREAM_SAFETY_STEP_BYTES: u64 = 16 << 30;
pub(crate) const PROBE_THROTTLE_NS: u64 = 50_000_000;

const PARALLEL_TOKENS: usize = 32;
thread_local! {
    static CACHE_ROW_SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}
const CACHE_WAYS: usize = 8;
const MAX_CACHE_SHARDS: usize = 128;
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
                "invalid streaming file length",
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
            let position = offset
                .checked_add(total)
                .and_then(|position| libc::off_t::try_from(position).ok())
                .ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "streaming offset overflows")
                })?;
            // SAFETY: buf[total..] is writable and valid for buf.len() - total bytes,
            // and pread is thread-safe without modifying the descriptor cursor.
            let rc = unsafe {
                libc::pread(
                    self.file.as_raw_fd(),
                    buf[total..].as_mut_ptr().cast(),
                    buf.len() - total,
                    position,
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
                    "streaming file length changed",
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

// Set VESPERFORGE_ENGRAM_COALESCE_GAP=0 for the contiguous-only stock control in A/B runs.
fn coalesce_gap_bytes() -> usize {
    std::env::var("VESPERFORGE_ENGRAM_COALESCE_GAP")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map_or(MAX_COALESCE_GAP, |gap| gap.min(MAX_COALESCED_READ))
}

fn execute_coalesced_reads(
    pieces: &mut [ReadPiece<'_>],
    staging: &mut [u8],
    counters: &StreamCounters,
) -> io::Result<()> {
    execute_coalesced_reads_with_gap(pieces, staging, counters, coalesce_gap_bytes())
}

fn execute_coalesced_reads_with_gap(
    pieces: &mut [ReadPiece<'_>],
    staging: &mut [u8],
    counters: &StreamCounters,
    max_gap: usize,
) -> io::Result<()> {
    if pieces.is_empty() {
        return Ok(());
    }
    pieces.sort_unstable_by_key(|p| (p.file_id, p.byte_start));

    let mut ios: Vec<CoalescedIo<'_>> = Vec::with_capacity(pieces.len());
    let mut i = 0;
    let max_gap = max_gap.min(MAX_COALESCED_READ);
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
            if p_start.saturating_sub(aligned_end) <= max_gap
                && merged_end - aligned_start <= MAX_COALESCED_READ
            {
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

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct RowKey {
    table_id: u32,
    row: u64,
}

impl RowKey {
    const EMPTY: Self = Self {
        table_id: u32::MAX,
        row: u64::MAX,
    };

    fn hash(self) -> u64 {
        mix64(self.row ^ u64::from(self.table_id).wrapping_mul(0x9e37_79b9_7f4a_7c15))
    }
}

struct CacheShard {
    sets: usize,
    row_bytes: usize,
    tags: Box<[RowKey]>,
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
            tags: vec![RowKey::EMPTY; slots].into_boxed_slice(),
            refs: vec![0; slots].into_boxed_slice(),
            hands: vec![0; sets].into_boxed_slice(),
            data: vec![0; slots * row_bytes].into_boxed_slice(),
        }
    }

    fn get(&mut self, set_idx: usize, key: RowKey, dst: &mut [u8]) -> bool {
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

    fn put(&mut self, set_idx: usize, key: RowKey, src: &[u8]) -> bool {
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
            if self.tags[slot] == RowKey::EMPTY {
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
    allocated_bytes: usize,
}

impl HotRowCache {
    fn new(max_bytes: usize, row_bytes: usize) -> Option<Self> {
        let set_cost = row_bytes
            .checked_add(std::mem::size_of::<RowKey>() + 1)?
            .checked_mul(CACHE_WAYS)?
            .checked_add(1)?;
        let overhead = std::mem::size_of::<Self>();
        let shard_cost = std::mem::size_of::<PaddedShard>();
        let available = max_bytes.checked_sub(overhead)?;
        let num_shards = (available / set_cost.checked_add(shard_cost)?).min(MAX_CACHE_SHARDS);
        if num_shards == 0 {
            return None;
        }
        let sets_per_shard = (available / num_shards - shard_cost) / set_cost;
        let shards = (0..num_shards)
            .map(|_| PaddedShard(Mutex::new(CacheShard::new(sets_per_shard, row_bytes))))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let allocated_bytes = overhead + num_shards * (shard_cost + sets_per_shard * set_cost);
        Some(Self {
            shards,
            row_bytes,
            allocated_bytes,
        })
    }

    fn get(&self, key: RowKey, dst: &mut [u8]) -> bool {
        debug_assert_eq!(dst.len(), self.row_bytes);
        let h = key.hash();
        let shard_idx = (h as usize) % self.shards.len();
        let mut shard = self.shards[shard_idx].0.lock().unwrap();
        let set_idx = ((h >> 24) as usize) % shard.sets;
        shard.get(set_idx, key, dst)
    }

    fn contains(&self, key: RowKey) -> bool {
        let h = key.hash();
        let shard_idx = (h as usize) % self.shards.len();
        let shard = self.shards[shard_idx].0.lock().unwrap();
        let set_idx = ((h >> 24) as usize) % shard.sets;
        let base = set_idx * CACHE_WAYS;
        (0..CACHE_WAYS).any(|way| shard.tags[base + way] == key)
    }

    fn put(&self, key: RowKey, src: &[u8]) -> bool {
        debug_assert_eq!(src.len(), self.row_bytes);
        let h = key.hash();
        let shard_idx = (h as usize) % self.shards.len();
        let mut shard = self.shards[shard_idx].0.lock().unwrap();
        let set_idx = ((h >> 24) as usize) % shard.sets;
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
            .map_or(0, |cache| cache.allocated_bytes)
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

struct PrefetchSlot<T = PrefetchResult> {
    done: Mutex<Option<io::Result<T>>>,
    cvar: Condvar,
}

impl<T> PrefetchSlot<T> {
    fn new() -> Self {
        Self {
            done: Mutex::new(None),
            cvar: Condvar::new(),
        }
    }

    fn complete(&self, res: io::Result<T>) {
        let mut guard = self.done.lock().unwrap();
        *guard = Some(res);
        self.cvar.notify_all();
    }

    fn wait(&self) -> io::Result<T> {
        let mut guard = self.done.lock().unwrap();
        while guard.is_none() {
            guard = self.cvar.wait(guard).unwrap();
        }
        guard.take().unwrap()
    }
}

/// A fixed-size part of each logical row, stored in a strided file range.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowExtent {
    pub path: PathBuf,
    pub base: u64,
    pub stride: u64,
    pub bytes: usize,
}

impl RowExtent {
    fn offset(&self, row: u64) -> Option<u64> {
        row.checked_mul(self.stride)?.checked_add(self.base)
    }
}

/// Extents appear in the order in which their bytes are returned to the caller.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowTableSpec {
    pub table_id: u32,
    pub rows: u64,
    pub extents: Vec<RowExtent>,
}

struct OpenRowTable {
    spec: RowTableSpec,
    files: Vec<Arc<NocacheFile>>,
    width: usize,
    request: Mutex<RowRequest>,
}

#[derive(Default)]
struct RowRequest {
    generation: Option<u64>,
    cancelled: Arc<AtomicBool>,
    pending: Option<RowPrefetch>,
}

impl RowRequest {
    fn select(&mut self, generation: u64) -> io::Result<Arc<AtomicBool>> {
        if self.generation.is_none_or(|current| current < generation) {
            self.cancelled.store(true, Ordering::Release);
            self.generation = Some(generation);
            self.cancelled = Arc::default();
            self.pending = None;
        }
        if self.generation != Some(generation) || self.cancelled.load(Ordering::Acquire) {
            return Err(stale_rows());
        }
        Ok(self.cancelled.clone())
    }
}

struct RowPrefetch {
    rows: Vec<u64>,
    slot: Option<Arc<PrefetchSlot<Vec<u8>>>>,
}

struct RowCache {
    width: usize,
    state: RwLock<RowCacheState>,
}

struct RowCacheState {
    limit: usize,
    cache: Option<HotRowCache>,
    initialized: bool,
}

impl RowCache {
    fn ensure_initialized(&self) {
        if !self.state.read().unwrap().initialized {
            let mut state = self.state.write().unwrap();
            if !state.initialized {
                state.cache = HotRowCache::new(state.limit, self.width);
                state.initialized = true;
            }
        }
    }
}

/// Reads logical rows directly from the checkpoint with a shared Clock cache.
pub struct RowTableReader {
    tables: HashMap<u32, Arc<OpenRowTable>>,
    cache: Arc<RowCache>,
    counters: Arc<StreamCounters>,
}

fn invalid_rows() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, "invalid row table or range")
}

fn stale_rows() -> io::Error {
    io::Error::new(io::ErrorKind::Interrupted, "row generation expired")
}

impl RowTableReader {
    pub const DEFAULT_CACHE_BYTES: u64 = 1 << 30;

    pub fn open(specs: &[RowTableSpec]) -> io::Result<Self> {
        Self::with_cache_budget(specs, Self::DEFAULT_CACHE_BYTES)
    }

    pub fn with_cache_budget(specs: &[RowTableSpec], bytes: u64) -> io::Result<Self> {
        Self::with_cache_budget_with_opener(specs, bytes, |path| File::open(path))
    }

    pub(crate) fn with_cache_budget_with_opener(
        specs: &[RowTableSpec],
        bytes: u64,
        mut open: impl FnMut(&Path) -> io::Result<File>,
    ) -> io::Result<Self> {
        let mut pool = FilePool::default();
        let mut tables = HashMap::new();
        let mut width = 0;
        for spec in specs {
            if spec.rows == 0 || spec.extents.is_empty() || tables.contains_key(&spec.table_id) {
                return Err(invalid_rows());
            }
            let mut row_bytes = 0usize;
            let mut files = Vec::with_capacity(spec.extents.len());
            for extent in &spec.extents {
                let file = open(&extent.path)?;
                let len = file.metadata()?.len();
                let end = extent
                    .offset(spec.rows - 1)
                    .and_then(|offset| offset.checked_add(extent.bytes as u64))
                    .ok_or_else(invalid_rows)?;
                if extent.bytes == 0
                    || extent.bytes as u64 > extent.stride
                    || extent.bytes > MAX_COALESCED_READ - PAGE_SIZE
                    || end > len
                    || len > libc::off_t::MAX as u64
                {
                    return Err(invalid_rows());
                }
                files.push(pool.open(file, usize::try_from(len).map_err(|_| invalid_rows())?)?);
                row_bytes = row_bytes
                    .checked_add(extent.bytes)
                    .ok_or_else(invalid_rows)?;
            }
            width = width.max(row_bytes);
            tables.insert(
                spec.table_id,
                Arc::new(OpenRowTable {
                    spec: spec.clone(),
                    files,
                    width: row_bytes,
                    request: Mutex::default(),
                }),
            );
        }
        Ok(Self {
            tables,
            cache: Arc::new(RowCache {
                width,
                state: RwLock::new(RowCacheState {
                    limit: usize::try_from(bytes).map_err(|_| invalid_rows())?,
                    cache: None,
                    initialized: false,
                }),
            }),
            counters: Arc::default(),
        })
    }

    pub fn cache_bytes(&self) -> u64 {
        self.cache
            .state
            .read()
            .unwrap()
            .cache
            .as_ref()
            .map_or(0, |cache| cache.allocated_bytes as u64)
    }

    /// Cache limit and allocated host bytes, read from the same cache state.
    pub(crate) fn cache_memory(&self) -> (u64, u64) {
        let state = self.cache.state.read().unwrap();
        let allocated = state.cache.as_ref().map_or(0, |cache| cache.allocated_bytes as u64);
        (state.limit as u64, allocated)
    }

    /// Release allocated cache storage and cap future allocations at the target.
    /// Returns the bytes released by this call.
    pub fn evict_to(&self, target_bytes: u64) -> u64 {
        let mut state = self.cache.state.write().unwrap();
        state.limit = state
            .limit
            .min(usize::try_from(target_bytes).unwrap_or(usize::MAX));
        let allocated = state
            .cache
            .as_ref()
            .map_or(0, |cache| cache.allocated_bytes);
        if allocated > state.limit {
            state.cache = None;
            state.initialized = false;
            return allocated as u64;
        }
        0
    }

    /// Number of underlying nocache reads, including coalesced reads.
    pub fn pread_calls(&self) -> u64 {
        self.counters.nocache_pread_calls.load(Ordering::Relaxed)
    }

    fn table_for_rows(&self, table_id: u32, rows: &[u64]) -> io::Result<&Arc<OpenRowTable>> {
        let table = self.tables.get(&table_id).ok_or_else(invalid_rows)?;
        if rows.len().checked_mul(table.width).is_none()
            || rows.iter().any(|&row| row >= table.spec.rows)
        {
            return Err(invalid_rows());
        }
        Ok(table)
    }

    /// Record the next chunk's rows without launching I/O.
    pub fn prefetch_deferred(
        &self,
        table_id: u32,
        generation: u64,
        rows: &[u64],
    ) -> io::Result<()> {
        let table = self.table_for_rows(table_id, rows)?;
        let mut request = table.request.lock().unwrap();
        request.select(generation)?;
        if let Some(pending) = &request.pending {
            if pending.rows != rows {
                return Err(invalid_rows());
            }
        } else {
            request.pending = Some(RowPrefetch {
                rows: rows.to_vec(),
                slot: None,
            });
        }
        Ok(())
    }

    /// Launch a deferred prefetch when the current chunk has consumed its second table.
    pub fn start_deferred(&self, table_id: u32, generation: u64) -> io::Result<()> {
        let table = self.tables.get(&table_id).ok_or_else(invalid_rows)?;
        let mut request = table.request.lock().unwrap();
        if request.generation != Some(generation) {
            return Err(stale_rows());
        }
        let cancelled = request.select(generation)?;
        let Some(pending) = &mut request.pending else {
            return Ok(());
        };
        if pending.slot.is_none() {
            let slot = Arc::new(PrefetchSlot::new());
            pending.slot = Some(slot.clone());
            let rows = pending.rows.clone();
            let (table, cache, counters) =
                (table.clone(), self.cache.clone(), self.counters.clone());
            PrefetchPool::global().spawn(move || {
                let result = read_table_rows(&table, &cache, &counters, &rows, &cancelled);
                slot.complete(result);
            });
        }
        Ok(())
    }

    pub fn prefetch(&self, table_id: u32, generation: u64, rows: &[u64]) -> io::Result<()> {
        self.prefetch_deferred(table_id, generation, rows)?;
        self.start_deferred(table_id, generation)
    }

    /// Cancel all requests for the table through the supplied generation.
    pub fn cancel(&self, table_id: u32, generation: u64) {
        if let Some(table) = self.tables.get(&table_id) {
            let mut request = table.request.lock().unwrap();
            if request
                .generation
                .is_none_or(|current| current <= generation)
            {
                request.cancelled.store(true, Ordering::Release);
                request.generation = Some(generation);
                request.pending = None;
            }
        }
    }

    /// Return concatenated rows in the original order, including duplicates.
    pub fn fetch_rows_ordered(
        &self,
        table_id: u32,
        generation: u64,
        rows: &[u64],
    ) -> io::Result<Vec<u8>> {
        let table = self.table_for_rows(table_id, rows)?;
        let (cancelled, slot) = {
            let mut request = table.request.lock().unwrap();
            let cancelled = request.select(generation)?;
            let slot = request
                .pending
                .take()
                .and_then(|pending| (pending.rows == rows).then_some(pending.slot).flatten());
            (cancelled, slot)
        };
        let result = match slot {
            Some(slot) => slot.wait(),
            None => read_table_rows(table, &self.cache, &self.counters, rows, &cancelled),
        };
        if cancelled.load(Ordering::Acquire) {
            return Err(stale_rows());
        }
        result
    }
}

impl Drop for RowTableReader {
    fn drop(&mut self) {
        for table in self.tables.values() {
            table
                .request
                .lock()
                .unwrap()
                .cancelled
                .store(true, Ordering::Release);
        }
    }
}

fn read_table_rows(
    table: &OpenRowTable,
    cache: &RowCache,
    counters: &StreamCounters,
    rows: &[u64],
    cancelled: &AtomicBool,
) -> io::Result<Vec<u8>> {
    if cancelled.load(Ordering::Acquire) {
        return Err(stale_rows());
    }
    if rows.is_empty() {
        return Ok(Vec::new());
    }
    let mut indices = HashMap::new();
    let mut unique = Vec::new();
    let scatter: Vec<_> = rows
        .iter()
        .map(|&row| {
            *indices.entry(row).or_insert_with(|| {
                let index = unique.len();
                unique.push(row);
                index
            })
        })
        .collect();

    cache.ensure_initialized();
    let mut staging = vec![0; unique.len() * table.width];
    let mut scratch = vec![0; cache.width];
    let mut pieces = Vec::new();
    let mut misses = Vec::new();
    let key = |row| RowKey {
        table_id: table.spec.table_id,
        row,
    };
    {
        let guard = cache.state.read().unwrap();
        for (index, &row) in unique.iter().enumerate() {
            let start = index * table.width;
            if guard
                .cache
                .as_ref()
                .is_some_and(|cache| cache.get(key(row), &mut scratch))
            {
                staging[start..start + table.width].copy_from_slice(&scratch[..table.width]);
                continue;
            }
            misses.push((index, row));
            let mut dst_offset = start;
            for (extent, file) in table.spec.extents.iter().zip(&table.files) {
                let byte_start = extent
                    .offset(row)
                    .and_then(|offset| usize::try_from(offset).ok())
                    .ok_or_else(invalid_rows)?;
                pieces.push(ReadPiece {
                    file_id: file.id(),
                    file,
                    byte_start,
                    byte_len: extent.bytes,
                    dst_offset,
                });
                dst_offset += extent.bytes;
            }
        }
    }
    if cancelled.load(Ordering::Acquire) {
        return Err(stale_rows());
    }
    execute_coalesced_reads_with_gap(&mut pieces, &mut staging, counters, MAX_COALESCE_GAP)?;
    if cancelled.load(Ordering::Acquire) {
        return Err(stale_rows());
    }
    if let Some(cache) = &cache.state.read().unwrap().cache {
        for (index, row) in misses {
            let start = index * table.width;
            scratch[..table.width].copy_from_slice(&staging[start..start + table.width]);
            cache.put(key(row), &scratch);
        }
    }
    let mut ordered = Vec::with_capacity(rows.len() * table.width);
    for index in scatter {
        let start = index * table.width;
        ordered.extend_from_slice(&staging[start..start + table.width]);
    }
    Ok(ordered)
}

struct EngramLayerTable {
    layer_idx: usize,
    layout: Layout,
    rows: usize,
    ranges: Box<[TensorRange]>,
}

impl EngramLayerTable {
    fn row_key(&self, shard: usize, row: usize) -> RowKey {
        RowKey {
            table_id: (self.layer_idx * ple::SHARDS + shard) as u32,
            row: row as u64,
        }
    }

    fn byte_len(&self) -> u64 {
        self.ranges.iter().map(TensorRange::byte_len).sum()
    }

    fn read_pieces<'a>(&'a self, unique_rows: &[(usize, usize, RowKey)]) -> Vec<ReadPiece<'a>> {
        let components = if self.layout.gguf_encoding().is_some() {
            1
        } else {
            3
        };
        let row_bytes = self.layout.total_row_bytes();
        let mut pieces = Vec::with_capacity(unique_rows.len() * components);
        for (uid, &(shard, row, _)) in unique_rows.iter().enumerate() {
            let mut dst_offset = uid * row_bytes;
            for range in &self.ranges[shard * components..(shard + 1) * components] {
                pieces.push(ReadPiece {
                    file_id: range.file.id(),
                    file: &range.file,
                    byte_start: range.row_offset(row),
                    byte_len: range.row_bytes,
                    dst_offset,
                });
                dst_offset += range.row_bytes;
            }
        }
        pieces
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
    pub(crate) gguf_encoding: Option<crate::gguf::Encoding>,
    pub(crate) pack: ple::PackRows,
    pub(crate) prefetch: ple::PrefetchRows,
}

pub(crate) struct EngramStreamEngine {
    _files: Vec<Arc<NocacheFile>>,
    layers: Vec<Arc<EngramLayerTable>>,
    contexts: Vec<EngramLayerContext>,
    cache: Arc<LazyHotCache>,
    inflight: Mutex<VecDeque<(PrefetchKey, Arc<PrefetchSlot>)>>,
    counters: Arc<StreamCounters>,
}

pub(crate) struct EngramStreamBuilder {
    files: FilePool,
    layers: Vec<(usize, Layout, usize, Box<[TensorRange]>)>,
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
        ranges: Box<[TensorRange]>,
    ) {
        self.layers.push((layer_idx, layout, rows, ranges));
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
            .map(|(layer_idx, layout, rows, ranges)| {
                Arc::new(EngramLayerTable {
                    layer_idx,
                    layout,
                    rows,
                    ranges,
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
            cache: Arc::new(LazyHotCache::new(self.cache_bytes, max_row_bytes)),
            inflight: Mutex::new(VecDeque::with_capacity(MAX_INFLIGHT_PREFETCHES)),
            counters: Arc::default(),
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
                gguf_encoding: ctx.layout.gguf_encoding(),
                pack: pack_rows,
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

    fn pack_sync(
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
        let [w_bytes, s_bytes, b_bytes] = layer.layout.row_bytes();
        let row_total = w_bytes + s_bytes + b_bytes;
        let outputs = [weight, scales, biases].map(|buf| SharedBuf {
            ptr: buf.as_mut_ptr().cast(),
            len: buf.len(),
        });
        let scatter = |slot: usize, row: &[u8]| {
            // SAFETY: Each caller writes a distinct slot and the output slices are disjoint.
            unsafe {
                outputs[0].write_at(slot * w_bytes, &row[..w_bytes]);
                if s_bytes != 0 {
                    outputs[1].write_at(slot * s_bytes, &row[w_bytes..w_bytes + s_bytes]);
                    outputs[2].write_at(slot * b_bytes, &row[w_bytes + s_bytes..row_total]);
                }
            }
        };
        let probe = |(slot, index): (usize, usize)| {
            let shard = index / layer.rows;
            let row = index % layer.rows;
            let key = layer.row_key(shard, row);
            if let Some(cache) = cache {
                let hit = CACHE_ROW_SCRATCH.with(|scratch| {
                    let mut scratch = scratch.borrow_mut();
                    scratch.resize(cache.row_bytes, 0);
                    if cache.get(key, &mut scratch) {
                        scatter(slot, &scratch);
                        true
                    } else {
                        false
                    }
                });
                if hit {
                    self.counters.cache_hits.fetch_add(1, Ordering::Relaxed);
                    return None;
                }
                self.counters.cache_misses.fetch_add(1, Ordering::Relaxed);
            }
            Some((slot, shard, row, key))
        };
        let token_indices = |(idx, &token): (usize, &u32)| {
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
            hash.indices(token, previous, older, eos)
                .enumerate()
                .map(move |(head, index)| (idx * HEADS + head, index))
        };
        let misses: Vec<_> = if tokens.len() >= PARALLEL_TOKENS {
            tokens
                .par_iter()
                .with_min_len(8)
                .enumerate()
                .flat_map_iter(token_indices)
                .filter_map(probe)
                .collect()
        } else {
            tokens
                .iter()
                .enumerate()
                .flat_map(token_indices)
                .filter_map(probe)
                .collect()
        };

        if !misses.is_empty() {
            let mut unique_map = HashMap::new();
            let mut unique_rows = Vec::new();
            let misses: Vec<_> = misses
                .into_iter()
                .map(|(slot, shard, row, key)| {
                    let uid = *unique_map.entry(key).or_insert_with(|| {
                        let id = unique_rows.len();
                        unique_rows.push((shard, row, key));
                        id
                    });
                    (slot, uid)
                })
                .collect();
            let mut staging = vec![0u8; unique_rows.len() * row_total];
            execute_coalesced_reads(
                &mut layer.read_pieces(&unique_rows),
                &mut staging,
                &self.counters,
            )?;

            if let Some(cache) = cache {
                let mut buf = vec![0; cache.row_bytes];
                for (uid, &(_, _, key)) in unique_rows.iter().enumerate() {
                    let row = &staging[uid * row_total..(uid + 1) * row_total];
                    let evicted = if cache.row_bytes == row_total {
                        cache.put(key, row)
                    } else {
                        buf[..row_total].copy_from_slice(row);
                        cache.put(key, &buf[..cache.row_bytes])
                    };
                    if evicted {
                        self.counters
                            .cache_evictions
                            .fetch_add(1, Ordering::Relaxed);
                    }
                }
            }

            let scatter_miss = |&(slot, uid): &(usize, usize)| {
                scatter(slot, &staging[uid * row_total..(uid + 1) * row_total]);
            };
            if misses.len() >= 64 {
                misses.par_iter().for_each(scatter_miss);
            } else {
                misses.iter().for_each(scatter_miss);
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
        let slot = Arc::new(PrefetchSlot::new());
        {
            let mut guard = self.inflight.lock().unwrap();
            if guard.iter().any(|(k, _)| *k == key) {
                return;
            }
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
        let cache = Arc::clone(&self.cache);
        let counters = Arc::clone(&self.counters);
        let next_history = Self::advance_history(tokens, history);
        let slot_count = slots.len();
        PrefetchPool::global().spawn(move || {
            let mut weight = vec![0u8; slot_count * w_bytes];
            let mut scales = vec![0u8; slot_count * s_bytes];
            let mut biases = vec![0u8; slot_count * b_bytes];
            let cache = cache.activate();
            let mut misses = Vec::new();
            let mut unique_map = HashMap::new();
            let mut unique_rows = Vec::new();
            let mut row_buf = vec![0u8; cache.map_or(0, |cache| cache.row_bytes)];
            for (slot_idx, &(shard, row)) in slots.iter().enumerate() {
                let key = layer.row_key(shard, row);
                if let Some(c) = cache {
                    let dst = &mut row_buf[..c.row_bytes];
                    if c.get(key, dst) {
                        counters.cache_hits.fetch_add(1, Ordering::Relaxed);
                        weight[slot_idx * w_bytes..(slot_idx + 1) * w_bytes]
                            .copy_from_slice(&dst[..w_bytes]);
                        scales[slot_idx * s_bytes..(slot_idx + 1) * s_bytes]
                            .copy_from_slice(&dst[w_bytes..w_bytes + s_bytes]);
                        biases[slot_idx * b_bytes..(slot_idx + 1) * b_bytes]
                            .copy_from_slice(&dst[w_bytes + s_bytes..total_row_bytes]);
                        continue;
                    }
                    counters.cache_misses.fetch_add(1, Ordering::Relaxed);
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
                let mut pieces = layer.read_pieces(&unique_rows);
                if let Err(err) = execute_coalesced_reads(&mut pieces, &mut staging, &counters) {
                    slot.complete(Err(err));
                    return;
                }
                if let Some(c) = cache {
                    let mut cache_buf = vec![0u8; c.row_bytes];
                    for (uid, &(_, _, key)) in unique_rows.iter().enumerate() {
                        let row_slice =
                            &staging[uid * total_row_bytes..(uid + 1) * total_row_bytes];
                        let evicted = if c.row_bytes == total_row_bytes {
                            c.put(key, row_slice)
                        } else {
                            cache_buf[..total_row_bytes].copy_from_slice(row_slice);
                            c.put(key, &cache_buf[..c.row_bytes])
                        };
                        if evicted {
                            counters.cache_evictions.fetch_add(1, Ordering::Relaxed);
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

    fn pack_with_prefetch(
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
        self.pack_sync(layer, hash, tokens, eos, history, weight, scales, biases)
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

unsafe extern "C" fn pack_rows(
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
        || (count > 0 && (tokens.is_null() || weight.is_null()))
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
            let [w_bytes, s_bytes, b_bytes] = layer.layout.row_bytes();
            if s_bytes != 0 && (scales.is_null() || biases.is_null()) {
                return false;
            }
            let output = |ptr: *mut u8, bytes| {
                if bytes == 0 {
                    &mut []
                } else {
                    std::slice::from_raw_parts_mut(ptr.cast(), count * HEADS * bytes)
                }
            };
            engine
                .pack_with_prefetch(
                    layer,
                    &*hash,
                    std::slice::from_raw_parts(tokens, count),
                    eos,
                    history,
                    output(weight, w_bytes),
                    output(scales, s_bytes),
                    output(biases, b_bytes),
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
                if c.get(
                    RowKey {
                        table_id: 0,
                        row: row as u64,
                    },
                    &mut row_buf,
                ) {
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
                    if c.put(
                        RowKey {
                            table_id: 0,
                            row: row as u64,
                        },
                        src,
                    ) {
                        self.counters
                            .cache_evictions
                            .fetch_add(1, Ordering::Relaxed);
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
                    s_shared.write_at(
                        pos * GLM_G_BYTES,
                        &src[GLM_W_BYTES..GLM_W_BYTES + GLM_G_BYTES],
                    );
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
    fn flash_next_four_lane_load_keeps_72_gib_of_reclaimable_headroom() {
        let gib = |n: u64| n << 30;
        for (reclaimable, stream) in [(gib(143) - 1, true), (gib(143), false)] {
            assert_eq!(should_stream_at_load(
                StreamMode::Auto, gib(42), gib(29), 4, Some([gib(196), reclaimable, 1, 0]),
            ), stream);
        }
    }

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
            if cache.put(
                RowKey {
                    table_id: 0,
                    row: i,
                },
                &row,
            ) {
                evictions += 1;
            }
        }
        assert!(evictions > 0);
        let mut out = [0u8; 80];
        let mut hits = 0usize;
        for i in 0..512u64 {
            if cache.get(
                RowKey {
                    table_id: 0,
                    row: i,
                },
                &mut out,
            ) {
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

        // Table-driven check independent of process env:
        // - gap=0 (stock contiguous control): only the first pair is adjacent -> 8 batches/preads.
        // - gap=32 KiB (default): <=32 KiB gaps merge within 256 KiB span, 48 KiB gap splits batch 2,
        //   span 272 KiB > 256 KiB splits batch 3 -> 3 batches/preads.
        let offsets = [
            100usize,        // [0, 16K)
            16_400,          // [16K, 32K) gap 0
            65_600,          // [64K, 80K) gap 32K -> merges into batch 1
            131_100,         // [128K, 144K) gap 48K -> starts batch 2
            180_300,         // [176K, 192K) gap 32K -> merges into batch 2
            229_500,         // [224K, 240K) gap 32K -> merges into batch 2
            278_700,         // [272K, 288K) gap 32K -> merges into batch 2
            327_900,         // [320K, 336K) gap 32K -> merges into batch 2 (span 208K)
            393_300,         // [384K, 400K) span 272K > 256K -> starts batch 3
        ];
        // Table-driven check independent of process env:
        // - gap=0 (stock contiguous control): only the first pair is adjacent -> 8 batches/preads.
        // - gap=32 KiB (default): <=32 KiB gaps merge within 256 KiB span, 48 KiB gap splits batch 2,
        //   span 272 KiB > 256 KiB splits batch 3 -> 3 batches/preads.
        for (max_gap, expected_calls) in [(0usize, 8u64), (MAX_COALESCE_GAP, 3u64)] {
            let mut staging = vec![0u8; 9 * 64];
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
            execute_coalesced_reads_with_gap(&mut pieces, &mut staging, &counters, max_gap).unwrap();
            let snap = counters.snapshot();
            assert_eq!(snap.coalesced_batches, expected_calls, "max_gap={max_gap}");
            assert_eq!(snap.nocache_pread_calls, expected_calls, "max_gap={max_gap}");
            for (i, &off) in offsets.iter().enumerate() {
                assert_eq!(&staging[i * 64..(i + 1) * 64], &payload[off..off + 64]);
            }
        }
        let _ = std::fs::remove_file(&path);
    }
}
