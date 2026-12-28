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
    panic::{AssertUnwindSafe, RefUnwindSafe, catch_unwind},
    path::{Path, PathBuf},
    sync::{
        Arc, Condvar, Mutex, MutexGuard, OnceLock, RwLock,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
};

use rayon::prelude::*;

use crate::{
    deepseek41_loader::{FileIdentity, PinnedShard, RegionDigest},
    ple::{self, HEADS, Hash, Layout},
};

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
pub(crate) const PROBE_THROTTLE_NS: u64 = 50_000_000;

const PARALLEL_TOKENS: usize = 32;
thread_local! {
    static CACHE_ROW_SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}
const CACHE_WAYS: usize = 8;
const MAX_CACHE_SHARDS: usize = 128;
const PREFETCH_THREADS: usize = 4;
const MAX_INFLIGHT_PER_LAYER: usize = 24;
const MAX_PREFETCH_TOKENS: usize = 16;
const MAX_CHUNK_PREFETCH_TOKENS: usize = 8192;
const MAX_CHUNK_INFLIGHT_PER_LAYER: usize = 4;
const DEFAULT_IO_THREADS: usize = 32;
const MAX_IO_THREADS: usize = 128;

// Set VESPERFORGE_ENGRAM_IO_THREADS to override the dedicated blocking I/O pool size (default 32).
fn io_pool_threads_from_env() -> usize {
    std::env::var("VESPERFORGE_ENGRAM_IO_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map_or(DEFAULT_IO_THREADS, |n| n.clamp(1, MAX_IO_THREADS))
}

/// Streaming policy selected by `VESPERFORGE_ENGRAM_STREAM=auto|always|never`
/// (default `auto`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StreamMode {
    Auto,
    Always,
    Never,
}

impl StreamMode {
    pub(crate) fn from_env() -> Self {
        Self::parse(std::env::var_os("VESPERFORGE_ENGRAM_STREAM").as_deref())
    }

    pub(crate) fn parse(value: Option<&OsStr>) -> Self {
        if let Some(value) = value.and_then(OsStr::to_str) {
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
        Self::Auto
    }
}

fn safety_headroom_bytes(streams: usize, recommended: u64) -> u64 {
    let recommended = if recommended == 0 { 192 << 30 } else { recommended };
    let base = (recommended / 8)
        .clamp(8 << 30, 24 << 30)
        .max(default_low_watermark_bytes(recommended));
    let step = (recommended / 12).clamp(3 << 30, 16 << 30);
    base.saturating_add((streams.saturating_sub(1) as u64).saturating_mul(step))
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
            let Some([recommended, reclaimable_bytes, pressure, _override]) = limits else {
                return false;
            };
            let weights = backbone_bytes.saturating_add(table_bytes);
            let headroom = safety_headroom_bytes(streams, recommended);
            let ws_margin = (6u64 << 30)
                .saturating_add((streams.saturating_sub(1) as u64).saturating_mul(2 << 30))
                .min(headroom);
            reclaimable_bytes < weights.saturating_add(headroom)
                || ((1..(192 << 30)).contains(&recommended)
                    && weights.saturating_add(ws_margin) > recommended)
                || pressure > 1
        }
    }
}

/// Runtime low watermark in bytes. VESPERFORGE_STREAM_LOW_WATERMARK_MIB overrides
/// the host-scaled default in MiB.
pub(crate) fn low_watermark_bytes(recommended: u64) -> u64 {
    parse_low_watermark_bytes(
        std::env::var_os("VESPERFORGE_STREAM_LOW_WATERMARK_MIB").as_deref(),
        recommended,
    )
}

fn default_low_watermark_bytes(recommended: u64) -> u64 {
    if recommended == 0 {
        DEFAULT_LOW_WATERMARK_MIB << 20
    } else {
        (recommended / 5).clamp(2 << 30, 20 << 30)
    }
}

fn parse_low_watermark_bytes(value: Option<&OsStr>, recommended: u64) -> u64 {
    value
        .and_then(OsStr::to_str)
        .and_then(|s| s.parse::<u64>().ok())
        .map_or_else(|| default_low_watermark_bytes(recommended), |mib| mib.saturating_mul(1 << 20))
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

fn changed_weights() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "a streamed weight file changed after load, reload the model",
    )
}

pub(crate) struct NocacheFile {
    file: Arc<File>,
    len: usize,
    id: usize,
    /// Metadata of the bytes this model loaded. An accepted unlink replaces it, so a later
    /// write to the unlinked file still differs.
    identity: Mutex<FileIdentity>,
    /// The digest the weight fingerprint read, which an unlink must still match.
    digest: Arc<OnceLock<RegionDigest>>,
    #[cfg(test)]
    checks: AtomicU64,
}

impl NocacheFile {
    fn open(shard: &PinnedShard, len: usize, id: usize) -> io::Result<Self> {
        let metadata = shard.file.metadata()?;
        if !metadata.is_file() || metadata.len() != len as u64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid streaming file length",
            ));
        }
        #[cfg(target_os = "macos")]
        {
            // SAFETY: F_NOCACHE with 1 disables OS page-cache retention for this fd.
            let rc = unsafe { libc::fcntl(shard.file.as_raw_fd(), libc::F_NOCACHE, 1) };
            if rc == -1 {
                return Err(io::Error::last_os_error());
            }
        }
        Ok(Self {
            file: shard.file.clone(),
            len,
            id,
            identity: Mutex::new(shard.identity),
            digest: shard.digest.clone(),
            #[cfg(test)]
            checks: AtomicU64::new(0),
        })
    }

    /// Compare the open file with the loaded identity. The lock covers the `fstat` and the
    /// digest check of an unlink, so a reader that raced with an unlink never compares an
    /// older result with the newer identity.
    fn verify(&self) -> io::Result<()> {
        let mut expected = self.identity.lock().unwrap();
        #[cfg(test)]
        self.checks.fetch_add(1, Ordering::Relaxed);
        *expected = expected
            .verify(&self.file, self.digest.get())?
            .ok_or_else(changed_weights)?;
        Ok(())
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
    /// Stream from a pinned descriptor. Every table in one file shares one check.
    pub(crate) fn open(&mut self, shard: &PinnedShard, len: usize) -> io::Result<Arc<NocacheFile>> {
        let key = (shard.identity.dev, shard.identity.ino);
        if let Some(existing) = self.by_inode.get(&key) {
            if existing.len() != len {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "streaming file length changed",
                ));
            }
            existing.verify()?;
            return Ok(existing.clone());
        }
        let id = self.next_id;
        self.next_id += 1;
        let nocache = Arc::new(NocacheFile::open(shard, len, id)?);
        self.by_inode.insert(key, nocache.clone());
        Ok(nocache)
    }

    fn into_files(self) -> Box<[Arc<NocacheFile>]> {
        self.by_inode.into_values().collect()
    }
}

/// The distinct files of `files`, so that one batch checks each inode once.
fn distinct_files<'a>(files: impl IntoIterator<Item = &'a Arc<NocacheFile>>) -> Box<[Arc<NocacheFile>]> {
    let mut distinct: Vec<_> = files.into_iter().cloned().collect();
    distinct.sort_unstable_by_key(|file| file.id);
    distinct.dedup_by_key(|file| file.id);
    distinct.into()
}

trait HotRows: Send + Sync + RefUnwindSafe {
    /// Drop every cached row. The caller has latched the change flag and holds no cache lock.
    fn clear(&self);
}

/// Detects edits of the files behind the streamed tables of one model. The first change
/// latches the flag, drops the hot rows and fails every later read. Cache writes check the flag
/// under their shard lock, so a read that was in flight cannot fill the cache again.
pub(crate) struct StreamGuard {
    changed: Arc<AtomicBool>,
    files: Box<[Arc<NocacheFile>]>,
    cache: Arc<dyn HotRows>,
}

impl StreamGuard {
    fn new(changed: Arc<AtomicBool>, files: Box<[Arc<NocacheFile>]>, cache: Arc<dyn HotRows>) -> Arc<Self> {
        Arc::new(Self { changed, files, cache })
    }

    fn check(&self) -> io::Result<()> {
        if self.changed.load(Ordering::Acquire) {
            return Err(changed_weights());
        }
        Ok(())
    }

    fn latch(&self) {
        if !self.changed.swap(true, Ordering::AcqRel) {
            self.cache.clear();
        }
    }

    /// Check the files of one batch with one `fstat` for each. Hold no cache lock here.
    fn verify(&self, files: &[Arc<NocacheFile>]) -> io::Result<()> {
        self.check()?;
        for file in files {
            file.verify().inspect_err(|_| self.latch())?;
        }
        self.check()
    }

    /// Check every streamed file of the model.
    pub(crate) fn verify_all(&self) -> io::Result<()> {
        self.verify(&self.files)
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
    alignment: usize,
) -> io::Result<()> {
    execute_coalesced_reads_with_gap(pieces, staging, counters, alignment, coalesce_gap_bytes())
}

fn execute_coalesced_reads_with_gap(
    pieces: &mut [ReadPiece<'_>],
    staging: &mut [u8],
    counters: &StreamCounters,
    alignment: usize,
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
        let aligned_start = align_down(pieces[i].byte_start, alignment);
        let mut aligned_end = align_up(pieces[i].byte_start + pieces[i].byte_len, alignment).min(file.len());
        let start_idx = i;
        i += 1;
        while i < pieces.len() && pieces[i].file_id == file_id {
            let p_start = align_down(pieces[i].byte_start, alignment);
            let p_end =
                align_up(pieces[i].byte_start + pieces[i].byte_len, alignment).min(file.len());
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

    let pool = IoPool::global();
    if ios.len() >= 2 && pool.threads > 1 {
        pool.for_each_try(ios.len(), pool.threads, &|idx| run_io(&ios[idx]))
    } else {
        for io_op in &ios {
            run_io(io_op)?;
        }
        Ok(())
    }
}

struct IoJob {
    run: unsafe fn(*const c_void),
    ctx: *const c_void,
}

// SAFETY: IoPool::for_each_try keeps BatchState live until all workers finish via WaitGuard.
unsafe impl Send for IoJob {}

struct IoPool {
    threads: usize,
    queue: Arc<(Mutex<VecDeque<IoJob>>, Condvar)>,
}

impl IoPool {
    fn global() -> &'static Self {
        static POOL: OnceLock<IoPool> = OnceLock::new();
        POOL.get_or_init(|| {
            let threads = io_pool_threads_from_env();
            let queue: Arc<(Mutex<VecDeque<IoJob>>, Condvar)> =
                Arc::new((Mutex::new(VecDeque::new()), Condvar::new()));
            for idx in 0..threads {
                let q = Arc::clone(&queue);
                std::thread::Builder::new()
                    .name(format!("vf-engram-io-{idx}"))
                    .spawn(move || {
                        loop {
                            let job = {
                                let (lock, cvar) = &*q;
                                let mut guard = lock.lock().unwrap();
                                while guard.is_empty() {
                                    guard = cvar.wait(guard).unwrap();
                                }
                                guard.pop_front()
                            };
                            if let Some(job) = job {
                                // SAFETY: The caller waits for all workers before freeing ctx.
                                unsafe { (job.run)(job.ctx) };
                            }
                        }
                    })
                    .expect("spawn blocking engram IO worker");
            }
            IoPool { threads, queue }
        })
    }

    fn for_each_try<F>(&self, count: usize, max_concurrency: usize, func: &F) -> io::Result<()>
    where
        F: Fn(usize) -> io::Result<()> + Sync,
    {
        let extra_workers = count
            .saturating_sub(1)
            .min(max_concurrency.saturating_sub(1))
            .min(self.threads);
        if extra_workers == 0 {
            for idx in 0..count {
                func(idx)?;
            }
            return Ok(());
        }

        struct BatchState<'a, F> {
            count: usize,
            next: AtomicUsize,
            failed: AtomicBool,
            err: Mutex<Option<io::Error>>,
            panicked: Mutex<Option<Box<dyn std::any::Any + Send>>>,
            remaining: Mutex<usize>,
            done: Condvar,
            func: &'a F,
        }

        impl<F: Fn(usize) -> io::Result<()> + Sync> BatchState<'_, F> {
            fn drive(&self) {
                while !self.failed.load(Ordering::Acquire) {
                    let idx = self.next.fetch_add(1, Ordering::Relaxed);
                    if idx >= self.count {
                        break;
                    }
                    if let Err(err) = (self.func)(idx) {
                        let mut slot = self.err.lock().unwrap();
                        if slot.is_none() {
                            *slot = Some(err);
                        }
                        self.failed.store(true, Ordering::Release);
                        break;
                    }
                }
            }
        }

        unsafe fn worker_entry<F: Fn(usize) -> io::Result<()> + Sync>(ctx: *const c_void) {
            // SAFETY: ctx points to BatchState on the caller stack while remaining > 0.
            let state = unsafe { &*ctx.cast::<BatchState<'_, F>>() };
            if let Err(payload) = catch_unwind(AssertUnwindSafe(|| state.drive())) {
                let mut slot = state.panicked.lock().unwrap();
                if slot.is_none() {
                    *slot = Some(payload);
                }
                state.failed.store(true, Ordering::Release);
            }
            let mut rem = state.remaining.lock().unwrap();
            *rem -= 1;
            if *rem == 0 {
                state.done.notify_all();
            }
        }

        struct WaitGuard<'a, F>(&'a BatchState<'a, F>);
        impl<F> Drop for WaitGuard<'_, F> {
            fn drop(&mut self) {
                self.0.failed.store(true, Ordering::Release);
                let mut rem = self.0.remaining.lock().unwrap();
                while *rem > 0 {
                    rem = self.0.done.wait(rem).unwrap();
                }
            }
        }

        let state = BatchState {
            count,
            next: AtomicUsize::new(0),
            failed: AtomicBool::new(false),
            err: Mutex::new(None),
            panicked: Mutex::new(None),
            remaining: Mutex::new(0),
            done: Condvar::new(),
            func,
        };
        let ctx = (&state as *const BatchState<'_, F>).cast();
        let guard = {
            let (lock, cvar) = &*self.queue;
            let mut queue = lock.lock().unwrap();
            // Reserve queue capacity before publishing any ctx pointer or incrementing remaining.
            queue.reserve(extra_workers);
            *state.remaining.lock().unwrap() = extra_workers;
            let guard = WaitGuard(&state);
            for _ in 0..extra_workers {
                queue.push_back(IoJob {
                    run: worker_entry::<F>,
                    ctx,
                });
            }
            if extra_workers == 1 {
                cvar.notify_one();
            } else {
                cvar.notify_all();
            }
            guard
        };
        state.drive();
        drop(guard);
        if let Some(payload) = state.panicked.into_inner().unwrap() {
            std::panic::resume_unwind(payload);
        }
        match state.err.into_inner().unwrap() {
            Some(err) => Err(err),
            None => Ok(()),
        }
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
    changed: Arc<AtomicBool>,
}

impl HotRowCache {
    fn new(max_bytes: usize, row_bytes: usize, changed: Arc<AtomicBool>) -> Option<Self> {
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
            changed,
        })
    }

    /// Lock the shard of `hash`, or return `None` once the weights changed. A cleared shard
    /// has no sets, and the lock orders this check after the flag that precedes a clear.
    fn shard(&self, hash: u64) -> Option<MutexGuard<'_, CacheShard>> {
        let shard = self.shards[(hash as usize) % self.shards.len()].0.lock().unwrap();
        (!self.changed.load(Ordering::Acquire)).then_some(shard)
    }

    fn clear(&self) {
        for shard in &self.shards {
            *shard.0.lock().unwrap() = CacheShard::new(0, self.row_bytes);
        }
    }

    fn get(&self, key: RowKey, dst: &mut [u8]) -> bool {
        debug_assert_eq!(dst.len(), self.row_bytes);
        let h = key.hash();
        let Some(mut shard) = self.shard(h) else { return false };
        let set_idx = ((h >> 24) as usize) % shard.sets;
        shard.get(set_idx, key, dst)
    }

    fn contains(&self, key: RowKey) -> bool {
        let h = key.hash();
        let Some(shard) = self.shard(h) else { return false };
        let set_idx = ((h >> 24) as usize) % shard.sets;
        let base = set_idx * CACHE_WAYS;
        (0..CACHE_WAYS).any(|way| shard.tags[base + way] == key)
    }

    fn put(&self, key: RowKey, src: &[u8]) -> bool {
        debug_assert_eq!(src.len(), self.row_bytes);
        let h = key.hash();
        let Some(mut shard) = self.shard(h) else { return false };
        let set_idx = ((h >> 24) as usize) % shard.sets;
        shard.put(set_idx, key, src)
    }
}

struct LazyHotCache {
    max_bytes: std::sync::atomic::AtomicUsize,
    row_bytes: usize,
    changed: Arc<AtomicBool>,
    inner: OnceLock<Option<HotRowCache>>,
}

impl HotRows for LazyHotCache {
    fn clear(&self) {
        if let Some(Some(cache)) = self.inner.get() {
            cache.clear();
        }
    }
}

impl LazyHotCache {
    fn new(max_bytes: usize, row_bytes: usize) -> Self {
        Self {
            max_bytes: max_bytes.into(),
            row_bytes,
            changed: Arc::default(),
            inner: OnceLock::new(),
        }
    }

    fn activate(&self) -> Option<&HotRowCache> {
        self.inner
            .get_or_init(|| HotRowCache::new(self.max_bytes.load(Ordering::Relaxed), self.row_bytes, self.changed.clone()))
            .as_ref()
    }

    #[cfg(test)]
    fn is_allocated(&self) -> bool {
        self.inner.get().is_some_and(Option::is_some)
    }

    fn allocated_bytes(&self) -> usize {
        if self.changed.load(Ordering::Acquire) {
            return 0;
        }
        self.inner
            .get()
            .and_then(Option::as_ref)
            .map_or(0, |cache| cache.allocated_bytes)
    }
}

type PrefetchJob = Box<dyn FnOnce() + Send>;

struct PrefetchPool {
    queue: Arc<(Mutex<Option<VecDeque<PrefetchJob>>>, Condvar)>,
}

impl PrefetchPool {
    fn global() -> Option<&'static Self> {
        static POOL: OnceLock<Option<PrefetchPool>> = OnceLock::new();
        POOL.get_or_init(|| Self::try_new(PREFETCH_THREADS, Self::start_worker).ok()).as_ref()
    }

    fn start_worker(idx: usize, worker: PrefetchJob) -> io::Result<()> {
        std::thread::Builder::new()
            .name(format!("vf-engram-prefetch-{idx}"))
            .spawn(worker)
            .map(drop)
    }

    fn try_new(
        threads: usize,
        start_worker: impl Fn(usize, PrefetchJob) -> io::Result<()>,
    ) -> io::Result<Self> {
        let pool = Self { queue: Arc::new((Mutex::new(Some(VecDeque::new())), Condvar::new())) };
        for idx in 0..threads {
            let queue = pool.queue.clone();
            start_worker(idx, Box::new(move || loop {
                let job = {
                    let (lock, cvar) = &*queue;
                    let mut guard = cvar.wait_while(lock.lock().unwrap(), |queue| {
                        queue.as_ref().is_some_and(VecDeque::is_empty)
                    }).unwrap();
                    guard.as_mut().and_then(VecDeque::pop_front)
                };
                match job {
                    Some(job) => job(),
                    None => return,
                }
            }))?;
        }
        Ok(pool)
    }

    fn spawn<T: Send + 'static>(
        &self, slot: Arc<PrefetchSlot<T>>, read: impl FnOnce() -> io::Result<T> + Send + 'static,
    ) {
        let (lock, cvar) = &*self.queue;
        let mut guard = lock.lock().unwrap();
        guard.as_mut().unwrap().push_back(Box::new(move || {
            let result = catch_unwind(AssertUnwindSafe(read))
                .unwrap_or_else(|_| Err(io::Error::other("engram prefetch worker panicked")));
            slot.complete(result);
        }));
        cvar.notify_one();
    }
}

impl Drop for PrefetchPool {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.queue;
        // Release workers already created if a later spawn failed.
        *lock.lock().unwrap() = None;
        cvar.notify_all();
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
    fetched_keys: Box<[RowKey]>,
    fetched_staging: Vec<u8>,
}

struct InflightPrefetch {
    key: PrefetchKey,
    row_keys: Box<[RowKey]>,
    slot: Arc<PrefetchSlot<Arc<PrefetchResult>>>,
}

#[derive(Clone, PartialEq, Eq)]
struct ChunkPrefetchKey {
    layer_idx: usize,
    eos: u32,
    history: [u32; 2],
    tokens: Box<[u32]>,
}

impl ChunkPrefetchKey {
    fn matches(&self, layer_idx: usize, eos: u32, history: [u32; 2], tokens: &[u32]) -> bool {
        self.layer_idx == layer_idx
            && self.eos == eos
            && self.history == history
            && self.tokens.as_ref() == tokens
    }

    fn prefix_compatible(
        &self,
        layer_idx: usize,
        eos: u32,
        history: [u32; 2],
        tokens: &[u32],
    ) -> bool {
        self.layer_idx == layer_idx
            && self.eos == eos
            && self.history == history
            && (self.tokens.starts_with(tokens) || tokens.starts_with(&self.tokens))
    }
}

struct ChunkInflightPrefetch {
    key: ChunkPrefetchKey,
    slot: Arc<PrefetchSlot<Arc<PrefetchResult>>>,
}

enum ChunkPrefetchMatch {
    Exact(Arc<PrefetchSlot<Arc<PrefetchResult>>>),
    Prefix(usize, Arc<PrefetchSlot<Arc<PrefetchResult>>>),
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

    fn is_done(&self) -> bool {
        self.done.lock().unwrap().is_some()
    }

    fn is_pending_or_ok(&self) -> bool {
        self.done.lock().unwrap().as_ref().is_none_or(Result::is_ok)
    }
    #[cfg(test)]
    fn wait_inspect<R>(&self, f: impl FnOnce(&io::Result<T>) -> R) -> R {
        let mut guard = self.done.lock().unwrap();
        while guard.is_none() {
            guard = self.cvar.wait(guard).unwrap();
        }
        f(guard.as_ref().unwrap())
    }
}

impl<T: Clone> PrefetchSlot<T> {
    fn wait_cloned(&self) -> io::Result<T> {
        let mut guard = self.done.lock().unwrap();
        while guard.is_none() {
            guard = self.cvar.wait(guard).unwrap();
        }
        match guard.as_ref().unwrap() {
            Ok(val) => Ok(val.clone()),
            Err(err) => Err(io::Error::new(err.kind(), err.to_string())),
        }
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
    distinct: Box<[Arc<NocacheFile>]>,
    width: usize,
    request: Mutex<RowRequest>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StagedLaneSnapshot {
    pub(crate) tokens: Box<[u32]>,
    pub(crate) history: [Option<u32>; 3],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StagedPrefetchKey {
    pub(crate) lanes: Box<[StagedLaneSnapshot]>,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct StagedTableExtents {
    pub(crate) extents: Vec<Vec<u8>>,
    pub(crate) row_count: usize,
    #[cfg(test)]
    pub(crate) rows: Vec<u64>,
}

#[derive(Default)]
struct RowRequest {
    generation: Option<u64>,
    cancelled: Arc<AtomicBool>,
    pending: Option<PendingRowPrefetch>,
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

    fn discard_pending(&mut self) {
        if self.pending.take().is_some() {
            self.cancelled.store(true, Ordering::Release);
            self.cancelled = Arc::default();
        }
    }
}

enum PendingRowPrefetch {
    Rows(RowPrefetch),
    Staged(StagedRowPrefetch),
}

struct RowPrefetch {
    rows: Vec<u64>,
    slot: Option<Arc<PrefetchSlot<Vec<u8>>>>,
}

struct StagedRowPrefetch {
    key: Arc<StagedPrefetchKey>,
    slot: Arc<PrefetchSlot<StagedTableExtents>>,
}

struct RowCache {
    width: usize,
    changed: Arc<AtomicBool>,
    state: RwLock<RowCacheState>,
}

struct RowCacheState {
    limit: usize,
    cache: Option<HotRowCache>,
    fp8_scales: HashMap<u32, Vec<u8>>,
    initialized: bool,
}

impl RowCacheState {
    fn scale_bytes(&self) -> usize {
        self.fp8_scales.values().map(Vec::capacity).sum()
    }

    fn row_bytes(&self) -> usize {
        self.cache.as_ref().map_or(0, |cache| cache.allocated_bytes)
    }
}

impl RowCache {
    fn ensure_initialized(&self) {
        if !self.state.read().unwrap().initialized {
            let mut state = self.state.write().unwrap();
            if !state.initialized {
                state.cache = HotRowCache::new(state.limit, self.width, self.changed.clone());
                state.initialized = true;
            }
        }
    }
}

impl HotRows for RowCache {
    fn clear(&self) {
        let mut state = self.state.write().unwrap();
        state.limit = 0;
        state.cache = None;
        state.fp8_scales.clear();
    }
}

/// Reads logical rows directly from the checkpoint with a shared Clock cache.
pub struct RowTableReader {
    tables: HashMap<u32, Arc<OpenRowTable>>,
    cache: Arc<RowCache>,
    guard: Arc<StreamGuard>,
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
        Self::with_cache_budget_with_opener(specs, bytes, PinnedShard::open)
    }

    /// `open` returns the pinned descriptor that the weight fingerprint of each file reads.
    pub(crate) fn with_cache_budget_with_opener(
        specs: &[RowTableSpec],
        bytes: u64,
        mut open: impl FnMut(&Path) -> io::Result<PinnedShard>,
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
                let shard = open(&extent.path)?;
                let len = shard.file.metadata()?.len();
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
                let len = usize::try_from(len).map_err(|_| invalid_rows())?;
                files.push(pool.open(&shard, len)?);
                row_bytes = row_bytes
                    .checked_add(extent.bytes)
                    .ok_or_else(invalid_rows)?;
            }
            width = width.max(row_bytes);
            tables.insert(
                spec.table_id,
                Arc::new(OpenRowTable {
                    spec: spec.clone(),
                    distinct: distinct_files(&files),
                    files,
                    width: row_bytes,
                    request: Mutex::default(),
                }),
            );
        }
        let changed = Arc::<AtomicBool>::default();
        let cache = Arc::new(RowCache {
            width,
            changed: changed.clone(),
            state: RwLock::new(RowCacheState {
                limit: usize::try_from(bytes).map_err(|_| invalid_rows())?,
                cache: None,
                fp8_scales: HashMap::new(),
                initialized: false,
            }),
        });
        Ok(Self {
            tables,
            guard: StreamGuard::new(changed, pool.into_files(), cache.clone()),
            cache,
            counters: Arc::default(),
        })
    }

    pub(crate) fn guard(&self) -> &Arc<StreamGuard> {
        &self.guard
    }

    pub fn cache_bytes(&self) -> u64 {
        self.cache_memory().1
    }

    /// Cache limit and allocated host bytes, read from the same cache state.
    pub(crate) fn cache_memory(&self) -> (u64, u64) {
        let state = self.cache.state.read().unwrap();
        let scales = state.scale_bytes() as u64;
        ((state.limit as u64).saturating_add(scales), state.row_bytes() as u64 + scales)
    }

    /// Release allocated cache storage and cap future allocations at the target.
    /// Returns the bytes released by this call.
    pub fn evict_to(&self, target_bytes: u64) -> u64 {
        let mut state = self.cache.state.write().unwrap();
        let target = usize::try_from(target_bytes).unwrap_or(usize::MAX);
        let scales = state.scale_bytes();
        let rows = state.row_bytes();
        if scales + rows > target {
            state.fp8_scales.clear();
        }
        state.limit = state.limit.min(target - state.scale_bytes());
        if rows > state.limit {
            state.cache = None;
            state.initialized = false;
        }
        (scales + rows - state.scale_bytes() - state.row_bytes()) as u64
    }

    /// Load contiguous FP8 scales into the evictable host cache on a weight I/O worker.
    pub(crate) fn load_fp8_scales(&self, cancel: Option<&AtomicBool>) -> io::Result<()> {
        let check_cancel = || {
            if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
                Err(io::Error::new(io::ErrorKind::Interrupted, "Engram scale load cancelled"))
            } else {
                Ok(())
            }
        };
        let mut resident = HashMap::with_capacity(self.tables.len());
        for (&id, table) in &self.tables {
            if table.spec.extents.len() != 2 {
                return Err(invalid_rows());
            }
            let extent = table.spec.extents.get(1)
                .filter(|extent| extent.bytes == 8 && extent.stride == 8)
                .ok_or_else(invalid_rows)?;
            let file = &table.files[1];
            let len = usize::try_from(table.spec.rows.checked_mul(extent.stride)
                .ok_or_else(invalid_rows)?).map_err(|_| invalid_rows())?;
            let start = usize::try_from(extent.base).map_err(|_| invalid_rows())?;
            self.guard.verify(&table.distinct)?;
            check_cancel()?;
            let mut scales = Vec::new();
            if scales.try_reserve_exact(len).is_err() {
                return Ok(());
            }
            check_cancel()?;
            scales.resize(len, 0);
            const READ_BYTES: usize = 16 << 20;
            for (i, chunk) in scales.chunks_mut(READ_BYTES).enumerate() {
                check_cancel()?;
                if file.pread_exact(start + i * READ_BYTES, chunk)? != chunk.len() {
                    return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "short Engram scale extent"));
                }
            }
            self.guard.verify(&table.distinct)?;
            resident.insert(id, scales);
        }
        let mut state = self.cache.state.write().unwrap();
        check_cancel()?;
        state.fp8_scales = resident;
        Ok(())
    }

    /// Number of underlying nocache reads, including coalesced reads.
    pub fn pread_calls(&self) -> u64 {
        self.counters.nocache_pread_calls.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn stats(&self) -> StreamStatsSnapshot {
        self.counters.snapshot()
    }

    fn table_for_rows(&self, table_id: u32, rows: &[u64]) -> io::Result<&Arc<OpenRowTable>> {
        let table = self.tables.get(&table_id).ok_or_else(invalid_rows)?;
        validate_table_rows(table, rows)?;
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
            match pending {
                PendingRowPrefetch::Rows(pending) if pending.rows == rows => {}
                _ => return Err(invalid_rows()),
            }
        } else {
            request.pending = Some(PendingRowPrefetch::Rows(RowPrefetch {
                rows: rows.to_vec(),
                slot: None,
            }));
        }
        Ok(())
    }

    /// Launch the recorded prefetch for this table and generation.
    pub fn start_deferred(&self, table_id: u32, generation: u64) -> io::Result<()> {
        let table = self.tables.get(&table_id).ok_or_else(invalid_rows)?;
        let pool = PrefetchPool::global();
        let mut request = table.request.lock().unwrap();
        if request.generation != Some(generation) {
            return Err(stale_rows());
        }
        let cancelled = request.select(generation)?;
        if let Some(pool) = pool
            && let Some(PendingRowPrefetch::Rows(pending)) = &mut request.pending
            && pending.slot.is_none()
        {
            self.launch_prefetch(pool, table, pending, cancelled);
        }
        Ok(())
    }

    fn launch_prefetch(
        &self,
        pool: &PrefetchPool,
        table: &Arc<OpenRowTable>,
        pending: &mut RowPrefetch,
        cancelled: Arc<AtomicBool>,
    ) {
        let slot = Arc::new(PrefetchSlot::new());
        let rows = pending.rows.clone();
        let (table, cache, guard, counters) =
            (table.clone(), self.cache.clone(), self.guard.clone(), self.counters.clone());
        pool.spawn(slot.clone(), move || {
            read_table_rows(&table, &cache, &guard, &counters, &rows, &cancelled)
        });
        #[cfg(test)]
        self.counters.prefetches_launched.fetch_add(1, Ordering::Relaxed);
        pending.slot = Some(slot);
    }

    fn launch_staged_prefetch(
        &self,
        pool: &PrefetchPool,
        table: &Arc<OpenRowTable>,
        key: &Arc<StagedPrefetchKey>,
        compute_rows: impl FnOnce(&StagedPrefetchKey) -> Vec<u64> + Send + 'static,
        cancelled: Arc<AtomicBool>,
    ) -> Arc<PrefetchSlot<StagedTableExtents>> {
        let slot = Arc::new(PrefetchSlot::new());
        let key = Arc::clone(key);
        let (table, cache, guard, counters) =
            (table.clone(), self.cache.clone(), self.guard.clone(), self.counters.clone());
        pool.spawn(slot.clone(), move || {
            if cancelled.load(Ordering::Acquire) {
                return Err(stale_rows());
            }
            let rows = compute_rows(&key);
            validate_table_rows(&table, &rows)?;
            read_table_extents(&table, &cache, &guard, &counters, &rows, &cancelled)
        });
        #[cfg(test)]
        self.counters.prefetches_launched.fetch_add(1, Ordering::Relaxed);
        slot
    }

    /// Return whether this call queued a prefetch for the table and generation.
    pub(crate) fn prefetch_if_idle(
        &self, table_id: u32, generation: u64, rows: impl FnOnce() -> Vec<u64>,
    ) -> bool {
        self.prefetch_if_idle_with(PrefetchPool::global(), table_id, generation, rows)
    }

    fn prefetch_if_idle_with(
        &self, pool: Option<&PrefetchPool>, table_id: u32, generation: u64,
        rows: impl FnOnce() -> Vec<u64>,
    ) -> bool {
        let Some(pool) = pool else { return false };
        let Some(table) = self.tables.get(&table_id) else { return false };
        let unavailable = |request: &RowRequest| request.generation.is_some_and(|current| {
            current > generation || (current == generation
                && (request.pending.is_some() || request.cancelled.load(Ordering::Acquire)))
        });
        if unavailable(&table.request.lock().unwrap()) {
            return false;
        }
        let rows = rows();
        let Ok(_) = self.table_for_rows(table_id, &rows) else { return false };
        let mut request = table.request.lock().unwrap();
        if unavailable(&request) {
            return false;
        }
        let Ok(cancelled) = request.select(generation) else { return false };
        let mut pending = RowPrefetch { rows, slot: None };
        self.launch_prefetch(pool, table, &mut pending, cancelled);
        request.pending = Some(PendingRowPrefetch::Rows(pending));
        true
    }

    /// Queue a token-keyed planar prefetch on a worker when no request occupies this generation.
    pub(crate) fn prefetch_staged_if_idle(
        &self,
        table_id: u32,
        generation: u64,
        make_key: impl FnOnce() -> Arc<StagedPrefetchKey>,
        compute_rows: impl FnOnce(&StagedPrefetchKey) -> Vec<u64> + Send + 'static,
    ) -> bool {
        self.prefetch_staged_if_idle_with(
            PrefetchPool::global(),
            table_id,
            generation,
            make_key,
            compute_rows,
        )
    }

    fn prefetch_staged_if_idle_with(
        &self,
        pool: Option<&PrefetchPool>,
        table_id: u32,
        generation: u64,
        make_key: impl FnOnce() -> Arc<StagedPrefetchKey>,
        compute_rows: impl FnOnce(&StagedPrefetchKey) -> Vec<u64> + Send + 'static,
    ) -> bool {
        let Some(pool) = pool else { return false };
        let Some(table) = self.tables.get(&table_id) else { return false };
        let unavailable = |request: &RowRequest| request.generation.is_some_and(|current| {
            current > generation || (current == generation
                && (request.pending.is_some() || request.cancelled.load(Ordering::Acquire)))
        });
        if unavailable(&table.request.lock().unwrap()) {
            return false;
        }
        let key = make_key();
        let mut request = table.request.lock().unwrap();
        if unavailable(&request) {
            return false;
        }
        let Ok(cancelled) = request.select(generation) else { return false };
        let slot = self.launch_staged_prefetch(pool, table, &key, compute_rows, cancelled);
        request.pending = Some(PendingRowPrefetch::Staged(StagedRowPrefetch { key, slot }));
        true
    }

    /// Queue a token-keyed planar prefetch for the next generation on a worker.
    pub(crate) fn prefetch_staged(
        &self,
        table_id: u32,
        generation: u64,
        key: Arc<StagedPrefetchKey>,
        compute_rows: impl FnOnce(&StagedPrefetchKey) -> Vec<u64> + Send + 'static,
    ) -> io::Result<()> {
        self.prefetch_staged_with(PrefetchPool::global(), table_id, generation, key, compute_rows)
    }

    fn prefetch_staged_with(
        &self,
        pool: Option<&PrefetchPool>,
        table_id: u32,
        generation: u64,
        key: Arc<StagedPrefetchKey>,
        compute_rows: impl FnOnce(&StagedPrefetchKey) -> Vec<u64> + Send + 'static,
    ) -> io::Result<()> {
        let table = self.tables.get(&table_id).ok_or_else(invalid_rows)?;
        let mut request = table.request.lock().unwrap();
        let cancelled = request.select(generation)?;
        if let Some(pending) = &request.pending {
            return match pending {
                PendingRowPrefetch::Staged(staged) if *staged.key == *key => Ok(()),
                _ => Err(invalid_rows()),
            };
        }
        if let Some(pool) = pool {
            let slot = self.launch_staged_prefetch(pool, table, &key, compute_rows, cancelled);
            request.pending = Some(PendingRowPrefetch::Staged(StagedRowPrefetch { key, slot }));
        }
        Ok(())
    }

    /// Cancel an unused prefetch without waiting for its worker.
    pub(crate) fn discard_prefetch(&self, table_id: u32, generation: u64) {
        if let Some(table) = self.tables.get(&table_id) {
            let mut request = table.request.lock().unwrap();
            if request.generation == Some(generation) {
                request.discard_pending();
            }
        }
    }

    /// Wait until no queued prefetch reads. The results stay queued.
    #[cfg(test)]
    pub(crate) fn wait_for_queued_prefetches(&self) {
        for table in self.tables.values() {
            enum PendingSlot {
                Rows(Arc<PrefetchSlot<Vec<u8>>>),
                Staged(Arc<PrefetchSlot<StagedTableExtents>>),
            }
            let slot = match table.request.lock().unwrap().pending.as_ref() {
                Some(PendingRowPrefetch::Rows(pending)) => pending.slot.clone().map(PendingSlot::Rows),
                Some(PendingRowPrefetch::Staged(pending)) => Some(PendingSlot::Staged(pending.slot.clone())),
                None => None,
            };
            match slot {
                Some(PendingSlot::Rows(slot)) => slot.wait_inspect(|res| assert!(res.is_ok())),
                Some(PendingSlot::Staged(slot)) => slot.wait_inspect(|res| assert!(res.is_ok())),
                None => {}
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn wait_for_row_prefetch(&self, table_id: u32, generation: u64, rows: &[u64]) -> bool {
        let Some(table) = self.tables.get(&table_id) else {
            return false;
        };
        enum PendingSlot {
            Rows(Arc<PrefetchSlot<Vec<u8>>>),
            Staged(Arc<PrefetchSlot<StagedTableExtents>>),
        }
        let slot = {
            let request = table.request.lock().unwrap();
            if request.generation != Some(generation) {
                return false;
            }
            match request.pending.as_ref() {
                Some(PendingRowPrefetch::Rows(pending)) if pending.rows == rows => {
                    pending.slot.clone().map(PendingSlot::Rows)
                }
                Some(PendingRowPrefetch::Staged(pending)) => {
                    Some(PendingSlot::Staged(pending.slot.clone()))
                }
                _ => None,
            }
        };
        match slot {
            Some(PendingSlot::Rows(slot)) => slot.wait_inspect(Result::is_ok),
            Some(PendingSlot::Staged(slot)) => {
                slot.wait_inspect(|res| res.as_ref().is_ok_and(|staged| staged.rows == rows))
            }
            None => false,
        }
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
            if request.generation == Some(generation)
                && request.pending.as_ref().is_some_and(|pending| match pending {
                    PendingRowPrefetch::Rows(pending) => pending.rows != rows,
                    PendingRowPrefetch::Staged(_) => true,
                })
            {
                request.discard_pending();
            }
            let cancelled = request.select(generation)?;
            let slot = match request.pending.take() {
                Some(PendingRowPrefetch::Rows(pending)) => pending.slot,
                _ => None,
            };
            (cancelled, slot)
        };
        let result = match slot {
            // The files can change between the end of the prefetch and this call.
            Some(slot) => slot.wait().and_then(|bytes| {
                self.guard.verify(&table.distinct)?;
                #[cfg(test)]
                self.counters.prefetches_hit.fetch_add(1, Ordering::Relaxed);
                Ok(bytes)
            }),
            None => read_table_rows(table, &self.cache, &self.guard, &self.counters, rows, &cancelled),
        };
        if cancelled.load(Ordering::Acquire) {
            return Err(stale_rows());
        }
        result
    }

    /// Return planar extents in caller row order without hashing on a prefetch hit.
    pub(crate) fn fetch_extents_ordered(
        &self,
        table_id: u32,
        generation: u64,
        key: &StagedPrefetchKey,
        fallback_rows: impl FnOnce() -> Vec<u64>,
    ) -> io::Result<StagedTableExtents> {
        let table = self.tables.get(&table_id).ok_or_else(invalid_rows)?;
        enum FetchPlan {
            StagedSlot(Arc<PrefetchSlot<StagedTableExtents>>),
            RowSlot {
                rows: Vec<u64>,
                slot: Arc<PrefetchSlot<Vec<u8>>>,
            },
            Sync(Option<Vec<u64>>),
        }
        let mut fallback_rows = Some(fallback_rows);
        let (cancelled, plan) = {
            let mut request = table.request.lock().unwrap();
            let mut precomputed_rows = None;
            if request.generation == Some(generation) {
                match &request.pending {
                    Some(PendingRowPrefetch::Staged(staged)) if *staged.key != *key => {
                        request.discard_pending();
                    }
                    Some(PendingRowPrefetch::Rows(pending)) => {
                        let rows = (fallback_rows.take().unwrap())();
                        if pending.rows != rows {
                            request.discard_pending();
                        }
                        precomputed_rows = Some(rows);
                    }
                    _ => {}
                }
            }
            let cancelled = request.select(generation)?;
            let plan = match request.pending.take() {
                Some(PendingRowPrefetch::Staged(staged)) => FetchPlan::StagedSlot(staged.slot),
                Some(PendingRowPrefetch::Rows(pending)) => match pending.slot {
                    Some(slot) => FetchPlan::RowSlot {
                        rows: precomputed_rows.unwrap_or_else(|| (fallback_rows.take().unwrap())()),
                        slot,
                    },
                    None => FetchPlan::Sync(precomputed_rows),
                },
                None => FetchPlan::Sync(precomputed_rows),
            };
            (cancelled, plan)
        };
        let result = match plan {
            // The files can change between the end of the prefetch and this call.
            FetchPlan::StagedSlot(slot) => slot.wait().and_then(|staged| {
                self.guard.verify(&table.distinct)?;
                #[cfg(test)]
                self.counters.prefetches_hit.fetch_add(1, Ordering::Relaxed);
                Ok(staged)
            }),
            FetchPlan::RowSlot { rows, slot } => {
                validate_table_rows(table, &rows)?;
                slot.wait().and_then(|bytes| {
                    self.guard.verify(&table.distinct)?;
                    #[cfg(test)]
                    self.counters.prefetches_hit.fetch_add(1, Ordering::Relaxed);
                    unpack_interleaved_extents(table, &bytes, rows)
                })
            }
            FetchPlan::Sync(precomputed) => {
                let rows = precomputed.unwrap_or_else(|| (fallback_rows.take().unwrap())());
                validate_table_rows(table, &rows)?;
                read_table_extents(table, &self.cache, &self.guard, &self.counters, &rows, &cancelled)
            }
        };
        if cancelled.load(Ordering::Acquire) {
            return Err(stale_rows());
        }
        result
    }
}

fn validate_table_rows(table: &OpenRowTable, rows: &[u64]) -> io::Result<()> {
    if rows.len().checked_mul(table.width).is_none()
        || rows.iter().any(|&row| row >= table.spec.rows)
    {
        return Err(invalid_rows());
    }
    Ok(())
}

fn unpack_interleaved_extents(
    table: &OpenRowTable,
    bytes: &[u8],
    rows: Vec<u64>,
) -> io::Result<StagedTableExtents> {
    let row_count = rows.len();
    if bytes.len() != row_count * table.width {
        return Err(invalid_rows());
    }
    let extents = match table.spec.extents.as_slice() {
        [e0, e1] => {
            let (b0, b1) = (e0.bytes, e1.bytes);
            let mut dst0 = Vec::with_capacity(row_count * b0);
            let mut dst1 = Vec::with_capacity(row_count * b1);
            for payload in bytes.chunks_exact(table.width) {
                dst0.extend_from_slice(&payload[..b0]);
                dst1.extend_from_slice(&payload[b0..b0 + b1]);
            }
            vec![dst0, dst1]
        }
        [e0, e1, e2] => {
            let (b0, b1, b2) = (e0.bytes, e1.bytes, e2.bytes);
            let o2 = b0 + b1;
            let mut dst0 = Vec::with_capacity(row_count * b0);
            let mut dst1 = Vec::with_capacity(row_count * b1);
            let mut dst2 = Vec::with_capacity(row_count * b2);
            for payload in bytes.chunks_exact(table.width) {
                dst0.extend_from_slice(&payload[..b0]);
                dst1.extend_from_slice(&payload[b0..o2]);
                dst2.extend_from_slice(&payload[o2..o2 + b2]);
            }
            vec![dst0, dst1, dst2]
        }
        specs => {
            let mut extents: Vec<Vec<u8>> = specs
                .iter()
                .map(|extent| Vec::with_capacity(row_count * extent.bytes))
                .collect();
            for payload in bytes.chunks_exact(table.width) {
                let mut offset = 0;
                for (dst, extent) in extents.iter_mut().zip(specs) {
                    dst.extend_from_slice(&payload[offset..offset + extent.bytes]);
                    offset += extent.bytes;
                }
            }
            extents
        }
    };
    Ok(StagedTableExtents {
        extents,
        row_count,
        #[cfg(test)]
        rows,
    })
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

fn fetch_unique_staging(
    table: &OpenRowTable,
    cache: &RowCache,
    guard: &StreamGuard,
    counters: &StreamCounters,
    rows: &[u64],
    cancelled: &AtomicBool,
) -> io::Result<(Vec<usize>, Vec<u8>)> {
    let unique_cap = usize::try_from(table.spec.rows)
        .map_or(rows.len(), |limit| rows.len().min(limit));
    let mut indices = HashMap::with_capacity(unique_cap);
    let mut unique = Vec::with_capacity(unique_cap);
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
    drop(indices);

    guard.verify(&table.distinct)?;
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
        let state = cache.state.read().unwrap();
        let scales = state.fp8_scales.get(&table.spec.table_id);
        for (index, &row) in unique.iter().enumerate() {
            let start = index * table.width;
            if state
                .cache
                .as_ref()
                .is_some_and(|cache| cache.get(key(row), &mut scratch))
            {
                staging[start..start + table.width].copy_from_slice(&scratch[..table.width]);
                continue;
            }
            misses.push((index, row));
            let mut dst_offset = start;
            for (part, (extent, file)) in table.spec.extents.iter().zip(&table.files).enumerate() {
                if let Some(scales) = scales.filter(|_| part == 1) {
                    let scale_start = row as usize * extent.bytes;
                    staging[dst_offset..dst_offset + extent.bytes]
                        .copy_from_slice(&scales[scale_start..scale_start + extent.bytes]);
                    dst_offset += extent.bytes;
                    continue;
                }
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
    drop(unique);
    if cancelled.load(Ordering::Acquire) {
        return Err(stale_rows());
    }
    if !misses.is_empty() {
        // Avoid expanding sparse Engram rows to page boundaries.
        execute_coalesced_reads(&mut pieces, &mut staging, counters, 1)?;
        guard.verify(&table.distinct)?;
    }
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
    Ok((scatter, staging))
}

fn read_table_rows(
    table: &OpenRowTable,
    cache: &RowCache,
    guard: &StreamGuard,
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
    let (scatter, staging) = fetch_unique_staging(table, cache, guard, counters, rows, cancelled)?;
    let mut ordered = Vec::with_capacity(rows.len() * table.width);
    for index in scatter {
        let start = index * table.width;
        ordered.extend_from_slice(&staging[start..start + table.width]);
    }
    guard.check()?;
    Ok(ordered)
}

fn read_table_extents(
    table: &OpenRowTable,
    cache: &RowCache,
    guard: &StreamGuard,
    counters: &StreamCounters,
    rows: &[u64],
    cancelled: &AtomicBool,
) -> io::Result<StagedTableExtents> {
    if cancelled.load(Ordering::Acquire) {
        return Err(stale_rows());
    }
    if rows.is_empty() {
        return Ok(StagedTableExtents {
            extents: vec![Vec::new(); table.spec.extents.len()],
            row_count: 0,
            #[cfg(test)]
            rows: Vec::new(),
        });
    }
    let (scatter, staging) = fetch_unique_staging(table, cache, guard, counters, rows, cancelled)?;
    let row_count = rows.len();
    let extents = match table.spec.extents.as_slice() {
        [e0, e1] => {
            let (b0, b1) = (e0.bytes, e1.bytes);
            let mut dst0 = Vec::with_capacity(row_count * b0);
            let mut dst1 = Vec::with_capacity(row_count * b1);
            for index in scatter {
                let start = index * table.width;
                dst0.extend_from_slice(&staging[start..start + b0]);
                dst1.extend_from_slice(&staging[start + b0..start + b0 + b1]);
            }
            vec![dst0, dst1]
        }
        [e0, e1, e2] => {
            let (b0, b1, b2) = (e0.bytes, e1.bytes, e2.bytes);
            let o2 = b0 + b1;
            let mut dst0 = Vec::with_capacity(row_count * b0);
            let mut dst1 = Vec::with_capacity(row_count * b1);
            let mut dst2 = Vec::with_capacity(row_count * b2);
            for index in scatter {
                let start = index * table.width;
                dst0.extend_from_slice(&staging[start..start + b0]);
                dst1.extend_from_slice(&staging[start + b0..start + o2]);
                dst2.extend_from_slice(&staging[start + o2..start + o2 + b2]);
            }
            vec![dst0, dst1, dst2]
        }
        specs => {
            let mut extents: Vec<Vec<u8>> = specs
                .iter()
                .map(|extent| Vec::with_capacity(row_count * extent.bytes))
                .collect();
            for index in scatter {
                let mut offset = index * table.width;
                for (dst, extent) in extents.iter_mut().zip(specs) {
                    dst.extend_from_slice(&staging[offset..offset + extent.bytes]);
                    offset += extent.bytes;
                }
            }
            extents
        }
    };
    guard.check()?;
    Ok(StagedTableExtents {
        extents,
        row_count,
        #[cfg(test)]
        rows: rows.to_vec(),
    })
}

struct EngramLayerTable {
    layer_idx: usize,
    layout: Layout,
    rows: usize,
    ranges: Box<[TensorRange]>,
    files: Box<[Arc<NocacheFile>]>,
    inflight: Mutex<VecDeque<InflightPrefetch>>,
    chunk_inflight: Mutex<VecDeque<ChunkInflightPrefetch>>,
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
    pub(crate) f16_scales: bool,
    pub(crate) pack: ple::PackRows,
    pub(crate) prefetch: ple::PrefetchRows,
}

pub(crate) struct EngramStreamEngine {
    guard: Arc<StreamGuard>,
    layers: Vec<Arc<EngramLayerTable>>,
    contexts: Vec<EngramLayerContext>,
    cache: Arc<LazyHotCache>,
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
        let cache = Arc::new(LazyHotCache::new(self.cache_bytes, max_row_bytes));
        // A layer that kept the resident path can leave its files in the pool. Guard only the
        // files that a streamed layer reads, so an edit of a resident table never fails the stream.
        let files = distinct_files(
            self.layers
                .iter()
                .flat_map(|(_, _, _, ranges)| ranges.iter().map(|range| &range.file)),
        );
        let guard = StreamGuard::new(cache.changed.clone(), files, cache.clone());
        let layers: Vec<_> = self
            .layers
            .into_iter()
            .map(|(layer_idx, layout, rows, ranges)| {
                Arc::new(EngramLayerTable {
                    layer_idx,
                    layout,
                    rows,
                    files: distinct_files(ranges.iter().map(|range| &range.file)),
                    ranges,
                    inflight: Mutex::new(VecDeque::with_capacity(MAX_INFLIGHT_PER_LAYER)),
                    chunk_inflight: Mutex::new(VecDeque::with_capacity(MAX_CHUNK_INFLIGHT_PER_LAYER)),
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
            guard,
            layers,
            contexts,
            cache,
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
    pub(crate) fn guard(&self) -> &Arc<StreamGuard> {
        &self.guard
    }

    pub(crate) fn activate(&self) {
        let _ = self.cache.activate();
    }

    #[cfg(test)]
    pub(crate) fn is_cache_allocated(&self) -> bool {
        self.cache.is_allocated()
    }

    pub(crate) fn cache_allocated_bytes(&self) -> usize {
        self.cache.allocated_bytes()
    }

    pub(crate) fn set_cache_limit(&self, bytes: usize) {
        debug_assert!(self.cache.inner.get().is_none());
        self.cache.max_bytes.store(bytes, Ordering::Relaxed);
    }

    pub(crate) fn cache_limit(&self) -> usize {
        self.cache.max_bytes.load(Ordering::Relaxed)
    }

    pub(crate) fn cache_counts(&self) -> (u64, u64) {
        (self.counters.cache_hits.load(Ordering::Relaxed),
            self.counters.cache_misses.load(Ordering::Relaxed))
    }

    pub(crate) fn table_bytes(&self) -> u64 {
        self.layers.iter().map(|l| l.byte_len()).sum()
    }

    #[cfg(test)]
    pub(crate) fn stats(&self) -> StreamStatsSnapshot {
        self.counters.snapshot()
    }

    /// Wait until every launched prefetch holds its result.
    #[cfg(test)]
    pub(crate) fn wait_for_prefetches(&self) {
        let mut slots = Vec::new();
        for layer in &self.layers {
            let guard = layer.inflight.lock().unwrap();
            slots.extend(guard.iter().map(|entry| entry.slot.clone()));
            let chunk_guard = layer.chunk_inflight.lock().unwrap();
            slots.extend(chunk_guard.iter().map(|entry| entry.slot.clone()));
        }
        for slot in slots {
            let _ = slot.wait_cloned();
        }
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
                f16_scales: ctx.layout.f16_scales(),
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

    fn insert_fetched_rows(
        cache: Option<&HotRowCache>,
        row_total: usize,
        fetched_keys: &[RowKey],
        staging: &[u8],
        counters: &StreamCounters,
    ) {
        let Some(cache) = cache else {
            return;
        };
        if fetched_keys.is_empty() {
            return;
        }
        let mut buf = vec![0; cache.row_bytes];
        for (uid, &key) in fetched_keys.iter().enumerate() {
            let row = &staging[uid * row_total..(uid + 1) * row_total];
            let evicted = if cache.row_bytes == row_total {
                cache.put(key, row)
            } else {
                buf[..row_total].copy_from_slice(row);
                cache.put(key, &buf[..cache.row_bytes])
            };
            if evicted {
                counters.cache_evictions.fetch_add(1, Ordering::Relaxed);
            }
        }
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
        self.pack_rows_inner(
            layer, hash, tokens, eos, history, weight, scales, biases, &[], true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn pack_rows_inner(
        &self,
        layer: &EngramLayerTable,
        hash: &Hash,
        tokens: &[u32],
        eos: u32,
        history: &mut [u32; 2],
        weight: &mut [MaybeUninit<u8>],
        scales: &mut [MaybeUninit<u8>],
        biases: &mut [MaybeUninit<u8>],
        prefetched: &[Arc<PrefetchResult>],
        verify_before: bool,
    ) -> io::Result<()> {
        if verify_before {
            self.guard.verify(&layer.files)?;
        }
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
        let lookup_prefetched = |key: RowKey| -> Option<&[u8]> {
            for res in prefetched {
                if let Some(uid) = res.fetched_keys.iter().position(|&k| k == key) {
                    return Some(&res.fetched_staging[uid * row_total..(uid + 1) * row_total]);
                }
            }
            None
        };
        let used_prefetch = AtomicBool::new(false);
        let probe = |(slot, index): (usize, usize)| {
            let shard = index / layer.rows;
            let row = index % layer.rows;
            let key = layer.row_key(shard, row);
            if let Some(row_bytes) = lookup_prefetched(key) {
                used_prefetch.store(true, Ordering::Relaxed);
                scatter(slot, row_bytes);
                return None;
            }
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
        if used_prefetch.load(Ordering::Relaxed) {
            self.counters.prefetches_hit.fetch_add(1, Ordering::Relaxed);
        }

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
                PAGE_SIZE,
            )?;
            self.guard.verify(&layer.files)?;

            let unique_keys: Vec<RowKey> = unique_rows.iter().map(|&(_, _, key)| key).collect();
            Self::insert_fetched_rows(cache, row_total, &unique_keys, &staging, &self.counters);

            let scatter_miss = |&(slot, uid): &(usize, usize)| {
                scatter(slot, &staging[uid * row_total..(uid + 1) * row_total]);
            };
            if misses.len() >= 64 {
                misses.par_iter().for_each(scatter_miss);
            } else {
                misses.iter().for_each(scatter_miss);
            }
        }

        self.guard.check()?;
        *history = Self::advance_history(tokens, initial);
        Ok(())
    }

    fn spawn_prefetch_job(
        &self,
        pool: &PrefetchPool,
        layer: Arc<EngramLayerTable>,
        slots: Vec<(usize, usize)>,
        slot: Arc<PrefetchSlot<Arc<PrefetchResult>>>,
        next_history: [u32; 2],
    ) {
        let [w_bytes, s_bytes, b_bytes] = layer.layout.row_bytes();
        let total_row_bytes = w_bytes + s_bytes + b_bytes;
        let cache = Arc::clone(&self.cache);
        let guard = Arc::clone(&self.guard);
        let counters = Arc::clone(&self.counters);
        let slot_count = slots.len();
        pool.spawn(slot, move || {
            guard.check()?;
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
            let mut fetched_keys = Vec::new();
            let mut fetched_staging = Vec::new();
            if !unique_rows.is_empty() {
                fetched_staging.resize(unique_rows.len() * total_row_bytes, 0);
                let mut pieces = layer.read_pieces(&unique_rows);
                if let Err(err) = execute_coalesced_reads(&mut pieces, &mut fetched_staging, &counters, PAGE_SIZE) {
                    guard.verify(&layer.files)?;
                    return Err(err);
                }
                for (slot_idx, uid) in misses {
                    let src = &fetched_staging[uid * total_row_bytes..(uid + 1) * total_row_bytes];
                    weight[slot_idx * w_bytes..(slot_idx + 1) * w_bytes]
                        .copy_from_slice(&src[..w_bytes]);
                    scales[slot_idx * s_bytes..(slot_idx + 1) * s_bytes]
                        .copy_from_slice(&src[w_bytes..w_bytes + s_bytes]);
                    biases[slot_idx * b_bytes..(slot_idx + 1) * b_bytes]
                        .copy_from_slice(&src[w_bytes + s_bytes..total_row_bytes]);
                }
                fetched_keys = unique_rows.iter().map(|&(_, _, key)| key).collect();
            }
            guard.check().map(|()| {
                Arc::new(PrefetchResult {
                    weight,
                    scales,
                    biases,
                    next_history,
                    fetched_keys: fetched_keys.into_boxed_slice(),
                    fetched_staging,
                })
            })
        });
    }

    fn prefetch_async(
        &self,
        layer: Arc<EngramLayerTable>,
        hash: &Hash,
        tokens: &[u32],
        eos: u32,
        history: [u32; 2],
    ) {
        if tokens.is_empty() || tokens.len() > MAX_PREFETCH_TOKENS || self.guard.check().is_err() {
            return;
        }
        let cache = self.cache.activate();
        let slots = Self::hash_token_slots(&layer, hash, tokens, eos, history);
        let row_keys: Box<[RowKey]> = slots
            .iter()
            .map(|&(shard, row)| layer.row_key(shard, row))
            .collect();
        if let Some(c) = cache
            && row_keys.iter().all(|&rk| c.contains(rk))
        {
            return;
        }
        let Some(pool) = PrefetchPool::global() else { return };
        let key = PrefetchKey::new(layer.layer_idx, eos, history, tokens);
        let slot = Arc::new(PrefetchSlot::new());
        {
            let mut guard = layer.inflight.lock().unwrap();
            if guard
                .iter()
                .any(|entry| entry.key == key && entry.slot.is_pending_or_ok())
            {
                return;
            }
            if row_keys.iter().all(|rk| {
                cache.is_some_and(|c| c.contains(*rk))
                    || guard
                        .iter()
                        .any(|entry| entry.slot.is_pending_or_ok() && entry.row_keys.contains(rk))
            }) {
                return;
            }
            if guard.len() >= MAX_INFLIGHT_PER_LAYER {
                if let Some(pos) = guard.iter().position(|entry| entry.slot.is_done()) {
                    guard.remove(pos);
                } else {
                    guard.pop_front();
                }
            }
            guard.push_back(InflightPrefetch {
                key,
                row_keys,
                slot: slot.clone(),
            });
        }
        self.counters
            .prefetches_launched
            .fetch_add(1, Ordering::Relaxed);
        let next_history = Self::advance_history(tokens, history);
        self.spawn_prefetch_job(pool, layer, slots, slot, next_history);
    }

    fn prefetch_chunk_async(
        &self,
        layer: Arc<EngramLayerTable>,
        hash: &Hash,
        tokens: &[u32],
        eos: u32,
        history: [u32; 2],
    ) {
        if tokens.len() <= MAX_PREFETCH_TOKENS
            || tokens.len() > MAX_CHUNK_PREFETCH_TOKENS
            || self.guard.check().is_err()
        {
            return;
        }
        let Some(pool) = PrefetchPool::global() else { return };
        let key = ChunkPrefetchKey {
            layer_idx: layer.layer_idx,
            eos,
            history,
            tokens: tokens.into(),
        };
        let slot = Arc::new(PrefetchSlot::new());
        {
            let mut guard = layer.chunk_inflight.lock().unwrap();
            if guard
                .iter()
                .any(|entry| entry.key == key && entry.slot.is_pending_or_ok())
            {
                return;
            }
            if guard.len() >= MAX_CHUNK_INFLIGHT_PER_LAYER {
                if let Some(pos) = guard.iter().position(|entry| entry.slot.is_done()) {
                    guard.remove(pos);
                } else {
                    guard.pop_front();
                }
            }
            guard.push_back(ChunkInflightPrefetch {
                key,
                slot: slot.clone(),
            });
        }
        self.counters
            .prefetches_launched
            .fetch_add(1, Ordering::Relaxed);
        let slots = Self::hash_token_slots(&layer, hash, tokens, eos, history);
        let next_history = Self::advance_history(tokens, history);
        self.spawn_prefetch_job(pool, layer, slots, slot, next_history);
    }

    fn take_prefetched(
        &self,
        layer: &EngramLayerTable,
        key: &PrefetchKey,
    ) -> Option<Arc<PrefetchSlot<Arc<PrefetchResult>>>> {
        let mut guard = layer.inflight.lock().unwrap();
        let pos = guard.iter().position(|entry| entry.key == *key)?;
        guard.remove(pos).map(|entry| entry.slot)
    }

    fn take_overlapping_prefetches(
        &self,
        layer: &EngramLayerTable,
        requested_keys: &[RowKey],
    ) -> Vec<Arc<PrefetchSlot<Arc<PrefetchResult>>>> {
        let mut guard = layer.inflight.lock().unwrap();
        let mut matched = Vec::new();
        let mut idx = 0;
        while idx < guard.len() {
            let overlaps = guard[idx]
                .row_keys
                .iter()
                .any(|rk| requested_keys.contains(rk));
            if overlaps {
                let is_subset = guard[idx]
                    .row_keys
                    .iter()
                    .all(|rk| requested_keys.contains(rk));
                if is_subset {
                    matched.push(guard.remove(idx).unwrap().slot);
                    continue;
                }
                matched.push(guard[idx].slot.clone());
            }
            idx += 1;
        }
        matched
    }

    fn take_chunk_prefetched(
        layer: &EngramLayerTable,
        eos: u32,
        history: [u32; 2],
        tokens: &[u32],
    ) -> Option<ChunkPrefetchMatch> {
        let mut guard = layer.chunk_inflight.lock().unwrap();
        if let Some(pos) = guard
            .iter()
            .position(|entry| entry.key.matches(layer.layer_idx, eos, history, tokens))
        {
            return Some(ChunkPrefetchMatch::Exact(guard.remove(pos).unwrap().slot));
        }
        let pos = guard
            .iter()
            .position(|entry| entry.key.prefix_compatible(layer.layer_idx, eos, history, tokens))?;
        let entry = guard.remove(pos).unwrap();
        let common = tokens.len().min(entry.key.tokens.len());
        Some(ChunkPrefetchMatch::Prefix(common, entry.slot))
    }

    #[allow(clippy::too_many_arguments)]
    fn wait_and_publish_prefetched(
        &self,
        layer: &EngramLayerTable,
        slot: &PrefetchSlot<Arc<PrefetchResult>>,
    ) -> io::Result<Arc<PrefetchResult>> {
        let [w_bytes, s_bytes, b_bytes] = layer.layout.row_bytes();
        let row_total = w_bytes + s_bytes + b_bytes;
        let res = match slot.wait_cloned() {
            Ok(res) => res,
            Err(err) => {
                self.guard.verify(&layer.files)?;
                return Err(err);
            }
        };
        // Verify once after the prefetch reads complete and before publishing rows to cache.
        self.guard.verify(&layer.files)?;
        Self::insert_fetched_rows(
            self.cache.activate(),
            row_total,
            &res.fetched_keys,
            &res.fetched_staging,
            &self.counters,
        );
        self.counters.prefetches_hit.fetch_add(1, Ordering::Relaxed);
        Ok(res)
    }

    #[allow(clippy::too_many_arguments)]
    fn consume_prefetched_slot(
        &self,
        layer: &EngramLayerTable,
        slot: &PrefetchSlot<Arc<PrefetchResult>>,
        history: &mut [u32; 2],
        weight: &mut [MaybeUninit<u8>],
        scales: &mut [MaybeUninit<u8>],
        biases: &mut [MaybeUninit<u8>],
    ) -> io::Result<()> {
        let res = self.wait_and_publish_prefetched(layer, slot)?;
        copy_to_uninit(&res.weight, weight);
        copy_to_uninit(&res.scales, scales);
        copy_to_uninit(&res.biases, biases);
        *history = res.next_history;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn consume_chunk_prefix_slot(
        &self,
        layer: &EngramLayerTable,
        hash: &Hash,
        tokens: &[u32],
        eos: u32,
        common: usize,
        slot: &PrefetchSlot<Arc<PrefetchResult>>,
        history: &mut [u32; 2],
        weight: &mut [MaybeUninit<u8>],
        scales: &mut [MaybeUninit<u8>],
        biases: &mut [MaybeUninit<u8>],
    ) -> io::Result<()> {
        let [w_bytes, s_bytes, b_bytes] = layer.layout.row_bytes();
        let res = self.wait_and_publish_prefetched(layer, slot)?;
        let common_slots = common * HEADS;
        let common_w = common_slots * w_bytes;
        let common_s = common_slots * s_bytes;
        let common_b = common_slots * b_bytes;
        copy_to_uninit(&res.weight[..common_w], &mut weight[..common_w]);
        if s_bytes != 0 {
            copy_to_uninit(&res.scales[..common_s], &mut scales[..common_s]);
            copy_to_uninit(&res.biases[..common_b], &mut biases[..common_b]);
        }
        let mut next_history = Self::advance_history(&tokens[..common], *history);
        if common < tokens.len() {
            let tail_scales = if s_bytes == 0 {
                &mut scales[..]
            } else {
                &mut scales[common_s..]
            };
            let tail_biases = if b_bytes == 0 {
                &mut biases[..]
            } else {
                &mut biases[common_b..]
            };
            self.pack_sync(
                layer,
                hash,
                &tokens[common..],
                eos,
                &mut next_history,
                &mut weight[common_w..],
                tail_scales,
                tail_biases,
            )?;
        }
        *history = next_history;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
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
        let [w_bytes, s_bytes, b_bytes] = layer.layout.row_bytes();
        let row_total = w_bytes + s_bytes + b_bytes;
        if tokens.len() <= MAX_PREFETCH_TOKENS {
            let key = PrefetchKey::new(layer.layer_idx, eos, *history, tokens);
            if let Some(slot) = self.take_prefetched(layer, &key) {
                return self.consume_prefetched_slot(
                    layer, &slot, history, weight, scales, biases,
                );
            }
            let requested_keys: Vec<RowKey> =
                Self::hash_token_slots(layer, hash, tokens, eos, *history)
                    .into_iter()
                    .map(|(shard, row)| layer.row_key(shard, row))
                    .collect();
            let cache = self.cache.activate();
            let overlapping = self.take_overlapping_prefetches(layer, &requested_keys);
            if !overlapping.is_empty() {
                let mut results = Vec::with_capacity(overlapping.len());
                for slot in overlapping {
                    match slot.wait_cloned() {
                        Ok(res) => results.push(res),
                        Err(err) => {
                            self.guard.verify(&layer.files)?;
                            return Err(err);
                        }
                    }
                }
                self.guard.verify(&layer.files)?;
                for res in &results {
                    Self::insert_fetched_rows(
                        cache,
                        row_total,
                        &res.fetched_keys,
                        &res.fetched_staging,
                        &self.counters,
                    );
                }
                return self.pack_rows_inner(
                    layer, hash, tokens, eos, history, weight, scales, biases, &results, false,
                );
            }
        } else if tokens.len() <= MAX_CHUNK_PREFETCH_TOKENS
            && let Some(matched) = Self::take_chunk_prefetched(layer, eos, *history, tokens)
        {
            return match matched {
                ChunkPrefetchMatch::Exact(slot) => {
                    self.consume_prefetched_slot(layer, &slot, history, weight, scales, biases)
                }
                ChunkPrefetchMatch::Prefix(common, slot) => self.consume_chunk_prefix_slot(
                    layer, hash, tokens, eos, common, &slot, history, weight, scales, biases,
                ),
            };
        }
        self.pack_sync(layer, hash, tokens, eos, history, weight, scales, biases)
    }
}

impl Drop for EngramStreamEngine {
    fn drop(&mut self) {
        let mut slots = Vec::new();
        for layer in &self.layers {
            slots.extend(layer.inflight.lock().unwrap().drain(..).map(|e| e.slot));
            slots.extend(layer.chunk_inflight.lock().unwrap().drain(..).map(|e| e.slot));
        }
        for slot in slots {
            let _ = slot.wait_cloned();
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
        let tokens = std::slice::from_raw_parts(tokens, count);
        if tokens.len() <= MAX_PREFETCH_TOKENS {
            engine.prefetch_async(layer, &*hash, tokens, eos, history);
        } else {
            engine.prefetch_chunk_async(layer, &*hash, tokens, eos, history);
        }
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
    guard: Arc<StreamGuard>,
    components: [TensorRange; 3],
    cache: Arc<LazyHotCache>,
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
        let cache = Arc::new(LazyHotCache::new(cache_bytes, GLM_ROW_BYTES));
        Box::new(Self {
            guard: StreamGuard::new(cache.changed.clone(), files.into_files(), cache.clone()),
            components,
            cache,
            counters: StreamCounters::default(),
        })
    }

    pub(crate) fn guard(&self) -> &Arc<StreamGuard> {
        &self.guard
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

    pub(crate) fn cache_limit(&self) -> usize {
        self.cache.max_bytes.load(Ordering::Relaxed)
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
        self.guard.verify_all()?;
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
            execute_coalesced_reads(&mut pieces, &mut staging, &self.counters, PAGE_SIZE)?;
            self.guard.verify_all()?;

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
        self.guard.check()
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
    fn load_policy_scales_across_working_sets_and_widths() {
        let gib = 1_u64 << 30;
        for (recommended, reclaimable, base, four, expected) in [
            (48, 51, 48 * gib / 5, 48 * gib / 5 + 12 * gib, [[false, false], [false, true], [true, true]]),
            (96, 100, 96 * gib / 5, 96 * gib / 5 + 24 * gib, [[false, false], [false, false], [false, true]]),
            (120, 120, 20 * gib, 50 * gib, [[false, false], [false, false], [false, true]]),
            (192, 200, 24 * gib, 72 * gib, [[false, false], [false, false], [false, false]]),
            (240, 240, 24 * gib, 72 * gib, [[false, false], [false, false], [false, false]]),
        ] {
            assert_eq!(safety_headroom_bytes(1, recommended * gib), base);
            assert_eq!(safety_headroom_bytes(4, recommended * gib), four);
            // Qwen4 oQ4, Qwen4 Q4_K_M and Flash-Next, respectively.
            for ((backbone, table), streams_at_load) in [
                ((10 * gib, 12 * gib), expected[0]),
                ((18 * gib + 3 * gib / 5, 12 * gib), expected[1]),
                ((42 * gib, 29 * gib), expected[2]),
            ] {
                for (width, stream) in [1, 4].into_iter().zip(streams_at_load) {
                    assert_eq!(
                        should_stream_at_load(StreamMode::Auto, backbone, table, width,
                                              Some([recommended * gib, reclaimable * gib, 1, 0])),
                        stream,
                        "recommended={recommended} width={width} backbone={backbone} table={table}",
                    );
                }
            }
        }
        // On a 128 GiB host (recommended 120 GiB), load headroom matches the 20 GiB runtime
        // eviction watermark so a 99.44 GiB checkpoint streams at load instead of reading
        // resident tables only to evict them on the first step.
        assert!(should_stream_at_load(
            StreamMode::Auto,
            70 * gib,
            30 * gib,
            1,
            Some([120 * gib, 117 * gib, 1, 0]),
        ));
        // On a 256 GiB host (recommended 240 GiB), load headroom stays 24 GiB (unchanged).
        assert!(!should_stream_at_load(
            StreamMode::Auto,
            70 * gib,
            30 * gib,
            1,
            Some([240 * gib, 124 * gib, 1, 0]),
        ));
        // The same GGUF fits at width one with 50 GiB reclaimable.
        for (width, stream) in [(1, false), (4, true)] {
            assert_eq!(should_stream_at_load(StreamMode::Auto, 18 * gib + 3 * gib / 5,
                                            12 * gib, width, Some([48 * gib, 50 * gib, 1, 0])),
                       stream);
        }
        // Sufficient host RAM alone cannot make an oversized Metal working set fit.
        assert!(should_stream_at_load(StreamMode::Auto, 35 * gib, 7 * gib + 1, 1,
                                      Some([48 * gib, 60 * gib, 1, 0])));
        assert!(!should_stream_at_load(StreamMode::Auto, 35 * gib, 7 * gib, 1,
                                       Some([48 * gib, 60 * gib, 1, 0])));
    }

    #[test]
    fn load_policy_preserves_headroom_for_large_and_unknown_working_sets() {
        let gib = 1_u64 << 30;
        for recommended in [0, 192 * gib, 240 * gib] {
            for (width, reserve) in [(1, 24), (4, 72)] {
                assert_eq!(safety_headroom_bytes(width, recommended), reserve * gib);
                let needed = (187 + reserve) * gib;
                for (available, streams) in [(needed - 1, true), (needed, false)] {
                    assert_eq!(should_stream_at_load(
                        StreamMode::Auto, 186 * gib, gib, width,
                        Some([recommended, available, 1, 0]),
                    ), streams);
                }
            }
        }
    }

    #[test]
    fn low_watermark_scales_and_explicit_mib_overrides_it() {
        let gib = 1_u64 << 30;
        for (recommended, expected) in [
            (0, 20 * gib), (7, 2 * gib), (12, 12 * gib / 5), (16, 16 * gib / 5),
            (24, 24 * gib / 5), (32, 32 * gib / 5), (48, 48 * gib / 5),
            (96, 96 * gib / 5), (192, 20 * gib), (240, 20 * gib),
        ] {
            let recommended = recommended * gib;
            assert_eq!(default_low_watermark_bytes(recommended), expected);
            assert_eq!(parse_low_watermark_bytes(None, recommended), expected);
            assert_eq!(parse_low_watermark_bytes(Some(OsStr::new("bad")), recommended), expected);
            assert_eq!(parse_low_watermark_bytes(Some(OsStr::new("0")), recommended), 0);
            assert_eq!(parse_low_watermark_bytes(Some(OsStr::new("1024")), recommended), gib);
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
        assert_eq!(safety_headroom_bytes(1, gib(196)), gib(24));
        assert_eq!(safety_headroom_bytes(2, gib(196)), gib(40));
        assert_eq!(safety_headroom_bytes(4, gib(196)), gib(72));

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
    fn env_parsing_handles_stream_modes() {
        assert_eq!(StreamMode::parse(None), StreamMode::Auto);
        assert_eq!(StreamMode::parse(Some(OsStr::new("auto"))), StreamMode::Auto);
        assert_eq!(StreamMode::parse(Some(OsStr::new("always"))), StreamMode::Always);
        assert_eq!(StreamMode::parse(Some(OsStr::new("1"))), StreamMode::Always);
        assert_eq!(StreamMode::parse(Some(OsStr::new("never"))), StreamMode::Never);
        assert_eq!(StreamMode::parse(Some(OsStr::new("0"))), StreamMode::Never);
        assert_eq!(parse_cache_limit_bytes(None, 256), 256 << 20);
        assert_eq!(parse_cache_limit_bytes(Some(OsStr::new("12")), 256), 12 << 20);
        assert_eq!(parse_cache_limit_bytes(Some(OsStr::new("0")), 256), 0);
        assert_eq!(parse_low_watermark_bytes(None, 0), 20 * (1 << 30));
        assert_eq!(
            parse_low_watermark_bytes(Some(OsStr::new("1024")), 48 << 30),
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
        let mut pool = FilePool::default();
        let nocache = pool.open(&PinnedShard::open(&path).unwrap(), total_len).unwrap();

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
            execute_coalesced_reads_with_gap(&mut pieces, &mut staging, &counters, PAGE_SIZE, max_gap).unwrap();
            let snap = counters.snapshot();
            assert_eq!(snap.coalesced_batches, expected_calls, "max_gap={max_gap}");
            assert_eq!(snap.nocache_pread_calls, expected_calls, "max_gap={max_gap}");
            for (i, &off) in offsets.iter().enumerate() {
                assert_eq!(&staging[i * 64..(i + 1) * 64], &payload[off..off + 64]);
            }
        }
        let _ = std::fs::remove_file(&path);
    }

    const ROWS: u64 = 4096;
    const EXTENTS: [usize; 2] = [256, 8];

    /// One row table whose two extents live in two files.
    struct RowFiles(PathBuf);

    impl RowFiles {
        fn new(tag: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("vf-rows-{tag}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            for (extent, bytes) in EXTENTS.into_iter().enumerate() {
                let data: Vec<u8> =
                    (0..ROWS as usize * bytes).map(|i| (i / bytes + i + extent) as u8).collect();
                std::fs::write(dir.join(extent.to_string()), data).unwrap();
            }
            Self(dir)
        }

        fn path(&self, extent: usize) -> PathBuf {
            self.0.join(extent.to_string())
        }

        fn writer(&self, extent: usize) -> File {
            File::options().write(true).open(self.path(extent)).unwrap()
        }

        /// Change one byte of the last row without changing the length.
        fn overwrite(&self, extent: usize) {
            flip(&self.writer(extent), extent);
        }

        /// Replace the file of `extent` with other bytes by an atomic rename.
        fn replace(&self, extent: usize) {
            let staged = self.0.join("staged");
            std::fs::write(&staged, vec![0x55; ROWS as usize * EXTENTS[extent]]).unwrap();
            std::fs::rename(&staged, self.path(extent)).unwrap();
        }

        fn reader(&self) -> RowTableReader {
            let extents = EXTENTS.into_iter().enumerate().map(|(extent, bytes)| RowExtent {
                path: self.path(extent),
                base: 0,
                stride: bytes as u64,
                bytes,
            });
            let spec = RowTableSpec { table_id: 0, rows: ROWS, extents: extents.collect() };
            RowTableReader::with_cache_budget_with_opener(&[spec], 4 << 20, fingerprinted).unwrap()
        }
    }

    impl Drop for RowFiles {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Pin `path` with the digest that a weight fingerprint of the whole file records.
    pub(crate) fn fingerprinted(path: &Path) -> io::Result<PinnedShard> {
        let shard = PinnedShard::open(path)?;
        let end = shard.identity.size;
        let [sha256] = crate::weight_digest::verify_files(&[(&shard.file, 0, end)])?[..] else {
            unreachable!()
        };
        shard
            .digest
            .set(RegionDigest { start: 0, end, sha256, header_sha256: None })
            .unwrap();
        Ok(shard)
    }

    fn flip(file: &File, extent: usize) {
        use std::os::unix::fs::FileExt;
        file.write_all_at(&[0xee], (ROWS as usize * EXTENTS[extent]) as u64 - 1).unwrap();
    }

    fn checks(reader: &RowTableReader) -> u64 {
        reader.guard.files.iter().map(|file| file.checks.load(Ordering::Relaxed)).sum()
    }

    #[test]
    fn engram_row_prefetch_hash_panic_leaves_the_request_usable() {
        let files = RowFiles::new("row-hash-panic");
        let reader = files.reader();
        let rows = &[4, 11, 4];
        let expected = reader.fetch_rows_ordered(0, 0, rows).unwrap();
        let pool = PrefetchPool::try_new(1, PrefetchPool::start_worker).unwrap();
        let panic = catch_unwind(AssertUnwindSafe(|| {
            reader.prefetch_if_idle_with(Some(&pool), 0, 1, || panic!("injected row hash panic"))
        }));
        assert!(panic.is_err());
        assert!(reader.prefetch_if_idle_with(Some(&pool), 0, 1, || rows.to_vec()));
        assert!(!reader.prefetch_if_idle_with(Some(&pool), 0, 1, || panic!("already queued")));
        assert_eq!(reader.fetch_rows_ordered(0, 1, rows).unwrap(), expected);
    }

    #[test]
    fn row_prefetch_worker_panic_completes_slot_and_worker_continues() {
        let files = RowFiles::new("prefetch-panic");
        let reader = files.reader();
        let rows = &[4, 11, 4];
        let expected = reader.fetch_rows_ordered(0, 0, rows).unwrap();
        let pool = PrefetchPool::try_new(1, PrefetchPool::start_worker).unwrap();
        let slot = Arc::new(PrefetchSlot::new());
        {
            let mut request = reader.tables[&0].request.lock().unwrap();
            request.select(1).unwrap();
            request.pending = Some(PendingRowPrefetch::Rows(RowPrefetch {
                rows: rows.to_vec(),
                slot: Some(slot.clone()),
            }));
        }

        pool.spawn(slot, || panic!("injected Engram read panic"));
        let err = reader.fetch_rows_ordered(0, 1, rows).unwrap_err();
        assert_eq!(err.to_string(), "engram prefetch worker panicked");
        reader.prefetch_if_idle_with(Some(&pool), 0, 2, || rows.to_vec());
        assert!(reader.wait_for_row_prefetch(0, 2, rows));
        assert_eq!(reader.fetch_rows_ordered(0, 2, rows).unwrap(), expected);
    }

    #[test]
    fn row_prefetch_pool_start_failure_leaves_synchronous_reader_usable() {
        let started = std::cell::OnceCell::new();
        let pool = PrefetchPool::try_new(2, |idx, worker| {
            if idx == 1 {
                return Err(io::Error::other("injected Engram worker spawn failure"));
            }
            started.set(std::thread::Builder::new().spawn(worker)?).unwrap();
            Ok(())
        });
        assert_eq!(pool.as_ref().err().unwrap().to_string(), "injected Engram worker spawn failure");
        started.into_inner().unwrap().join().unwrap();

        let files = RowFiles::new("prefetch-spawn-failure");
        let reader = files.reader();
        let table = reader.tables[&0].clone();
        let rows = &[4, 11, 4];
        let expected = reader.fetch_rows_ordered(0, 1, rows).unwrap();
        reader.prefetch_if_idle_with(pool.as_ref().ok(), 0, 2, || rows.to_vec());
        assert!(table.request.lock().unwrap().pending.is_none());
        assert_eq!(reader.fetch_rows_ordered(0, 2, rows).unwrap(), expected);
        reader.cancel(0, 2);
        let cancelled = table.request.lock().unwrap().select(3).unwrap();
        drop(reader);
        assert!(cancelled.load(Ordering::Acquire));
    }

    #[test]
    fn row_prefetch_discards_wrong_keys_and_old_generations_without_waiting() {
        let files = RowFiles::new("mismatched-request");
        let reader = files.reader();
        let rows = &[4, 11, 4];
        let expected = reader.fetch_rows_ordered(0, 1, rows).unwrap();
        for (generation, pending_rows, fetch_generation) in [
            (2, &[4, 4, 11][..], 2),
            (3, &rows[..], 4),
            (5, &rows[..], 5),
        ] {
            let cancelled = {
                let mut request = reader.tables[&0].request.lock().unwrap();
                let cancelled = request.select(generation).unwrap();
                // Leave the producer unfinished. None of these paths may wait for it.
                request.pending = Some(PendingRowPrefetch::Rows(RowPrefetch {
                    rows: pending_rows.to_vec(),
                    slot: Some(Arc::new(PrefetchSlot::new())),
                }));
                cancelled
            };
            if generation == 5 {
                reader.discard_prefetch(0, generation);
            }
            assert_eq!(reader.fetch_rows_ordered(0, fetch_generation, rows).unwrap(), expected);
            assert!(cancelled.load(Ordering::Acquire));
        }
    }

    fn assert_changed<T>(result: io::Result<T>, reader: &RowTableReader, case: &str) {
        let err = result.err().unwrap_or_else(|| panic!("{case}: stale rows were returned"));
        assert_eq!(err.to_string(), changed_weights().to_string(), "{case}");
        assert_eq!(reader.cache_bytes(), 0, "{case}");
        assert!(reader.guard.verify_all().is_err(), "{case}");
    }

    #[test]
    fn overwriting_either_extent_fails_hot_cold_and_prefetched_rows() {
        let files = RowFiles::new("overwrite");
        for extent in 0..EXTENTS.len() {
            for case in ["hot", "cold", "prefetched"] {
                let case_name = format!("{case} extent {extent}");
                let reader = files.reader();
                // The edited byte belongs to the last row, so the hot rows keep their disk bytes.
                reader.fetch_rows_ordered(0, 1, &[1, 2, 3]).unwrap();
                assert!(reader.cache_bytes() > 0);
                let preads = reader.pread_calls();
                let rows: &[u64] = if case == "hot" { &[1, 2, 3] } else { &[7, 8] };
                if case == "prefetched" {
                    reader.prefetch(0, 2, rows).unwrap();
                    let request = reader.tables[&0].request.lock().unwrap();
                    let slot = match request.pending.as_ref().unwrap() {
                        PendingRowPrefetch::Rows(pending) => pending.slot.clone().unwrap(),
                        PendingRowPrefetch::Staged(_) => panic!("expected row prefetch"),
                    };
                    drop(request);
                    let mut done = slot.done.lock().unwrap();
                    while done.is_none() {
                        done = slot.cvar.wait(done).unwrap();
                    }
                    assert!(done.as_ref().unwrap().is_ok());
                }
                files.overwrite(extent);
                assert_changed(reader.fetch_rows_ordered(0, 2, rows), &reader, &case_name);
                if case != "prefetched" {
                    assert_eq!(reader.pread_calls(), preads, "{case_name}");
                }
                // The failure is permanent, also for rows that were never read.
                assert_changed(reader.fetch_rows_ordered(0, 3, &[100]), &reader, &case_name);
            }
        }
    }

    #[test]
    fn a_read_in_flight_during_a_change_neither_fills_the_cache_nor_delivers() {
        let files = RowFiles::new("in-flight");
        let reader = files.reader();
        let cache = reader.cache.clone();
        let blocked = cache.state.write().unwrap();
        // The prefetch passes its first check and then waits for the cache lock.
        reader.prefetch(0, 1, &[4, 5]).unwrap();
        while checks(&reader) < EXTENTS.len() as u64 {
            std::thread::yield_now();
        }
        for file in &reader.guard.files {
            drop(file.identity.lock().unwrap());
        }
        files.overwrite(1);
        std::thread::scope(|scope| {
            let detector = scope.spawn(|| reader.guard.verify_all());
            while !reader.guard.changed.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
            drop(blocked);
            assert!(detector.join().unwrap().is_err());
        });
        assert_changed(reader.fetch_rows_ordered(0, 1, &[4, 5]), &reader, "in flight");
    }

    #[test]
    fn cache_writes_after_a_change_are_dropped() {
        let lazy = LazyHotCache::new(64 << 10, 80);
        let cache = lazy.activate().unwrap();
        let key = |row| RowKey { table_id: 0, row };
        let mut out = [0; 80];
        cache.put(key(1), &[1; 80]);
        assert!(cache.get(key(1), &mut out));
        lazy.changed.store(true, Ordering::Release);
        lazy.clear();
        cache.put(key(2), &[2; 80]);
        for row in [1, 2] {
            assert!(!cache.contains(key(row)) && !cache.get(key(row), &mut out));
        }
        assert!(cache.shards.iter().all(|shard| shard.0.lock().unwrap().data.is_empty()));
    }

    #[test]
    fn an_atomic_replacement_keeps_the_open_file_and_later_writes_to_it_fail() {
        for (tag, restore_mtime) in [("rename", false), ("rename-mtime", true)] {
            let files = RowFiles::new(tag);
            let reader = files.reader();
            let expected = reader.fetch_rows_ordered(0, 1, &[1, ROWS - 1]).unwrap();
            let old = files.writer(0);
            files.replace(0);
            // Both hot and cold rows keep coming from the replaced file.
            assert_eq!(reader.fetch_rows_ordered(0, 2, &[1, ROWS - 1]).unwrap(), expected);
            let fresh = files.reader().fetch_rows_ordered(0, 1, &[9]).unwrap();
            assert_ne!(reader.fetch_rows_ordered(0, 3, &[9]).unwrap(), fresh);

            let modified = old.metadata().unwrap().modified().unwrap();
            flip(&old, 0);
            if restore_mtime {
                old.set_times(std::fs::FileTimes::new().set_modified(modified)).unwrap();
            }
            assert_changed(reader.fetch_rows_ordered(0, 4, &[1]), &reader, tag);
        }
    }

    #[test]
    fn an_unlink_passes_only_when_the_unlinked_bytes_match_the_fingerprint() {
        // Between two checks, the old file gets an equal-length write that restores its mtime
        // and is then replaced, so its metadata matches a plain atomic replacement.
        for (tag, edit, unpinned) in
            [("replace", false, false), ("edit-replace", true, false), ("no-digest", false, true)]
        {
            for case in ["hot", "cold"] {
                let case_name = format!("{tag} {case}");
                let files = RowFiles::new(tag);
                let reader = if unpinned {
                    let extents = EXTENTS.into_iter().enumerate().map(|(extent, bytes)| RowExtent {
                        path: files.path(extent),
                        base: 0,
                        stride: bytes as u64,
                        bytes,
                    });
                    let spec = RowTableSpec { table_id: 0, rows: ROWS, extents: extents.collect() };
                    RowTableReader::with_cache_budget(&[spec], 4 << 20).unwrap()
                } else {
                    files.reader()
                };
                let expected = reader.fetch_rows_ordered(0, 1, &[1, 2]).unwrap();
                let old = files.writer(1);
                if edit {
                    let modified = old.metadata().unwrap().modified().unwrap();
                    flip(&old, 1);
                    old.set_times(std::fs::FileTimes::new().set_modified(modified)).unwrap();
                }
                files.replace(1);
                let rows: &[u64] = if case == "hot" { &[1, 2] } else { &[7, 8] };
                let result = reader.fetch_rows_ordered(0, 2, rows);
                if edit || unpinned {
                    assert_changed(result, &reader, &case_name);
                    assert_changed(reader.fetch_rows_ordered(0, 3, &[1, 2]), &reader, &case_name);
                } else {
                    let rows = result.unwrap();
                    if case == "hot" {
                        assert_eq!(rows, expected, "{case_name}");
                    }
                    assert!(reader.guard.verify_all().is_ok(), "{case_name}");
                    assert_eq!(reader.fetch_rows_ordered(0, 3, &[1, 2]).unwrap(), expected);
                }
            }
        }
    }

    #[test]
    fn staged_prefetch_offloads_hashing_matches_rows_and_propagates_errors() {
        let files = RowFiles::new("staged-prefetch");
        let reader = files.reader();
        let rows = vec![4u64, 11, 4, 27, 11, 0];
        let expected_interleaved = reader.fetch_rows_ordered(0, 0, &rows).unwrap();
        let expected_extents = unpack_interleaved_extents(&reader.tables[&0], &expected_interleaved, rows.clone()).unwrap();
        let pool = PrefetchPool::try_new(1, PrefetchPool::start_worker).unwrap();

        let key = Arc::new(StagedPrefetchKey {
            lanes: vec![StagedLaneSnapshot {
                tokens: vec![10, 20, 30].into_boxed_slice(),
                history: [Some(1), None, Some(2)],
            }]
            .into_boxed_slice(),
        });
        let rows_for_worker = rows.clone();
        assert!(reader.prefetch_staged_if_idle_with(
            Some(&pool),
            0,
            1,
            || Arc::clone(&key),
            move |_| rows_for_worker,
        ));
        // Duplicate idle prefetch on the same generation skips make_key and compute_rows.
        assert!(!reader.prefetch_staged_if_idle_with(
            Some(&pool),
            0,
            1,
            || panic!("already queued"),
            |_| panic!("already queued"),
        ));
        assert!(reader.wait_for_row_prefetch(0, 1, &rows));
        let before_hit = reader.stats().prefetches_hit;
        let staged = reader
            .fetch_extents_ordered(0, 1, &key, || panic!("must not hash on prefetch hit"))
            .unwrap();
        assert_eq!(staged.extents, expected_extents.extents);
        assert_eq!(staged.row_count, rows.len());
        assert_eq!(reader.stats().prefetches_hit, before_hit + 1);

        // Next-generation staged prefetch hits without fallback hashing.
        let rows_for_next = rows.clone();
        reader
            .prefetch_staged_with(Some(&pool), 0, 2, Arc::clone(&key), move |_| rows_for_next)
            .unwrap();
        let staged_next = reader
            .fetch_extents_ordered(0, 2, &key, || panic!("must not hash on staged hit"))
            .unwrap();
        assert_eq!(staged_next.extents, expected_extents.extents);

        // Mismatched key discards pending without waiting and falls back synchronously.
        let wrong_key = Arc::new(StagedPrefetchKey {
            lanes: vec![StagedLaneSnapshot {
                tokens: vec![99].into_boxed_slice(),
                history: [None; 3],
            }]
            .into_boxed_slice(),
        });
        let cancelled = {
            let mut request = reader.tables[&0].request.lock().unwrap();
            let cancelled = request.select(3).unwrap();
            request.pending = Some(PendingRowPrefetch::Staged(StagedRowPrefetch {
                key: Arc::clone(&wrong_key),
                slot: Arc::new(PrefetchSlot::new()),
            }));
            cancelled
        };
        let fallback = reader
            .fetch_extents_ordered(0, 3, &key, || rows.clone())
            .unwrap();
        assert!(cancelled.load(Ordering::Acquire));
        assert_eq!(fallback.extents, expected_extents.extents);

        // Out-of-range row from worker propagates InvalidInput.
        reader
            .prefetch_staged_with(Some(&pool), 0, 4, Arc::clone(&key), |_| vec![ROWS])
            .unwrap();
        let err = reader
            .fetch_extents_ordered(0, 4, &key, || panic!("should consume worker error"))
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);

        // Worker panic during hash completes the slot and keeps the worker alive.
        reader
            .prefetch_staged_with(Some(&pool), 0, 5, Arc::clone(&key), |_| {
                panic!("injected staged hash panic")
            })
            .unwrap();
        let err = reader
            .fetch_extents_ordered(0, 5, &key, || panic!("should consume panic error"))
            .unwrap_err();
        assert_eq!(err.to_string(), "engram prefetch worker panicked");
        let rows_after_panic = rows.clone();
        reader
            .prefetch_staged_with(Some(&pool), 0, 6, Arc::clone(&key), move |_| rows_after_panic)
            .unwrap();
        assert_eq!(
            reader
                .fetch_extents_ordered(0, 6, &key, || panic!("must hit after panic"))
                .unwrap()
                .extents,
            expected_extents.extents
        );

        // File overwrite after staged prefetch completes still triggers StreamGuard.
        let rows_for_guard = rows.clone();
        reader
            .prefetch_staged_with(Some(&pool), 0, 7, Arc::clone(&key), move |_| rows_for_guard)
            .unwrap();
        assert!(reader.wait_for_row_prefetch(0, 7, &rows));
        files.overwrite(0);
        assert_changed(
            reader.fetch_extents_ordered(0, 7, &key, || panic!("should verify prefetched slot")),
            &reader,
            "staged prefetched overwrite",
        );
    }

    #[test]
    fn a_batch_checks_each_file_once_however_many_rows_it_reads() {
        let files = RowFiles::new("checks");
        let reader = files.reader();
        let rows: Vec<u64> = (0..1024).collect();
        let distinct = EXTENTS.len() as u64;
        // A cold batch checks before and after its reads, a hot batch only before.
        for (rows, expected) in [(&rows[..], 2 * distinct), (&rows[..], distinct), (&rows[..1], distinct)] {
            let before = checks(&reader);
            reader.fetch_rows_ordered(0, 1, rows).unwrap();
            assert_eq!(checks(&reader) - before, expected, "{} rows", rows.len());
        }
    }

    #[test]
    fn two_stage_prefetch_coalesces_inflight_with_single_verify_and_lossless_fallback() {
        use std::io::Write;
        let dir = std::env::temp_dir().join(format!("vf-ple-prefetch-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("ple.bin");
        let layout = Layout::for_geometry(128, 32, 4).unwrap();
        let [w_bytes, s_bytes, b_bytes] = layout.row_bytes();
        let shard_rows = 8usize;
        let total_rows = ple::SHARDS * shard_rows;
        let payload_len = total_rows * (w_bytes + s_bytes + b_bytes);
        let payload: Vec<u8> = (0..payload_len).map(|i| ((i * 29 + 3) & 0xff) as u8).collect();
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&payload).unwrap();
        }

        let build_engine = |cache_bytes: usize| -> Box<EngramStreamEngine> {
            let mut builder = EngramStreamBuilder::new(cache_bytes);
            let shard = PinnedShard::open(&path).unwrap();
            let file = builder.files_mut().open(&shard, payload_len).unwrap();
            let mut ranges = Vec::with_capacity(ple::SHARDS * 3);
            let mut offset = 0usize;
            for _ in 0..ple::SHARDS {
                for bytes in [w_bytes, s_bytes, b_bytes] {
                    ranges.push(TensorRange {
                        file: file.clone(),
                        start: offset,
                        row_bytes: bytes,
                        rows: shard_rows,
                    });
                    offset += shard_rows * bytes;
                }
            }
            builder.add_layer(1, layout, shard_rows, ranges.into_boxed_slice());
            let engine = builder.finish().unwrap();
            engine.activate();
            engine
        };

        let mut sizes = [0i64; HEADS];
        let mut offsets = [0i64; HEADS];
        let per_head = (total_rows / HEADS) as i64;
        for h in 0..HEADS {
            sizes[h] = per_head;
            offsets[h] = (h as i64) * per_head;
        }
        let hash = ple::Hash::new_for_test([1000003, 2000029, 3000017], sizes, offsets);
        let eos = 248046u32;

        // 1) Reference output from pack_sync on a separate engine.
        let ref_engine = build_engine(0);
        let pair = [111u32, 222u32];
        let mut ref_hist = [eos, 99u32];
        let mut ref_w = vec![MaybeUninit::uninit(); 2 * HEADS * w_bytes];
        let mut ref_s = vec![MaybeUninit::uninit(); 2 * HEADS * s_bytes];
        let mut ref_b = vec![MaybeUninit::uninit(); 2 * HEADS * b_bytes];
        ref_engine
            .pack_sync(
                &ref_engine.layers[0],
                &hash,
                &pair,
                eos,
                &mut ref_hist,
                &mut ref_w,
                &mut ref_s,
                &mut ref_b,
            )
            .unwrap();

        let to_bytes = |v: &[MaybeUninit<u8>]| -> Vec<u8> {
            v.iter().map(|b| unsafe { b.assume_init() }).collect()
        };

        // 2) Two-stage prefetch: Stage 1 [tok0], Stage 2 [draft1], consumed as 2-token [tok0, draft1].
        let engine = build_engine(1 << 20);
        let init_hist = [eos, 99u32];
        engine.prefetch_async(engine.layers[0].clone(), &hash, &pair[..1], eos, init_hist);
        engine.prefetch_async(
            engine.layers[0].clone(),
            &hash,
            &pair[1..2],
            eos,
            [init_hist[1], pair[0]],
        );
        // Duplicate 2-token prefetch is deduplicated against inflight without launching extra I/O.
        engine.prefetch_async(engine.layers[0].clone(), &hash, &pair, eos, init_hist);
        engine.wait_for_prefetches();
        assert_eq!(engine.stats().prefetches_launched, 2);

        let checks_before: u64 = engine.guard.files.iter().map(|f| f.checks.load(Ordering::Relaxed)).sum();
        let preads_before = engine.stats().nocache_pread_calls;
        let mut got_hist = init_hist;
        let mut got_w = vec![MaybeUninit::uninit(); 2 * HEADS * w_bytes];
        let mut got_s = vec![MaybeUninit::uninit(); 2 * HEADS * s_bytes];
        let mut got_b = vec![MaybeUninit::uninit(); 2 * HEADS * b_bytes];
        engine
            .pack_with_prefetch(
                &engine.layers[0],
                &hash,
                &pair,
                eos,
                &mut got_hist,
                &mut got_w,
                &mut got_s,
                &mut got_b,
            )
            .unwrap();
        let checks_after: u64 = engine.guard.files.iter().map(|f| f.checks.load(Ordering::Relaxed)).sum();
        assert_eq!(checks_after - checks_before, 1, "expected at most 1 guard.verify fstat");
        assert_eq!(engine.stats().nocache_pread_calls, preads_before, "expected 0 fallback preads");
        assert_eq!(engine.stats().prefetches_hit, 1);
        assert_eq!(got_hist, ref_hist);
        assert_eq!(to_bytes(&got_w), to_bytes(&ref_w));
        assert_eq!(to_bytes(&got_s), to_bytes(&ref_s));
        assert_eq!(to_bytes(&got_b), to_bytes(&ref_b));

        // 3) Token change fallback: Stage 1 [333] + Stage 2 [444], consumed as [333, 555].
        let alt_pair = [333u32, 555u32];
        let mut alt_ref_hist = got_hist;
        let mut alt_ref_w = vec![MaybeUninit::uninit(); 2 * HEADS * w_bytes];
        let mut alt_ref_s = vec![MaybeUninit::uninit(); 2 * HEADS * s_bytes];
        let mut alt_ref_b = vec![MaybeUninit::uninit(); 2 * HEADS * b_bytes];
        ref_engine
            .pack_sync(
                &ref_engine.layers[0],
                &hash,
                &alt_pair,
                eos,
                &mut alt_ref_hist,
                &mut alt_ref_w,
                &mut alt_ref_s,
                &mut alt_ref_b,
            )
            .unwrap();

        engine.prefetch_async(engine.layers[0].clone(), &hash, &[333], eos, got_hist);
        engine.prefetch_async(
            engine.layers[0].clone(),
            &hash,
            &[444],
            eos,
            [got_hist[1], 333],
        );
        engine.wait_for_prefetches();
        let mut alt_hist = got_hist;
        let mut alt_w = vec![MaybeUninit::uninit(); 2 * HEADS * w_bytes];
        let mut alt_s = vec![MaybeUninit::uninit(); 2 * HEADS * s_bytes];
        let mut alt_b = vec![MaybeUninit::uninit(); 2 * HEADS * b_bytes];
        engine
            .pack_with_prefetch(
                &engine.layers[0],
                &hash,
                &alt_pair,
                eos,
                &mut alt_hist,
                &mut alt_w,
                &mut alt_s,
                &mut alt_b,
            )
            .unwrap();
        assert_eq!(alt_hist, alt_ref_hist);
        assert_eq!(to_bytes(&alt_w), to_bytes(&alt_ref_w));
        assert_eq!(to_bytes(&alt_s), to_bytes(&alt_ref_s));
        assert_eq!(to_bytes(&alt_b), to_bytes(&alt_ref_b));

        // 4) Overwriting file after prefetch detects change and clears cache.
        engine.prefetch_async(engine.layers[0].clone(), &hash, &[777], eos, alt_hist);
        engine.wait_for_prefetches();
        {
            use std::os::unix::fs::FileExt;
            let f = File::options().write(true).open(&path).unwrap();
            f.write_all_at(&[0xaa], 0).unwrap();
        }
        let mut fail_hist = alt_hist;
        let mut fail_w = vec![MaybeUninit::uninit(); HEADS * w_bytes];
        let mut fail_s = vec![MaybeUninit::uninit(); HEADS * s_bytes];
        let mut fail_b = vec![MaybeUninit::uninit(); HEADS * b_bytes];
        let err = engine
            .pack_with_prefetch(
                &engine.layers[0],
                &hash,
                &[777],
                eos,
                &mut fail_hist,
                &mut fail_w,
                &mut fail_s,
                &mut fail_b,
            )
            .unwrap_err();
        assert_eq!(err.to_string(), changed_weights().to_string());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn two_stage_prefetch_without_hot_cache_dedups_drains_and_retries_errors() {
        use std::io::Write;
        let dir = std::env::temp_dir().join(format!("vf-ple-nocache-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("ple.bin");
        let layout = Layout::for_geometry(128, 32, 4).unwrap();
        let [w_bytes, s_bytes, b_bytes] = layout.row_bytes();
        let shard_rows = 8usize;
        let total_rows = ple::SHARDS * shard_rows;
        let payload_len = total_rows * (w_bytes + s_bytes + b_bytes);
        let payload: Vec<u8> = (0..payload_len).map(|i| ((i * 17 + 5) & 0xff) as u8).collect();
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&payload).unwrap();
        }

        let mut builder = EngramStreamBuilder::new(0);
        let shard = PinnedShard::open(&path).unwrap();
        let file = builder.files_mut().open(&shard, payload_len).unwrap();
        let mut ranges = Vec::with_capacity(ple::SHARDS * 3);
        let mut offset = 0usize;
        for _ in 0..ple::SHARDS {
            for bytes in [w_bytes, s_bytes, b_bytes] {
                ranges.push(TensorRange {
                    file: file.clone(),
                    start: offset,
                    row_bytes: bytes,
                    rows: shard_rows,
                });
                offset += shard_rows * bytes;
            }
        }
        builder.add_layer(1, layout, shard_rows, ranges.into_boxed_slice());
        let engine = builder.finish().unwrap();
        assert!(!engine.is_cache_allocated());

        let mut sizes = [0i64; HEADS];
        let mut offsets = [0i64; HEADS];
        let per_head = (total_rows / HEADS) as i64;
        for h in 0..HEADS {
            sizes[h] = per_head;
            offsets[h] = (h as i64) * per_head;
        }
        let hash = ple::Hash::new_for_test([1000003, 2000029, 3000017], sizes, offsets);
        let eos = 248046u32;
        let pair = [111u32, 222u32];
        let init_hist = [eos, 99u32];

        let mut ref_hist = init_hist;
        let mut ref_w = vec![MaybeUninit::uninit(); 2 * HEADS * w_bytes];
        let mut ref_s = vec![MaybeUninit::uninit(); 2 * HEADS * s_bytes];
        let mut ref_b = vec![MaybeUninit::uninit(); 2 * HEADS * b_bytes];
        engine
            .pack_sync(
                &engine.layers[0],
                &hash,
                &pair,
                eos,
                &mut ref_hist,
                &mut ref_w,
                &mut ref_s,
                &mut ref_b,
            )
            .unwrap();

        // Two-stage prefetch with cache_bytes = 0 deduplicates 2-token re-launch and drains inflight.
        engine.prefetch_async(engine.layers[0].clone(), &hash, &pair[..1], eos, init_hist);
        engine.prefetch_async(
            engine.layers[0].clone(),
            &hash,
            &pair[1..2],
            eos,
            [init_hist[1], pair[0]],
        );
        engine.prefetch_async(engine.layers[0].clone(), &hash, &pair, eos, init_hist);
        engine.wait_for_prefetches();
        assert_eq!(engine.stats().prefetches_launched, 2);

        let preads_before = engine.stats().nocache_pread_calls;
        let mut got_hist = init_hist;
        let mut got_w = vec![MaybeUninit::uninit(); 2 * HEADS * w_bytes];
        let mut got_s = vec![MaybeUninit::uninit(); 2 * HEADS * s_bytes];
        let mut got_b = vec![MaybeUninit::uninit(); 2 * HEADS * b_bytes];
        engine
            .pack_with_prefetch(
                &engine.layers[0],
                &hash,
                &pair,
                eos,
                &mut got_hist,
                &mut got_w,
                &mut got_s,
                &mut got_b,
            )
            .unwrap();
        assert!(engine.layers[0].inflight.lock().unwrap().is_empty());
        assert_eq!(engine.stats().nocache_pread_calls, preads_before);
        assert_eq!(engine.stats().prefetches_hit, 1);
        assert_eq!(got_hist, ref_hist);
        let to_bytes = |v: &[MaybeUninit<u8>]| -> Vec<u8> {
            v.iter().map(|b| unsafe { b.assume_init() }).collect()
        };
        assert_eq!(to_bytes(&got_w), to_bytes(&ref_w));
        assert_eq!(to_bytes(&got_s), to_bytes(&ref_s));
        assert_eq!(to_bytes(&got_b), to_bytes(&ref_b));

        // A failed inflight slot does not block subsequent prefetch dedup.
        let failed_slot = Arc::new(PrefetchSlot::new());
        failed_slot.complete(Err(io::Error::other("transient")));
        let row_keys: Box<[RowKey]> = EngramStreamEngine::hash_token_slots(
            &engine.layers[0],
            &hash,
            &pair[..1],
            eos,
            got_hist,
        )
        .into_iter()
        .map(|(shard, row)| engine.layers[0].row_key(shard, row))
        .collect();
        engine.layers[0].inflight.lock().unwrap().push_back(InflightPrefetch {
            key: PrefetchKey::new(engine.layers[0].layer_idx, eos, got_hist, &pair[..1]),
            row_keys,
            slot: failed_slot,
        });
        let launched_before = engine.stats().prefetches_launched;
        engine.prefetch_async(engine.layers[0].clone(), &hash, &pair[..1], eos, got_hist);
        engine.wait_for_prefetches();
        assert_eq!(engine.stats().prefetches_launched, launched_before + 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn io_pool_propagates_worker_panic_and_joins_all_workers() {
        let active = AtomicUsize::new(0);
        let completed = AtomicUsize::new(0);
        let res = catch_unwind(AssertUnwindSafe(|| {
            IoPool::global().for_each_try(8, 8, &|idx| {
                struct ActiveGuard<'a>(&'a AtomicUsize);
                impl Drop for ActiveGuard<'_> {
                    fn drop(&mut self) {
                        self.0.fetch_sub(1, Ordering::AcqRel);
                    }
                }
                active.fetch_add(1, Ordering::AcqRel);
                let _guard = ActiveGuard(&active);
                if idx == 3 {
                    panic!("injected worker panic");
                }
                std::thread::yield_now();
                completed.fetch_add(1, Ordering::Relaxed);
                Ok(())
            })
        }));
        assert!(res.is_err(), "worker panic must propagate out of for_each_try");
        assert_eq!(active.load(Ordering::Acquire), 0, "all workers must finish before return");

        // Pool remains healthy after a panicked batch.
        let ok_count = AtomicUsize::new(0);
        IoPool::global()
            .for_each_try(4, 4, &|_| {
                ok_count.fetch_add(1, Ordering::Relaxed);
                Ok(())
            })
            .unwrap();
        assert_eq!(ok_count.load(Ordering::Relaxed), 4);
    }

    #[test]
    fn per_layer_inflight_survives_47_layer_w4_two_stage_enqueue() {
        use std::io::Write;
        let dir = std::env::temp_dir().join(format!("vf-ple-47l-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("ple.bin");
        let layout = Layout::for_geometry(128, 32, 4).unwrap();
        let [w_bytes, s_bytes, b_bytes] = layout.row_bytes();
        let shard_rows = 8usize;
        let total_rows = ple::SHARDS * shard_rows;
        let payload_len = total_rows * (w_bytes + s_bytes + b_bytes);
        let payload: Vec<u8> = (0..payload_len).map(|i| ((i * 31 + 7) & 0xff) as u8).collect();
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&payload).unwrap();
        }
        let mut builder = EngramStreamBuilder::new(0);
        let shard = PinnedShard::open(&path).unwrap();
        let file = builder.files_mut().open(&shard, payload_len).unwrap();
        let mut ranges = Vec::with_capacity(ple::SHARDS * 3);
        let mut offset = 0usize;
        for _ in 0..ple::SHARDS {
            for bytes in [w_bytes, s_bytes, b_bytes] {
                ranges.push(TensorRange {
                    file: file.clone(),
                    start: offset,
                    row_bytes: bytes,
                    rows: shard_rows,
                });
                offset += shard_rows * bytes;
            }
        }
        let template_ranges = ranges.into_boxed_slice();
        for layer_idx in 0..47 {
            builder.add_layer(layer_idx, layout, shard_rows, template_ranges.clone());
        }
        let engine = builder.finish().unwrap();

        let mut sizes = [0i64; HEADS];
        let mut offsets = [0i64; HEADS];
        let per_head = (total_rows / HEADS) as i64;
        for h in 0..HEADS {
            sizes[h] = per_head;
            offsets[h] = (h as i64) * per_head;
        }
        let hash = ple::Hash::new_for_test([1000003, 2000029, 3000017], sizes, offsets);
        let eos = 248046u32;

        // 47 layers x 4 lanes x 2 stages = 376 inflight entries (> old global 128 cap).
        let lane_pairs = [[11u32, 12u32], [21u32, 22u32], [31u32, 32u32], [41u32, 42u32]];
        let lane_hists = [[eos, 101u32], [eos, 202u32], [eos, 303u32], [eos, 404u32]];
        for layer in &engine.layers {
            for (pair, &hist) in lane_pairs.iter().zip(lane_hists.iter()) {
                engine.prefetch_async(layer.clone(), &hash, &pair[..1], eos, hist);
                engine.prefetch_async(layer.clone(), &hash, &pair[1..2], eos, [hist[1], pair[0]]);
            }
        }
        engine.wait_for_prefetches();
        assert_eq!(engine.stats().prefetches_launched, 47 * 4 * 2);
        assert_eq!(engine.layers[1].inflight.lock().unwrap().len(), 8);

        let preads_before = engine.stats().nocache_pread_calls;
        let mut w = vec![MaybeUninit::uninit(); 2 * HEADS * w_bytes];
        let mut s = vec![MaybeUninit::uninit(); 2 * HEADS * s_bytes];
        let mut b = vec![MaybeUninit::uninit(); 2 * HEADS * b_bytes];
        for (pair, &hist) in lane_pairs.iter().zip(lane_hists.iter()) {
            let mut got_hist = hist;
            engine
                .pack_with_prefetch(
                    &engine.layers[1],
                    &hash,
                    pair,
                    eos,
                    &mut got_hist,
                    &mut w,
                    &mut s,
                    &mut b,
                )
                .unwrap();
        }
        assert_eq!(engine.stats().nocache_pread_calls, preads_before);
        assert_eq!(engine.stats().prefetches_hit, 4);
        assert!(engine.layers[1].inflight.lock().unwrap().is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cache_zero_partial_overlap_does_not_steal_sibling_lane() {
        use std::io::Write;
        let dir = std::env::temp_dir().join(format!("vf-ple-overlap-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("ple.bin");
        let layout = Layout::for_geometry(128, 32, 4).unwrap();
        let [w_bytes, s_bytes, b_bytes] = layout.row_bytes();
        let shard_rows = 8usize;
        let total_rows = ple::SHARDS * shard_rows;
        let payload_len = total_rows * (w_bytes + s_bytes + b_bytes);
        let payload: Vec<u8> = (0..payload_len).map(|i| ((i * 19 + 5) & 0xff) as u8).collect();
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&payload).unwrap();
        }
        let mut builder = EngramStreamBuilder::new(0);
        let shard = PinnedShard::open(&path).unwrap();
        let file = builder.files_mut().open(&shard, payload_len).unwrap();
        let mut ranges = Vec::with_capacity(ple::SHARDS * 3);
        let mut offset = 0usize;
        for _ in 0..ple::SHARDS {
            for bytes in [w_bytes, s_bytes, b_bytes] {
                ranges.push(TensorRange {
                    file: file.clone(),
                    start: offset,
                    row_bytes: bytes,
                    rows: shard_rows,
                });
                offset += shard_rows * bytes;
            }
        }
        builder.add_layer(0, layout, shard_rows, ranges.into_boxed_slice());
        let engine = builder.finish().unwrap();

        let mut sizes = [0i64; HEADS];
        let mut offsets = [0i64; HEADS];
        let per_head = (total_rows / HEADS) as i64;
        for h in 0..HEADS {
            sizes[h] = per_head;
            offsets[h] = (h as i64) * per_head;
        }
        let hash = ple::Hash::new_for_test([1000003, 2000029, 3000017], sizes, offsets);
        let eos = 248046u32;

        let key_set = |tok: u32, hist: [u32; 2]| -> Vec<RowKey> {
            EngramStreamEngine::hash_token_slots(&engine.layers[0], &hash, &[tok], eos, hist)
                .into_iter()
                .map(|(shard, row)| engine.layers[0].row_key(shard, row))
                .collect()
        };
        let hist0 = [eos, 50u32];
        let tok0 = 100u32;
        let keys0 = key_set(tok0, hist0);
        let hist1 = [77u32, 51u32];
        let (tok1, keys1) = (101u32..5000u32)
            .find_map(|cand| {
                let kc = key_set(cand, hist1);
                let shares_one = kc.iter().any(|rk| keys0.contains(rk));
                let has_exclusive = kc.iter().any(|rk| !keys0.contains(rk));
                (shares_one && has_exclusive).then_some((cand, kc))
            })
            .expect("find sibling lane token with partial RowKey overlap");
        assert!(keys1.iter().any(|rk| keys0.contains(rk)));

        // Lane 0 overlaps Lane 1 partially, consume Lane 0 via fallback [tok0, 999].
        engine.prefetch_async(engine.layers[0].clone(), &hash, &[tok0], eos, hist0);
        engine.prefetch_async(engine.layers[0].clone(), &hash, &[tok1], eos, hist1);
        engine.wait_for_prefetches();
        assert_eq!(engine.layers[0].inflight.lock().unwrap().len(), 2);

        let mut got_hist0 = hist0;
        let mut w2 = vec![MaybeUninit::uninit(); 2 * HEADS * w_bytes];
        let mut s2 = vec![MaybeUninit::uninit(); 2 * HEADS * s_bytes];
        let mut b2 = vec![MaybeUninit::uninit(); 2 * HEADS * b_bytes];
        engine
            .pack_with_prefetch(
                &engine.layers[0],
                &hash,
                &[tok0, 999u32],
                eos,
                &mut got_hist0,
                &mut w2,
                &mut s2,
                &mut b2,
            )
            .unwrap();
        // Lane 0's subset entry is consumed, while Lane 1's partial-overlap entry remains.
        assert_eq!(engine.layers[0].inflight.lock().unwrap().len(), 1);

        let preads_before = engine.stats().nocache_pread_calls;
        let hits_before = engine.stats().prefetches_hit;
        let mut got_hist1 = hist1;
        let mut w1 = vec![MaybeUninit::uninit(); HEADS * w_bytes];
        let mut s1 = vec![MaybeUninit::uninit(); HEADS * s_bytes];
        let mut b1 = vec![MaybeUninit::uninit(); HEADS * b_bytes];
        engine
            .pack_with_prefetch(
                &engine.layers[0],
                &hash,
                &[tok1],
                eos,
                &mut got_hist1,
                &mut w1,
                &mut s1,
                &mut b1,
            )
            .unwrap();
        assert_eq!(engine.stats().nocache_pread_calls, preads_before);
        assert_eq!(engine.stats().prefetches_hit, hits_before + 1);
        assert!(engine.layers[0].inflight.lock().unwrap().is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn chunk_prefetch_matches_sync_for_64_and_1024_tokens_and_handles_mismatch_and_bounds() {
        use std::io::Write;
        let dir = std::env::temp_dir().join(format!("vf-ple-chunk-prefetch-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("ple.bin");
        let layout = Layout::for_geometry(128, 32, 4).unwrap();
        let [w_bytes, s_bytes, b_bytes] = layout.row_bytes();
        let shard_rows = 16usize;
        let total_rows = ple::SHARDS * shard_rows;
        let payload_len = total_rows * (w_bytes + s_bytes + b_bytes);
        let payload: Vec<u8> = (0..payload_len).map(|i| ((i * 37 + 11) & 0xff) as u8).collect();
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&payload).unwrap();
        }

        let build_engine = |cache_bytes: usize| -> Box<EngramStreamEngine> {
            let mut builder = EngramStreamBuilder::new(cache_bytes);
            let shard = PinnedShard::open(&path).unwrap();
            let file = builder.files_mut().open(&shard, payload_len).unwrap();
            let mut ranges = Vec::with_capacity(ple::SHARDS * 3);
            let mut offset = 0usize;
            for _ in 0..ple::SHARDS {
                for bytes in [w_bytes, s_bytes, b_bytes] {
                    ranges.push(TensorRange {
                        file: file.clone(),
                        start: offset,
                        row_bytes: bytes,
                        rows: shard_rows,
                    });
                    offset += shard_rows * bytes;
                }
            }
            for layer_idx in [0usize, 1usize] {
                builder.add_layer(layer_idx, layout, shard_rows, ranges.clone().into_boxed_slice());
            }
            let engine = builder.finish().unwrap();
            engine.activate();
            engine
        };

        let mut sizes = [0i64; HEADS];
        let mut offsets = [0i64; HEADS];
        let per_head = (total_rows / HEADS) as i64;
        for h in 0..HEADS {
            sizes[h] = per_head;
            offsets[h] = (h as i64) * per_head;
        }
        let hash = ple::Hash::new_for_test([1000003, 2000029, 3000017], sizes, offsets);
        let eos = 248046u32;
        let to_bytes = |v: &[MaybeUninit<u8>]| -> Vec<u8> {
            v.iter().map(|b| unsafe { b.assume_init() }).collect()
        };

        let ref_engine = build_engine(0);
        let engine = build_engine(4 << 20);
        let init_hist = [eos, 99u32];

        // 1) Exact hit and byte-for-byte parity for chunk sizes 64 and 1024 via FFI prefetch_rows.
        for &len in &[64usize, 1024usize] {
            let tokens: Vec<u32> = (0..len).map(|i| ((i * 13 + 7) % 50000) as u32).collect();
            let mut ref_hist = init_hist;
            let mut ref_w = vec![MaybeUninit::uninit(); len * HEADS * w_bytes];
            let mut ref_s = vec![MaybeUninit::uninit(); len * HEADS * s_bytes];
            let mut ref_b = vec![MaybeUninit::uninit(); len * HEADS * b_bytes];
            ref_engine
                .pack_sync(
                    &ref_engine.layers[1],
                    &hash,
                    &tokens,
                    eos,
                    &mut ref_hist,
                    &mut ref_w,
                    &mut ref_s,
                    &mut ref_b,
                )
                .unwrap();

            let launched_before = engine.stats().prefetches_launched;
            let hits_before = engine.stats().prefetches_hit;
            let ctx_ptr = (&engine.contexts[1] as *const EngramLayerContext).cast::<c_void>();
            unsafe {
                prefetch_rows(
                    ctx_ptr,
                    &hash as *const Hash,
                    tokens.as_ptr(),
                    tokens.len(),
                    eos,
                    init_hist.as_ptr(),
                );
            }
            assert!(engine.layers[1].inflight.lock().unwrap().is_empty());
            assert_eq!(engine.layers[1].chunk_inflight.lock().unwrap().len(), 1);
            engine.wait_for_prefetches();
            assert_eq!(engine.stats().prefetches_launched, launched_before + 1);

            let preads_before = engine.stats().nocache_pread_calls;
            let mut got_hist = init_hist;
            let mut got_w = vec![MaybeUninit::uninit(); len * HEADS * w_bytes];
            let mut got_s = vec![MaybeUninit::uninit(); len * HEADS * s_bytes];
            let mut got_b = vec![MaybeUninit::uninit(); len * HEADS * b_bytes];
            engine
                .pack_with_prefetch(
                    &engine.layers[1],
                    &hash,
                    &tokens,
                    eos,
                    &mut got_hist,
                    &mut got_w,
                    &mut got_s,
                    &mut got_b,
                )
                .unwrap();
            assert_eq!(engine.stats().nocache_pread_calls, preads_before);
            assert_eq!(engine.stats().prefetches_hit, hits_before + 1);
            assert!(engine.layers[1].chunk_inflight.lock().unwrap().is_empty());
            assert_eq!(got_hist, ref_hist);
            assert_eq!(to_bytes(&got_w), to_bytes(&ref_w));
            assert_eq!(to_bytes(&got_s), to_bytes(&ref_s));
            assert_eq!(to_bytes(&got_b), to_bytes(&ref_b));
        }

        // 2) Token mismatch falls back cleanly at 0-ULP without dropping unrelated sibling slots.
        let prefetched_tokens: Vec<u32> = (0..64u32).map(|i| i + 10).collect();
        let sibling_tokens: Vec<u32> = (0..64u32).map(|i| i + 2000).collect();
        let sibling_hist = [11u32, 22u32];
        let mut actual_tokens = prefetched_tokens.clone();
        actual_tokens[31] = 999_999;
        let mut ref_hist = init_hist;
        let mut ref_w = vec![MaybeUninit::uninit(); 64 * HEADS * w_bytes];
        let mut ref_s = vec![MaybeUninit::uninit(); 64 * HEADS * s_bytes];
        let mut ref_b = vec![MaybeUninit::uninit(); 64 * HEADS * b_bytes];
        ref_engine
            .pack_sync(
                &ref_engine.layers[0],
                &hash,
                &actual_tokens,
                eos,
                &mut ref_hist,
                &mut ref_w,
                &mut ref_s,
                &mut ref_b,
            )
            .unwrap();
        engine.prefetch_chunk_async(
            engine.layers[0].clone(),
            &hash,
            &prefetched_tokens,
            eos,
            init_hist,
        );
        engine.prefetch_chunk_async(
            engine.layers[0].clone(),
            &hash,
            &sibling_tokens,
            eos,
            sibling_hist,
        );
        engine.wait_for_prefetches();
        let hits_before = engine.stats().prefetches_hit;
        let mut got_hist = init_hist;
        let mut got_w = vec![MaybeUninit::uninit(); 64 * HEADS * w_bytes];
        let mut got_s = vec![MaybeUninit::uninit(); 64 * HEADS * s_bytes];
        let mut got_b = vec![MaybeUninit::uninit(); 64 * HEADS * b_bytes];
        engine
            .pack_with_prefetch(
                &engine.layers[0],
                &hash,
                &actual_tokens,
                eos,
                &mut got_hist,
                &mut got_w,
                &mut got_s,
                &mut got_b,
            )
            .unwrap();
        assert_eq!(engine.stats().prefetches_hit, hits_before);
        assert_eq!(engine.layers[0].chunk_inflight.lock().unwrap().len(), 2);
        engine.layers[0].chunk_inflight.lock().unwrap().clear();
        assert_eq!(got_hist, ref_hist);
        assert_eq!(to_bytes(&got_w), to_bytes(&ref_w));
        assert_eq!(to_bytes(&got_s), to_bytes(&ref_s));
        assert_eq!(to_bytes(&got_b), to_bytes(&ref_b));

        // 3) <= 16 keeps the decode fast path, and > 8192 is safely ignored without panic.
        let small: Vec<u32> = (0..16u32).map(|i| i + 5000).collect();
        let ctx0 = (&engine.contexts[0] as *const EngramLayerContext).cast::<c_void>();
        unsafe {
            prefetch_rows(
                ctx0,
                &hash as *const Hash,
                small.as_ptr(),
                small.len(),
                eos,
                init_hist.as_ptr(),
            );
        }
        assert!(engine.layers[0].chunk_inflight.lock().unwrap().is_empty());
        assert_eq!(engine.layers[0].inflight.lock().unwrap().len(), 1);
        engine.wait_for_prefetches();

        let oversized: Vec<u32> = (0..(MAX_CHUNK_PREFETCH_TOKENS + 1) as u32).collect();
        let launched_before = engine.stats().prefetches_launched;
        unsafe {
            prefetch_rows(
                ctx0,
                &hash as *const Hash,
                oversized.as_ptr(),
                oversized.len(),
                eos,
                init_hist.as_ptr(),
            );
        }
        assert_eq!(engine.stats().prefetches_launched, launched_before);
        assert!(engine.layers[0].chunk_inflight.lock().unwrap().is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn chunk_prefetch_cross_chunk_multi_lane_and_prefix_reuse_match_sync() {
        use std::io::Write;
        let dir = std::env::temp_dir().join(format!("vf-ple-chunk-r2-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("ple.bin");
        let layout = Layout::for_geometry(128, 32, 4).unwrap();
        let [w_bytes, s_bytes, b_bytes] = layout.row_bytes();
        let shard_rows = 16usize;
        let total_rows = ple::SHARDS * shard_rows;
        let payload_len = total_rows * (w_bytes + s_bytes + b_bytes);
        let payload: Vec<u8> = (0..payload_len).map(|i| ((i * 41 + 9) & 0xff) as u8).collect();
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&payload).unwrap();
        }
        let build_engine = |cache_bytes: usize| -> Box<EngramStreamEngine> {
            let mut builder = EngramStreamBuilder::new(cache_bytes);
            let shard = PinnedShard::open(&path).unwrap();
            let file = builder.files_mut().open(&shard, payload_len).unwrap();
            let mut ranges = Vec::with_capacity(ple::SHARDS * 3);
            let mut offset = 0usize;
            for _ in 0..ple::SHARDS {
                for bytes in [w_bytes, s_bytes, b_bytes] {
                    ranges.push(TensorRange {
                        file: file.clone(),
                        start: offset,
                        row_bytes: bytes,
                        rows: shard_rows,
                    });
                    offset += shard_rows * bytes;
                }
            }
            builder.add_layer(2, layout, shard_rows, ranges.into_boxed_slice());
            let engine = builder.finish().unwrap();
            engine.activate();
            engine
        };
        let mut sizes = [0i64; HEADS];
        let mut offsets = [0i64; HEADS];
        let per_head = (total_rows / HEADS) as i64;
        for h in 0..HEADS {
            sizes[h] = per_head;
            offsets[h] = (h as i64) * per_head;
        }
        let hash = ple::Hash::new_for_test([1000003, 2000029, 3000017], sizes, offsets);
        let eos = 248046u32;
        let to_bytes = |v: &[MaybeUninit<u8>]| -> Vec<u8> {
            v.iter().map(|b| unsafe { b.assume_init() }).collect()
        };

        let ref_engine = build_engine(0);
        let engine = build_engine(0);

        // 1) Multi-chunk streaming (4 chunks x 64 tokens): chunk c prefetches c+1 -> >= 3 hits.
        let chunks: Vec<Vec<u32>> = (0..4)
            .map(|c| (0..64).map(|i| (c * 100 + i + 1) as u32).collect())
            .collect();
        let mut ref_hist = [eos, eos];
        let mut got_hist = [eos, eos];
        let hits_start = engine.stats().prefetches_hit;
        for idx in 0..chunks.len() {
            let mut ref_w = vec![MaybeUninit::uninit(); 64 * HEADS * w_bytes];
            let mut ref_s = vec![MaybeUninit::uninit(); 64 * HEADS * s_bytes];
            let mut ref_b = vec![MaybeUninit::uninit(); 64 * HEADS * b_bytes];
            ref_engine
                .pack_sync(
                    &ref_engine.layers[0],
                    &hash,
                    &chunks[idx],
                    eos,
                    &mut ref_hist,
                    &mut ref_w,
                    &mut ref_s,
                    &mut ref_b,
                )
                .unwrap();

            let mut got_w = vec![MaybeUninit::uninit(); 64 * HEADS * w_bytes];
            let mut got_s = vec![MaybeUninit::uninit(); 64 * HEADS * s_bytes];
            let mut got_b = vec![MaybeUninit::uninit(); 64 * HEADS * b_bytes];
            engine
                .pack_with_prefetch(
                    &engine.layers[0],
                    &hash,
                    &chunks[idx],
                    eos,
                    &mut got_hist,
                    &mut got_w,
                    &mut got_s,
                    &mut got_b,
                )
                .unwrap();
            assert_eq!(got_hist, ref_hist);
            assert_eq!(to_bytes(&got_w), to_bytes(&ref_w));
            assert_eq!(to_bytes(&got_s), to_bytes(&ref_s));
            assert_eq!(to_bytes(&got_b), to_bytes(&ref_b));
            if idx + 1 < chunks.len() {
                engine.prefetch_chunk_async(
                    engine.layers[0].clone(),
                    &hash,
                    &chunks[idx + 1],
                    eos,
                    got_hist,
                );
                engine.wait_for_prefetches();
            }
        }
        assert!(engine.stats().prefetches_hit - hits_start >= 3);

        // 2) W=4 concurrent slots do not overwrite each other -> all 4 hit with 0 fallback preads.
        let lane_hists = [[eos, 1u32], [eos, 2u32], [eos, 3u32], [eos, 4u32]];
        let lane_tokens: Vec<Vec<u32>> = (0..4)
            .map(|lane| (0..48).map(|i| (lane * 500 + i + 10) as u32).collect())
            .collect();
        for (tokens, &hist) in lane_tokens.iter().zip(&lane_hists) {
            engine.prefetch_chunk_async(engine.layers[0].clone(), &hash, tokens, eos, hist);
        }
        assert_eq!(engine.layers[0].chunk_inflight.lock().unwrap().len(), 4);
        engine.wait_for_prefetches();
        let preads_before = engine.stats().nocache_pread_calls;
        let hits_before = engine.stats().prefetches_hit;
        for (tokens, &hist) in lane_tokens.iter().zip(&lane_hists) {
            let mut rh = hist;
            let mut rw = vec![MaybeUninit::uninit(); 48 * HEADS * w_bytes];
            let mut rs = vec![MaybeUninit::uninit(); 48 * HEADS * s_bytes];
            let mut rb = vec![MaybeUninit::uninit(); 48 * HEADS * b_bytes];
            ref_engine
                .pack_sync(&ref_engine.layers[0], &hash, tokens, eos, &mut rh, &mut rw, &mut rs, &mut rb)
                .unwrap();

            let mut gh = hist;
            let mut gw = vec![MaybeUninit::uninit(); 48 * HEADS * w_bytes];
            let mut gs = vec![MaybeUninit::uninit(); 48 * HEADS * s_bytes];
            let mut gb = vec![MaybeUninit::uninit(); 48 * HEADS * b_bytes];
            engine
                .pack_with_prefetch(
                    &engine.layers[0], &hash, tokens, eos, &mut gh, &mut gw, &mut gs, &mut gb,
                )
                .unwrap();
            assert_eq!(gh, rh);
            assert_eq!(to_bytes(&gw), to_bytes(&rw));
            assert_eq!(to_bytes(&gs), to_bytes(&rs));
            assert_eq!(to_bytes(&gb), to_bytes(&rb));
        }
        assert_eq!(engine.stats().nocache_pread_calls, preads_before);
        assert_eq!(engine.stats().prefetches_hit, hits_before + 4);

        // 3) Prefix reuse: shorter consumer (0 preads) and longer consumer (tail-only read).
        let base_tokens: Vec<u32> = (0..64).map(|i| i + 9000).collect();
        let shorter = &base_tokens[..40];
        let mut longer = base_tokens.clone();
        longer.extend((0..24).map(|i| i + 9500));
        let hist_short = [77u32, 88u32];
        let hist_long = [99u32, 111u32];

        engine.prefetch_chunk_async(engine.layers[0].clone(), &hash, &base_tokens, eos, hist_short);
        engine.prefetch_chunk_async(engine.layers[0].clone(), &hash, &base_tokens, eos, hist_long);
        engine.wait_for_prefetches();

        let preads_before = engine.stats().nocache_pread_calls;
        let hits_before = engine.stats().prefetches_hit;
        let mut rhs = hist_short;
        let mut rws = vec![MaybeUninit::uninit(); shorter.len() * HEADS * w_bytes];
        let mut rss = vec![MaybeUninit::uninit(); shorter.len() * HEADS * s_bytes];
        let mut rbs = vec![MaybeUninit::uninit(); shorter.len() * HEADS * b_bytes];
        ref_engine
            .pack_sync(&ref_engine.layers[0], &hash, shorter, eos, &mut rhs, &mut rws, &mut rss, &mut rbs)
            .unwrap();
        let mut ghs = hist_short;
        let mut gws = vec![MaybeUninit::uninit(); shorter.len() * HEADS * w_bytes];
        let mut gss = vec![MaybeUninit::uninit(); shorter.len() * HEADS * s_bytes];
        let mut gbs = vec![MaybeUninit::uninit(); shorter.len() * HEADS * b_bytes];
        engine
            .pack_with_prefetch(
                &engine.layers[0], &hash, shorter, eos, &mut ghs, &mut gws, &mut gss, &mut gbs,
            )
            .unwrap();
        assert_eq!(engine.stats().nocache_pread_calls, preads_before);
        assert_eq!(engine.stats().prefetches_hit, hits_before + 1);
        assert_eq!(ghs, rhs);
        assert_eq!(to_bytes(&gws), to_bytes(&rws));
        assert_eq!(to_bytes(&gss), to_bytes(&rss));
        assert_eq!(to_bytes(&gbs), to_bytes(&rbs));

        let mut rhl = hist_long;
        let mut rwl = vec![MaybeUninit::uninit(); longer.len() * HEADS * w_bytes];
        let mut rsl = vec![MaybeUninit::uninit(); longer.len() * HEADS * s_bytes];
        let mut rbl = vec![MaybeUninit::uninit(); longer.len() * HEADS * b_bytes];
        ref_engine
            .pack_sync(&ref_engine.layers[0], &hash, &longer, eos, &mut rhl, &mut rwl, &mut rsl, &mut rbl)
            .unwrap();
        let mut ghl = hist_long;
        let mut gwl = vec![MaybeUninit::uninit(); longer.len() * HEADS * w_bytes];
        let mut gsl = vec![MaybeUninit::uninit(); longer.len() * HEADS * s_bytes];
        let mut gbl = vec![MaybeUninit::uninit(); longer.len() * HEADS * b_bytes];
        engine
            .pack_with_prefetch(
                &engine.layers[0], &hash, &longer, eos, &mut ghl, &mut gwl, &mut gsl, &mut gbl,
            )
            .unwrap();
        assert_eq!(engine.stats().prefetches_hit, hits_before + 2);
        assert_eq!(ghl, rhl);
        assert_eq!(to_bytes(&gwl), to_bytes(&rwl));
        assert_eq!(to_bytes(&gsl), to_bytes(&rsl));
        assert_eq!(to_bytes(&gbl), to_bytes(&rbl));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
