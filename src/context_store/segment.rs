//! On-disk v2 format, little-endian. Page zero identifies the segment and the
//! start of its directory. Each directory page precedes one padded payload
//! and one commit page. Recovery can skip payloads using directory lengths.
//! The commit authenticates the directory (including the payload digest).

use super::crypto::{self, EphemeralColdPolicy, SegmentCrypto};
use super::key::{BlockKey, PayloadKind, RecordId};
use super::memory::MemoryRecord;
use super::residency::Singleflight;
use crate::quantize::writer::{self, FileLock};
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File, OpenOptions};
use std::io::{self, IoSlice};
use std::mem::MaybeUninit;
use std::ops::{Deref, DerefMut};
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{
    AtomicBool, AtomicU64,
    Ordering::{Acquire, Relaxed, Release},
};
use std::sync::{Arc, Mutex, OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard, Weak};
use std::time::Instant;

pub const PAGE_BYTES: usize = 16 * 1024;
pub const CELL_BYTES: usize = 4 * PAGE_BYTES;
pub const SEGMENT_BYTES: u64 = 256 * 1024 * 1024;
pub const MAX_PAYLOAD_BYTES: usize = SEGMENT_BYTES as usize - 3 * PAGE_BYTES;
pub(crate) const PAGE: u64 = PAGE_BYTES as u64;
pub(crate) const MAX_BATCH_RECORDS: usize = 128;

const SEGMENT_MAGIC: &[u8; 8] = b"VFCTXSEG";
const ENTRY_MAGIC: &[u8; 8] = b"VFCTXENT";
const COMMIT_MAGIC: &[u8; 8] = b"VFCTXEND";
const VERSION: u64 = 2;
const CELL_COUNT_OFFSET: usize = 96;
const CELL_DIGESTS_OFFSET: usize = CELL_COUNT_OFFSET + size_of::<u64>();
const DIGEST_BYTES: usize = 32;
const CELL_READ_WORKERS: usize = 8;
const MAX_CELLS: usize = (PAGE_BYTES - CELL_DIGESTS_OFFSET) / DIGEST_BYTES;

fn hot_length(length: usize, cell_count: usize) -> Option<usize> {
    if length == 0 || length > MAX_PAYLOAD_BYTES || cell_count > MAX_CELLS {
        return None;
    }
    if cell_count == 0 {
        return Some(length);
    }
    let hot = length.checked_sub(cell_count * CELL_BYTES)?;
    (hot > 0 && hot.is_multiple_of(PAGE_BYTES)).then_some(hot)
}

pub(super) fn valid_layout(length: usize, cell_count: usize) -> bool {
    hot_length(length, cell_count).is_some()
}

#[repr(C, align(16384))]
#[derive(Clone)]
struct Page([u8; PAGE_BYTES]);

impl Page {
    fn zero() -> Self {
        Self([0; PAGE_BYTES])
    }
}

/// A verified payload with a page-aligned backing allocation.
#[derive(Debug)]
pub struct Payload {
    pages: AlignedPages,
    length: usize,
}

impl Payload {
    pub(super) fn padded_bytes(&self) -> &[u8] {
        self.pages.bytes()
    }

    /// A page-aligned copy of `bytes`.
    pub(super) fn copied(bytes: &[u8]) -> Self {
        Self {
            pages: AlignedPages::from_bytes(bytes),
            length: bytes.len(),
        }
    }

    /// A page-aligned copy of `bytes`, or `None` when the allocation fails.
    pub(super) fn try_copied(bytes: &[u8]) -> Option<Self> {
        Some(Self {
            pages: AlignedPages::try_from_bytes(bytes)?,
            length: bytes.len(),
        })
    }
}

impl AsRef<[u8]> for Payload {
    fn as_ref(&self) -> &[u8] {
        &self.pages.bytes()[..self.length]
    }
}

pub(super) struct AlignedPages(Box<[Page]>);

impl std::fmt::Debug for AlignedPages {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AlignedPages")
            .field("pages", &self.0.len())
            .finish()
    }
}

impl AlignedPages {
    pub fn new(bytes: usize) -> Self {
        assert!(bytes.is_multiple_of(PAGE_BYTES));
        // SAFETY: Page contains only bytes and is valid when zeroed.
        Self(unsafe { Box::<[Page]>::new_zeroed_slice(bytes / PAGE_BYTES).assume_init() })
    }

    /// Allocate unzeroed pages, copy `bytes`, and zero only the trailing alignment padding.
    pub fn from_bytes(bytes: &[u8]) -> Self {
        let total = padded(bytes.len()).max(PAGE_BYTES);
        let count = total / PAGE_BYTES;
        let layout = std::alloc::Layout::array::<Page>(count).expect("aligned page layout");
        // SAFETY: layout is nonzero. Every byte in 0..total is initialized before exposing slices.
        let raw = unsafe { std::alloc::alloc(layout) };
        if raw.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        unsafe {
            if !bytes.is_empty() {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), raw, bytes.len());
            }
            if total > bytes.len() {
                std::ptr::write_bytes(raw.add(bytes.len()), 0, total - bytes.len());
            }
            Self(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
                raw.cast::<Page>(),
                count,
            )))
        }
    }

    /// Like [`Self::from_bytes`], returning `None` when the allocation fails.
    pub fn try_from_bytes(bytes: &[u8]) -> Option<Self> {
        let total = padded(bytes.len()).max(PAGE_BYTES);
        let count = total / PAGE_BYTES;
        let layout = std::alloc::Layout::array::<Page>(count).ok()?;
        // SAFETY: layout is nonzero. Every byte in 0..total is initialized before exposing slices.
        let raw = unsafe { std::alloc::alloc(layout) };
        if raw.is_null() {
            return None;
        }
        unsafe {
            if !bytes.is_empty() {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), raw, bytes.len());
            }
            if total > bytes.len() {
                std::ptr::write_bytes(raw.add(bytes.len()), 0, total - bytes.len());
            }
            Some(Self(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
                raw.cast::<Page>(),
                count,
            ))))
        }
    }

    /// Allocate unzeroed pages and populate every byte through `fill` before returning.
    ///
    /// # Safety
    /// When `fill` returns `Ok(())`, it must have initialized every byte of its slice.
    unsafe fn read_with(
        bytes: usize,
        fill: impl FnOnce(&mut [MaybeUninit<u8>]) -> io::Result<()>,
    ) -> io::Result<Self> {
        assert!(bytes.is_multiple_of(PAGE_BYTES) && bytes > 0);
        let count = bytes / PAGE_BYTES;
        let mut pages = Box::<[Page]>::new_uninit_slice(count);
        // SAFETY: Page is padding-free with size PAGE_BYTES and MaybeUninit<u8> allows uninit bytes.
        let view = unsafe {
            std::slice::from_raw_parts_mut(pages.as_mut_ptr().cast::<MaybeUninit<u8>>(), bytes)
        };
        fill(view)?;
        // SAFETY: caller guarantees a successful `fill` initialized all `bytes` bytes of `pages`.
        Ok(Self(unsafe { pages.assume_init() }))
    }

    pub fn bytes(&self) -> &[u8] {
        // SAFETY: Page is exactly PAGE_BYTES bytes with no padding.
        unsafe { std::slice::from_raw_parts(self.0.as_ptr().cast(), self.0.len() * PAGE_BYTES) }
    }

    pub fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: Page is padding-free and the allocation is uniquely borrowed.
        unsafe {
            std::slice::from_raw_parts_mut(self.0.as_mut_ptr().cast(), self.0.len() * PAGE_BYTES)
        }
    }
}

pub(super) fn padded(bytes: usize) -> usize {
    bytes.div_ceil(PAGE_BYTES) * PAGE_BYTES
}

fn number(bytes: &[u8], start: usize) -> u64 {
    u64::from_le_bytes(bytes[start..start + 8].try_into().unwrap())
}

fn put_number(bytes: &mut [u8], start: usize, value: u64) {
    bytes[start..start + 8].copy_from_slice(&value.to_le_bytes());
}

fn corrupt(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn exact_at(
    mut offset: u64,
    mut call: impl FnMut(u64, usize) -> io::Result<Option<usize>>,
) -> io::Result<()> {
    let mut consumed = 0;
    loop {
        match call(offset, consumed) {
            Ok(None) => return Ok(()),
            Ok(Some(0)) => return Err(io::Error::from(io::ErrorKind::UnexpectedEof)),
            Ok(Some(bytes)) => {
                if !bytes.is_multiple_of(PAGE_BYTES) {
                    return Err(io::Error::from(io::ErrorKind::UnexpectedEof));
                }
                offset += bytes as u64;
                consumed += bytes;
            }
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
}

fn checked_io(result: isize) -> io::Result<Option<usize>> {
    if result < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(Some(result as usize))
}

// The destination may be uninitialized. A successful read initializes every byte.
fn read_small_at(file: &File, offset: u64, buffer: &mut [MaybeUninit<u8>]) -> io::Result<()> {
    exact_at(offset, |offset, consumed| {
        let remaining = &mut buffer[consumed..];
        if remaining.is_empty() {
            return Ok(None);
        }
        // SAFETY: the destination is writable and the file stays open during pread.
        checked_io(unsafe {
            libc::pread(
                file.as_raw_fd(),
                remaining.as_mut_ptr().cast(),
                remaining.len(),
                offset as i64,
            )
        })
    })
}

// The destination may be uninitialized. A successful read initializes every byte.
fn read_at(file: &File, offset: u64, buffer: &mut [MaybeUninit<u8>]) -> io::Result<()> {
    if buffer.len() <= 4 * 1024 * 1024 {
        return read_small_at(file, offset, buffer);
    }
    exact_at(offset, |offset, consumed| {
        if consumed == buffer.len() {
            return Ok(None);
        }
        let remaining = &mut buffer[consumed..];
        // Break large reads into a single vectored transfer with page-aligned lanes.
        let mut buffers: Vec<libc::iovec> = remaining
            .chunks_mut(4 * 1024 * 1024)
            .map(|chunk| libc::iovec {
                iov_base: chunk.as_mut_ptr().cast(),
                iov_len: chunk.len(),
            })
            .collect();
        // SAFETY: each iovec points into `remaining` which stays live for the duration of preadv.
        checked_io(unsafe {
            libc::preadv(
                file.as_raw_fd(),
                buffers.as_mut_ptr(),
                buffers.len() as i32,
                offset as i64,
            )
        })
    })
}

fn uninit_view(bytes: &mut [u8]) -> &mut [MaybeUninit<u8>] {
    // SAFETY: MaybeUninit<u8> has the same layout as u8. The reader only writes
    // initialized bytes and leaves all other bytes alone.
    unsafe { std::slice::from_raw_parts_mut(bytes.as_mut_ptr().cast(), bytes.len()) }
}

fn write_at(file: &File, offset: u64, mut buffers: &mut [IoSlice<'_>]) -> io::Result<()> {
    let mut advanced = 0;
    exact_at(offset, |offset, consumed| {
        IoSlice::advance_slices(&mut buffers, consumed - advanced);
        advanced = consumed;
        if buffers.is_empty() {
            return Ok(None);
        }
        // SAFETY: Darwin IoSlice has iovec ABI and all slices remain live.
        checked_io(unsafe {
            libc::pwritev(
                file.as_raw_fd(),
                buffers.as_ptr().cast(),
                buffers.len() as i32,
                offset as i64,
            )
        })
    })
}

#[derive(Clone, Copy, Debug, Default)]
pub struct DiskIo {
    pub written_bytes: u64,
    pub read_bytes: u64,
    pub write_nanos: u64,
    pub read_nanos: u64,
}

#[derive(Default)]
struct IoCounters {
    written_bytes: AtomicU64,
    read_bytes: AtomicU64,
    write_nanos: AtomicU64,
    read_nanos: AtomicU64,
}

impl IoCounters {
    fn snapshot(&self) -> DiskIo {
        DiskIo {
            written_bytes: self.written_bytes.load(Relaxed),
            read_bytes: self.read_bytes.load(Relaxed),
            write_nanos: self.write_nanos.load(Relaxed),
            read_nanos: self.read_nanos.load(Relaxed),
        }
    }
}

pub(super) struct SegmentFile {
    file: File,
    path: PathBuf,
    id: u64,
    crypto: Option<SegmentCrypto>,
    root: Arc<StoreRoot>,
    leases: AtomicU64,
}

impl SegmentFile {
    /// Create, size and stamp a new segment file. The caller registers it.
    fn create(root: Arc<StoreRoot>, id: u64, path: PathBuf, encrypted: bool) -> io::Result<Arc<Self>> {
        let crypto = if encrypted { Some(SegmentCrypto::new()?) } else { None };
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&path)?;
        let segment = Arc::new(Self {
            file,
            path,
            id,
            crypto,
            root,
            leases: AtomicU64::new(0),
        });
        let result = (|| {
            writer::nocache(&segment.file)?;
            segment.file.set_len(SEGMENT_BYTES)?;
            let mut page = Page::zero();
            page.0[..8].copy_from_slice(SEGMENT_MAGIC);
            put_number(&mut page.0, 8, VERSION);
            put_number(&mut page.0, 16, id);
            put_number(&mut page.0, 24, PAGE);
            let digest = segment.digest(&page.0[..32]);
            page.0[32..64].copy_from_slice(&digest);
            segment.transform(0, &mut page.0)?;
            segment.write(0, &mut [IoSlice::new(&page.0)])?;
            writer::full_sync(&segment.file)?;
            writer::full_sync(&segment.root.dir)
        })();
        if let Err(error) = result {
            let _ = fs::remove_file(&segment.path);
            return Err(error);
        }
        Ok(segment)
    }

    /// Write and sync the leading records that fit from `offset`. Return the
    /// end of the batch and its directory entries. The caller indexes them.
    fn write_batch(
        &self,
        offset: u64,
        records: &[WriteRecord<'_>],
    ) -> io::Result<(u64, Vec<DirectoryEntry>)> {
        #[cfg(test)]
        self.root.pass_write_gate();
        #[cfg(test)]
        self.root.check_failed_key(records)?;
        let mut end = offset;
        let mut entries = Vec::new();
        let mut headers = Vec::new();
        let mut encrypted = Vec::new();
        for record in records.iter().take(MAX_BATCH_RECORDS) {
            if end + record_extent(record) > SEGMENT_BYTES {
                break;
            }
            let hot_length = hot_length(record.length, record.cell_count)
                .expect("validated context write layout");
            let (hot, cells) = record.pages.split_at(padded(hot_length));
            let cell_digests: Box<[[u8; DIGEST_BYTES]]> =
                if record.cell_count >= 4 && rayon::current_thread_index().is_none() {
                    match cell_digest_pool(record.cell_count) {
                        Some(pool) => pool.install(|| {
                            use rayon::prelude::*;
                            cells
                                .par_chunks_exact(CELL_BYTES)
                                .enumerate()
                                .map(|(index, cell)| self.cell_digest(record.id.key, index, cell))
                                .collect::<Vec<_>>()
                                .into_boxed_slice()
                        }),
                        None => cells
                            .chunks_exact(CELL_BYTES)
                            .enumerate()
                            .map(|(index, cell)| self.cell_digest(record.id.key, index, cell))
                            .collect(),
                    }
                } else {
                    cells
                        .chunks_exact(CELL_BYTES)
                        .enumerate()
                        .map(|(index, cell)| self.cell_digest(record.id.key, index, cell))
                        .collect()
                };
            let entry = DirectoryEntry {
                id: record.id,
                offset: end,
                length: record.length,
                hot_length,
                hot_digest: self.digest(hot),
                cell_digests,
            };
            let (mut directory, mut commit) = entry.encode(self);
            if self.crypto.is_some() {
                let mut payload = AlignedPages::from_bytes(record.pages);
                self.transform(end, &mut directory.0)?;
                self.transform(end + PAGE, payload.bytes_mut())?;
                self.transform(entry.next() - PAGE, &mut commit.0)?;
                encrypted.push(payload);
            }
            end = entry.next();
            entries.push(entry);
            headers.push((directory, commit));
        }
        debug_assert!(!entries.is_empty());
        // Phase 1: write every directory page and payload, then barrier to stable storage
        // before any commit page is issued so power loss cannot commit torn payload bytes.
        for (index, (directory, _)) in headers.iter().enumerate() {
            let pages = encrypted
                .get(index)
                .map_or(records[index].pages, AlignedPages::bytes);
            self.write(
                entries[index].offset,
                &mut [IoSlice::new(&directory.0), IoSlice::new(pages)],
            )?;
        }
        writer::full_sync(&self.file)?;
        #[cfg(test)]
        self.root.after_payload_barrier()?;
        // Phase 2: write commit pages and barrier them to stable storage.
        for (index, (_, commit)) in headers.iter().enumerate() {
            self.write(entries[index].next() - PAGE, &mut [IoSlice::new(&commit.0)])?;
        }
        writer::full_sync(&self.file)?;
        Ok((end, entries))
    }

    /// Remove the file of a segment that never joined its set.
    fn discard(&self) {
        let _ = fs::remove_file(&self.path);
    }

    pub(super) fn has_leases(&self) -> bool {
        self.leases.load(Relaxed) != 0
    }

    fn digest(&self, bytes: &[u8]) -> [u8; 32] {
        match &self.crypto {
            Some(crypto) => crypto.digest(bytes),
            None => crypto::sha256(bytes),
        }
    }

    fn cell_digest(&self, key: BlockKey, index: usize, bytes: &[u8]) -> [u8; DIGEST_BYTES] {
        // Hash a fixed-size binding so the cell can stay in its aligned buffer.
        let mut binding = [0; 80];
        binding[..8].copy_from_slice(b"VFCTXCEL");
        binding[8..40].copy_from_slice(&key.0);
        binding[40..48].copy_from_slice(&(index as u64).to_le_bytes());
        binding[48..].copy_from_slice(&crypto::sha256(bytes));
        self.digest(&binding)
    }

    fn transform(&self, offset: u64, bytes: &mut [u8]) -> io::Result<()> {
        if let Some(crypto) = &self.crypto {
            crypto.apply(offset, bytes)?;
        }
        Ok(())
    }

    fn read(&self, offset: u64, bytes: &mut [u8]) -> io::Result<()> {
        self.read_uninit(offset, uninit_view(bytes))
    }

    fn read_uninit(&self, offset: u64, bytes: &mut [MaybeUninit<u8>]) -> io::Result<()> {
        let start = Instant::now();
        read_at(&self.file, offset, bytes)?;
        self.record_read(start, bytes.len());
        // SAFETY: read_at initialized every byte in `bytes`.
        let init = unsafe {
            std::slice::from_raw_parts_mut(bytes.as_mut_ptr().cast::<u8>(), bytes.len())
        };
        self.transform(offset, init)
    }

    fn record_read(&self, start: Instant, bytes: usize) {
        self.root
            .io
            .read_nanos
            .fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
        self.root
            .io
            .read_bytes
            .fetch_add(bytes as u64, Relaxed);
    }

    fn write(&self, offset: u64, buffers: &mut [IoSlice<'_>]) -> io::Result<()> {
        let bytes: usize = buffers.iter().map(|buffer| buffer.len()).sum();
        let start = Instant::now();
        write_at(&self.file, offset, buffers)?;
        self.root
            .io
            .write_nanos
            .fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
        self.root.io.written_bytes.fetch_add(bytes as u64, Relaxed);
        Ok(())
    }

    fn read_entry(
        &self,
        offset: u64,
        file_len: u64,
        page: &mut Page,
    ) -> io::Result<Option<DirectoryEntry>> {
        if offset + PAGE > file_len {
            return Ok(None);
        }
        self.read(offset, &mut page.0)?;
        if page.0.iter().all(|&byte| byte == 0) {
            return Ok(None);
        }
        if &page.0[..8] != ENTRY_MAGIC {
            return Err(corrupt("invalid context directory page"));
        }
        let kind = match page.0[40] {
            1 => PayloadKind::Attention,
            2 => PayloadKind::Anchor,
            _ => return Err(corrupt("unknown context payload kind")),
        };
        let length = usize::try_from(number(&page.0, 56))
            .map_err(|_| corrupt("context payload length out of range"))?;
        let cell_count = usize::try_from(number(&page.0, CELL_COUNT_OFFSET))
            .map_err(|_| corrupt("context cell count out of range"))?;
        let hot_length =
            hot_length(length, cell_count).ok_or_else(|| corrupt("invalid context cell layout"))?;
        let id = RecordId {
            key: BlockKey(page.0[8..40].try_into().unwrap()),
            kind,
            end: number(&page.0, 48),
        };
        let hot_digest = page.0[64..96].try_into().unwrap();
        let cells_end = CELL_DIGESTS_OFFSET + cell_count * DIGEST_BYTES;
        let cell_digests = page.0[CELL_DIGESTS_OFFSET..cells_end]
            .as_chunks::<DIGEST_BYTES>()
            .0
            .into();
        let entry = DirectoryEntry {
            id,
            offset,
            length,
            hot_length,
            hot_digest,
            cell_digests,
        };
        if entry.next() > file_len {
            return Err(corrupt("context record has no complete commit page"));
        }
        let directory_digest = self.digest(&page.0);
        self.read(entry.next() - PAGE, &mut page.0)?;
        if &page.0[..8] != COMMIT_MAGIC
            || number(&page.0, 8) != self.id
            || number(&page.0, 16) != offset
            || page.0[24..56] != directory_digest
        {
            return Err(corrupt("invalid context commit page"));
        }
        Ok(Some(entry))
    }

    fn verify_hot(&self, entry: &DirectoryEntry, bytes: &[u8]) -> io::Result<()> {
        if self.digest(bytes) != entry.hot_digest {
            return Err(corrupt("context hot payload checksum mismatch"));
        }
        Ok(())
    }

    fn verify_cell(&self, entry: &DirectoryEntry, index: usize, bytes: &[u8]) -> io::Result<()> {
        if self.cell_digest(entry.id.key, index, bytes) != entry.cell_digests[index] {
            return Err(corrupt("context cell checksum mismatch"));
        }
        Ok(())
    }

    fn read_hot(&self, entry: &DirectoryEntry) -> io::Result<Payload> {
        // SAFETY: read_uninit initializes the entire buffer on Ok(()).
        let pages = unsafe {
            AlignedPages::read_with(padded(entry.hot_length), |buf| {
                self.read_uninit(entry.offset + PAGE, buf)
            })
        }?;
        self.verify_hot(entry, pages.bytes())?;
        Ok(Payload {
            pages,
            length: entry.hot_length,
        })
    }

    fn read_cell(&self, entry: &DirectoryEntry, index: usize) -> io::Result<Payload> {
        // SAFETY: read_cell_into initializes the entire CELL_BYTES slice on Ok(()).
        let pages = unsafe {
            AlignedPages::read_with(CELL_BYTES, |buf| {
                self.read_cell_into(entry, index, buf)
            })
        }?;
        Ok(Payload {
            pages,
            length: CELL_BYTES,
        })
    }

    fn read_cell_into(
        &self,
        entry: &DirectoryEntry,
        index: usize,
        dst: &mut [MaybeUninit<u8>],
    ) -> io::Result<()> {
        if index >= entry.cell_digests.len() || dst.len() != CELL_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid context cell index or destination size",
            ));
        }
        let offset = entry.offset + PAGE + (entry.hot_length + index * CELL_BYTES) as u64;
        let read = |buffer: &mut [MaybeUninit<u8>]| -> io::Result<()> {
            let start = Instant::now();
            read_small_at(&self.file, offset, buffer)?;
            self.record_read(start, buffer.len());
            // SAFETY: read_small_at initialized the entire destination.
            let bytes = unsafe {
                std::slice::from_raw_parts_mut(buffer.as_mut_ptr().cast::<u8>(), buffer.len())
            };
            self.transform(offset, bytes)?;
            self.verify_cell(entry, index, bytes)
        };
        if (dst.as_ptr() as usize).is_multiple_of(PAGE_BYTES) {
            return read(dst);
        }

        thread_local! {
            static CELL_SCRATCH: RefCell<AlignedPages> = RefCell::new(AlignedPages::new(CELL_BYTES));
        }
        CELL_SCRATCH.with(|scratch| {
            let mut scratch = scratch.borrow_mut();
            let aligned = uninit_view(scratch.bytes_mut());
            read(aligned)?;
            dst.copy_from_slice(aligned);
            Ok(())
        })
    }

    fn read_payload(&self, entry: &DirectoryEntry) -> io::Result<Payload> {
        if entry.cell_digests.is_empty() {
            return self.read_hot(entry);
        }
        // SAFETY: read_uninit initializes all entry.length bytes on Ok(()).
        let pages = unsafe {
            AlignedPages::read_with(entry.length, |buf| {
                self.read_uninit(entry.offset + PAGE, buf)
            })
        }?;
        let (hot, cells) = pages.bytes().split_at(entry.hot_length);
        self.verify_hot(entry, hot)?;
        let cell_count = entry.cell_digests.len();
        if cell_count >= 4 && rayon::current_thread_index().is_none() {
            if let Some(pool) = cell_digest_pool(cell_count) {
                use rayon::prelude::*;
                pool.install(|| {
                    cells
                        .par_chunks_exact(CELL_BYTES)
                        .enumerate()
                        .try_for_each(|(index, cell)| self.verify_cell(entry, index, cell))
                })?;
            } else {
                for (index, cell) in cells.chunks_exact(CELL_BYTES).enumerate() {
                    self.verify_cell(entry, index, cell)?;
                }
            }
        } else {
            for (index, cell) in cells.chunks_exact(CELL_BYTES).enumerate() {
                self.verify_cell(entry, index, cell)?;
            }
        }
        Ok(Payload {
            pages,
            length: entry.length,
        })
    }
}

struct DirectoryEntry {
    id: RecordId,
    offset: u64,
    length: usize,
    hot_length: usize,
    hot_digest: [u8; DIGEST_BYTES],
    cell_digests: Box<[[u8; DIGEST_BYTES]]>,
}

impl DirectoryEntry {
    fn next(&self) -> u64 {
        self.offset + padded(self.length) as u64 + 2 * PAGE
    }

    fn encode(&self, segment: &SegmentFile) -> (Page, Page) {
        let mut directory = Page::zero();
        directory.0[..8].copy_from_slice(ENTRY_MAGIC);
        directory.0[8..40].copy_from_slice(&self.id.key.0);
        directory.0[40] = self.id.kind as u8;
        put_number(&mut directory.0, 48, self.id.end);
        put_number(&mut directory.0, 56, self.length as u64);
        directory.0[64..96].copy_from_slice(&self.hot_digest);
        put_number(
            &mut directory.0,
            CELL_COUNT_OFFSET,
            self.cell_digests.len() as u64,
        );
        for (slot, digest) in directory.0[CELL_DIGESTS_OFFSET..]
            .chunks_exact_mut(DIGEST_BYTES)
            .zip(self.cell_digests.iter())
        {
            slot.copy_from_slice(digest);
        }

        let mut commit = Page::zero();
        commit.0[..8].copy_from_slice(COMMIT_MAGIC);
        put_number(&mut commit.0, 8, segment.id);
        put_number(&mut commit.0, 16, self.offset);
        commit.0[24..56].copy_from_slice(&segment.digest(&directory.0));
        (directory, commit)
    }
}

pub(super) struct IndexedBlock {
    pub segment: Arc<SegmentFile>,
    entry: DirectoryEntry,
    pub last_use: AtomicU64,
    invalidated: AtomicBool,
}

impl IndexedBlock {
    pub(super) fn segment_id(&self) -> u64 {
        self.segment.id
    }

    pub(super) fn id(&self) -> RecordId {
        self.entry.id
    }

    pub(super) fn extent(&self) -> u64 {
        self.entry.next() - self.entry.offset
    }

    pub(super) fn read(&self) -> io::Result<Payload> {
        self.segment.read_payload(&self.entry)
    }

    pub(super) fn cell_count(&self) -> usize {
        self.entry.cell_digests.len()
    }
}

/// A durable lease pins its segment through GC. An ephemeral lease is
/// revoked when its connection closes.
#[derive(Clone)]
pub struct BlockLease(LeaseSource);

#[derive(Clone)]
enum LeaseSource {
    Durable(SegmentPin),
    Ephemeral {
        id: RecordId,
        target: EphemeralTarget,
        entry: Weak<IndexedBlock>,
    },
    /// A record of a memory store. The lease keeps its bytes alive after eviction.
    Memory { scope: u64, record: Arc<MemoryRecord> },
}

struct SegmentPin(Arc<IndexedBlock>);

impl SegmentPin {
    fn new(entry: &Arc<IndexedBlock>) -> Self {
        entry.segment.leases.fetch_add(1, Relaxed);
        Self(Arc::clone(entry))
    }
}

impl Clone for SegmentPin {
    fn clone(&self) -> Self {
        Self::new(&self.0)
    }
}

impl Drop for SegmentPin {
    fn drop(&mut self) {
        self.0.segment.leases.fetch_sub(1, Relaxed);
    }
}

pub struct CellReadRequest<'a> {
    pub lease: &'a BlockLease,
    pub index: usize,
}

impl BlockLease {
    pub(super) fn memory(scope: u64, record: Arc<MemoryRecord>) -> Self {
        Self(LeaseSource::Memory { scope, record })
    }

    pub(super) fn memory_record(&self) -> Option<(u64, &Arc<MemoryRecord>)> {
        match &self.0 {
            LeaseSource::Memory { scope, record } => Some((*scope, record)),
            _ => None,
        }
    }

    /// The bytes of a live memory record, or an error once it was invalidated.
    fn memory_bytes(&self) -> Option<io::Result<(&[u8], &MemoryRecord)>> {
        let (_, record) = self.memory_record()?;
        Some(if record.invalidated.load(Acquire) {
            Err(corrupt("context record invalidated"))
        } else {
            Ok(((*record.payload).as_ref(), record.as_ref()))
        })
    }

    fn memory_cell(&self, index: usize) -> Option<io::Result<&[u8]>> {
        let result = self.memory_bytes()?.and_then(|(bytes, record)| {
            if index >= record.cell_count {
                return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid context cell index"));
            }
            let start = record.hot_length + index * CELL_BYTES;
            Ok(&bytes[start..start + CELL_BYTES])
        });
        Some(result)
    }

    pub fn id(&self) -> RecordId {
        match &self.0 {
            LeaseSource::Durable(pin) => pin.0.id(),
            LeaseSource::Ephemeral { id, .. } => *id,
            LeaseSource::Memory { record, .. } => record.id,
        }
    }

    fn with_entry<T>(&self, read: impl FnOnce(&IndexedBlock) -> io::Result<T>) -> io::Result<T> {
        let read_live = |entry: &IndexedBlock| {
            if entry.invalidated.load(Acquire) {
                return Err(corrupt("context record invalidated"));
            }
            let result = read(entry);
            if entry.invalidated.load(Acquire) {
                return Err(corrupt("context record invalidated"));
            }
            result
        };
        match &self.0 {
            LeaseSource::Durable(pin) => read_live(&pin.0),
            LeaseSource::Memory { .. } => Err(io::Error::other("a memory record has no segment entry")),
            LeaseSource::Ephemeral { target, entry, .. } => {
                // Disconnect takes the write lock before dropping the keys.
                let _live = target.set.read().unwrap();
                let disconnected =
                    || io::Error::new(io::ErrorKind::BrokenPipe, "ephemeral context disconnected");
                if target.closed.load(Acquire) {
                    return Err(disconnected());
                }
                let entry = entry
                    .upgrade()
                    .ok_or_else(|| corrupt("ephemeral record invalidated"))?;
                let result = read_live(&entry);
                if target.closed.load(Acquire) {
                    return Err(disconnected());
                }
                result
            }
        }
    }

    pub fn cell_count(&self) -> io::Result<usize> {
        if let Some(memory) = self.memory_bytes() {
            return memory.map(|(_, record)| record.cell_count);
        }
        self.with_entry(|entry| Ok(entry.cell_count()))
    }

    /// Read and verify the hot region. An unpaged record is entirely hot.
    pub fn read_hot(&self) -> io::Result<Payload> {
        if let Some(memory) = self.memory_bytes() {
            return memory.map(|(bytes, record)| Payload::copied(&bytes[..record.hot_length]));
        }
        self.with_entry(|entry| entry.segment.read_hot(&entry.entry))
    }

    /// Read and verify the complete serialized record.
    pub fn read(&self) -> io::Result<Payload> {
        if let Some(memory) = self.memory_bytes() {
            return memory.map(|(bytes, _)| Payload::copied(bytes));
        }
        self.with_entry(IndexedBlock::read)
    }

    /// Return one verified result per request in input order. Failed reads
    /// leave the results for other cells intact.
    pub fn read_cells_batch(requests: &[CellReadRequest<'_>]) -> Vec<io::Result<Payload>> {
        use rayon::prelude::*;

        match cell_read_pool(requests.len()) {
            Some(pool) => pool.install(|| requests.par_iter().map(read_cell).collect()),
            None => requests.iter().map(read_cell).collect(),
        }
    }

    pub(crate) fn read_cells_into(
        requests: &[CellReadRequest<'_>],
        outputs: Vec<&mut [MaybeUninit<u8>]>,
    ) -> Vec<io::Result<()>> {
        use rayon::prelude::*;

        assert_eq!(requests.len(), outputs.len());
        if requests.iter().any(|request| request.lease.memory_record().is_some()) {
            return requests
                .iter()
                .zip(outputs)
                .map(|(request, output)| match request.lease.memory_cell(request.index) {
                    Some(Ok(cell)) if output.len() == cell.len() => {
                        // SAFETY: MaybeUninit<u8> has the layout of u8 and the lengths match.
                        output.copy_from_slice(unsafe {
                            std::slice::from_raw_parts(cell.as_ptr().cast::<MaybeUninit<u8>>(), cell.len())
                        });
                        Ok(())
                    }
                    Some(Ok(_)) => Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid context cell destination size")),
                    Some(Err(error)) => Err(error),
                    None => request.lease.with_entry(|entry| {
                        entry.segment.read_cell_into(&entry.entry, request.index, output)
                    }),
                })
                .collect();
        }
        let mut jobs: Vec<_> = requests
            .iter()
            .zip(outputs)
            .enumerate()
            .map(|(order, (request, output))| {
                let location = request.lease.with_entry(|entry| {
                    let index = request.index.min(entry.cell_count());
                    let offset = entry.entry.offset + PAGE
                        + (entry.entry.hot_length + index * CELL_BYTES) as u64;
                    Ok((Arc::as_ptr(&entry.segment) as usize, offset))
                });
                (location.ok(), order, request, output)
            })
            .collect();
        jobs.sort_unstable_by_key(|job| (job.0, job.1));
        let read = |(_, order, request, output): (_, _, &CellReadRequest<'_>, _)| {
            let result = request.lease.with_entry(|entry| {
                entry.segment.read_cell_into(&entry.entry, request.index, output)
            });
            (order, result)
        };
        let mut results: Vec<_> = match cell_read_pool(jobs.len()) {
            Some(pool) => pool.install(|| jobs.into_par_iter().with_min_len(2).map(read).collect()),
            None => jobs.into_iter().map(read).collect(),
        };
        results.sort_unstable_by_key(|(order, _)| *order);
        results.into_iter().map(|(_, result)| result).collect()
    }
}

fn read_cell(request: &CellReadRequest<'_>) -> io::Result<Payload> {
    if let Some(cell) = request.lease.memory_cell(request.index) {
        return cell.map(Payload::copied);
    }
    request.lease.with_entry(|entry| entry.segment.read_cell(&entry.entry, request.index))
}

fn cell_read_pool(count: usize) -> Option<&'static rayon::ThreadPool> {
    static READERS: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    if count <= 1 {
        return None;
    }
    READERS
        .get_or_init(|| rayon::ThreadPoolBuilder::new().num_threads(CELL_READ_WORKERS).build().ok())
        .as_ref()
}

// Dedicated lock-free pool for pure cell hashing so digest workers never contend with cell_read_pool.
fn cell_digest_pool(count: usize) -> Option<&'static rayon::ThreadPool> {
    static DIGESTERS: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    if count <= 1 {
        return None;
    }
    DIGESTERS
        .get_or_init(|| rayon::ThreadPoolBuilder::new().num_threads(CELL_READ_WORKERS).build().ok())
        .as_ref()
}

pub(super) struct WriteRecord<'a> {
    pub id: RecordId,
    pub length: usize,
    pub cell_count: usize,
    pub pages: &'a [u8],
}

pub(super) struct SegmentSet {
    root: Arc<StoreRoot>,
    ephemeral_prefix: Option<String>,
    pub(super) segments: BTreeMap<u64, Arc<SegmentFile>>,
    pub(super) index: HashMap<BlockKey, Arc<IndexedBlock>>,
    pub(super) active: Option<(u64, u64)>,
    next_id: u64,
    pub(super) generation: u64,
}

struct StoreRoot {
    path: PathBuf,
    // The root lock also covers all connection-scoped ephemeral files.
    _lock: FileLock,
    dir: File,
    io: IoCounters,
    #[cfg(test)]
    write_gate: Mutex<Option<Arc<std::sync::Barrier>>>,
    #[cfg(test)]
    failed_key: Mutex<Option<BlockKey>>,
    #[cfg(test)]
    payload_barriers: AtomicU64,
    #[cfg(test)]
    fail_before_commit: AtomicBool,
}

#[cfg(test)]
impl StoreRoot {
    fn check_failed_key(&self, records: &[WriteRecord<'_>]) -> io::Result<()> {
        let failed = *self.failed_key.lock().unwrap();
        if records.iter().any(|record| Some(record.id.key) == failed) {
            return Err(io::Error::other("injected context write failure"));
        }
        Ok(())
    }

    fn pass_write_gate(&self) {
        let gate = self.write_gate.lock().unwrap().take();
        if let Some(gate) = gate {
            gate.wait();
            gate.wait();
        }
    }

    fn after_payload_barrier(&self) -> io::Result<()> {
        self.payload_barriers.fetch_add(1, Relaxed);
        if self.fail_before_commit.swap(false, Acquire) {
            return Err(io::Error::other("injected crash before commit write"));
        }
        Ok(())
    }
}

impl SegmentSet {
    fn new(root: Arc<StoreRoot>, ephemeral_prefix: Option<String>) -> Self {
        Self {
            root,
            ephemeral_prefix,
            segments: BTreeMap::new(),
            index: HashMap::new(),
            active: None,
            next_id: 0,
            generation: 0,
        }
    }

    fn index(&mut self, segment: &Arc<SegmentFile>, entry: DirectoryEntry) {
        self.index.insert(
            entry.id.key,
            Arc::new(IndexedBlock {
                segment: Arc::clone(segment),
                entry,
                last_use: AtomicU64::new(self.generation),
                invalidated: AtomicBool::new(false),
            }),
        );
    }

    fn path(&self, id: u64) -> PathBuf {
        let prefix = self.ephemeral_prefix.as_deref().unwrap_or("context");
        self.root.path.join(format!("{prefix}-{id:016x}.seg"))
    }

    /// Reserve the ID of the next segment file.
    fn reserve(&mut self) -> io::Result<NewSegment> {
        let id = self.next_id;
        self.next_id = id
            .checked_add(1)
            .ok_or_else(|| io::Error::other("segment ID exhausted"))?;
        Ok(NewSegment {
            root: Arc::clone(&self.root),
            id,
            path: self.path(id),
            encrypted: self.ephemeral_prefix.is_some(),
        })
    }

    /// Choose where a batch whose first record spans `extent` bytes goes.
    /// Take the active position when the record fits, or reserve a new
    /// segment. The active segment stays sealed until its batch is published.
    /// In particular, an encrypted segment must never reuse a CTR offset
    /// after a failed write.
    fn claim(&mut self, extent: u64) -> io::Result<Claim> {
        match self.active.take() {
            Some((id, offset)) if offset + extent <= SEGMENT_BYTES => {
                Ok(Claim::Active(Arc::clone(&self.segments[&id]), offset))
            }
            _ => self.reserve().map(Claim::New),
        }
    }

    /// Register a durable batch, index its records and reopen its segment.
    /// A new segment joins the set only after its first batch is durable.
    fn publish(&mut self, segment: &Arc<SegmentFile>, end: u64, entries: Vec<DirectoryEntry>) {
        self.segments.entry(segment.id).or_insert_with(|| Arc::clone(segment));
        self.active = Some((segment.id, end));
        for entry in entries {
            self.index(segment, entry);
        }
    }

    fn recover(&mut self, id: u64, path: PathBuf) -> io::Result<()> {
        let file = OpenOptions::new().read(true).write(true).open(&path)?;
        writer::nocache(&file)?;
        let segment = Arc::new(SegmentFile {
            file,
            path,
            id,
            crypto: None,
            root: Arc::clone(&self.root),
            leases: AtomicU64::new(0),
        });
        let actual_len = segment.file.metadata()?.len();
        let file_len = actual_len.min(SEGMENT_BYTES);
        let mut page = Page::zero();
        if file_len >= PAGE {
            segment.read(0, &mut page.0)?;
        }
        if &page.0[..8] != SEGMENT_MAGIC
            || number(&page.0, 8) != VERSION
            || number(&page.0, 16) != id
            || number(&page.0, 24) != PAGE
            || page.0[32..64] != segment.digest(&page.0[..32])
        {
            fs::remove_file(&segment.path)?;
            return Ok(());
        }

        let mut entries = Vec::new();
        let mut offset = PAGE;
        let mut truncate = actual_len > SEGMENT_BYTES || !file_len.is_multiple_of(PAGE);
        loop {
            match segment.read_entry(offset, file_len, &mut page) {
                Ok(Some(entry)) => {
                    offset = entry.next();
                    entries.push(entry);
                }
                Ok(None) => break,
                Err(error)
                    if matches!(
                        error.kind(),
                        io::ErrorKind::InvalidData | io::ErrorKind::UnexpectedEof
                    ) =>
                {
                    truncate = true;
                    break;
                }
                Err(error) => return Err(error),
            }
        }
        // A power loss may leave a complete trailer and a torn final hot region.
        // Cold cells are verified on demand so reopening keeps O(1) startup I/O.
        while let Some(entry) = entries.last() {
            match segment.read_hot(entry) {
                Ok(_) => break,
                Err(error)
                    if matches!(
                        error.kind(),
                        io::ErrorKind::InvalidData | io::ErrorKind::UnexpectedEof
                    ) =>
                {
                    offset = entries.pop().unwrap().offset;
                    truncate = true;
                }
                Err(error) => return Err(error),
            }
        }
        if truncate {
            segment.file.set_len(offset)?;
            writer::full_sync(&segment.file)?;
        }
        for entry in entries {
            self.index(&segment, entry);
        }
        self.segments.insert(id, segment);
        // Always append to a new generation after reopening.
        Ok(())
    }

    /// Append while holding the set. Collection uses this path.
    pub(super) fn append(&mut self, records: &[WriteRecord<'_>]) -> io::Result<()> {
        let mut remaining = records;
        while let Some(first) = remaining.first() {
            let (segment, offset, new) = self.claim(record_extent(first))?.open()?;
            let (end, entries) = segment.write_batch(offset, remaining).inspect_err(|_| {
                if new {
                    segment.discard();
                }
            })?;
            remaining = &remaining[entries.len()..];
            self.publish(&segment, end, entries);
        }
        Ok(())
    }

    fn invalidate(&mut self, key: BlockKey, leased: *const IndexedBlock) {
        if let std::collections::hash_map::Entry::Occupied(entry) = self.index.entry(key)
            && Arc::as_ptr(entry.get()) == leased
        {
            entry.get().invalidated.store(true, Release);
            entry.remove();
        }
    }

    pub(super) fn remove_segment(&mut self, id: u64) -> io::Result<()> {
        fs::remove_file(&self.segments[&id].path)?;
        self.segments.remove(&id);
        self.index.retain(|_, entry| entry.segment_id() != id);
        if self.active.is_some_and(|(active, _)| active == id) {
            self.active = None;
        }
        writer::full_sync(&self.root.dir)
    }

    /// The records of a capture batch that are not indexed yet, once each.
    /// Touch the indexed ones so collection keeps them.
    fn pending<'a>(&self, records: &[WriteRecord<'a>]) -> io::Result<Vec<WriteRecord<'a>>> {
        let mut unique = HashMap::with_capacity(records.len());
        let mut pending = Vec::new();
        for record in records {
            if let Some(existing) = self.index.get(&record.id.key) {
                if existing.id() != record.id || existing.cell_count() != record.cell_count {
                    return Err(corrupt("context key refers to a different record"));
                }
                existing.last_use.store(self.generation, Relaxed);
                continue;
            }
            let identity = (record.id, record.cell_count);
            match unique.insert(record.id.key, identity) {
                Some(other) if other != identity => {
                    return Err(corrupt("inconsistent context key in batch"));
                }
                Some(_) => {}
                None => pending.push(WriteRecord {
                    id: record.id,
                    length: record.length,
                    cell_count: record.cell_count,
                    pages: record.pages,
                }),
            }
        }
        Ok(pending)
    }
}

/// A reserved segment ID whose file does not exist yet.
struct NewSegment {
    root: Arc<StoreRoot>,
    id: u64,
    path: PathBuf,
    encrypted: bool,
}

impl NewSegment {
    fn create(self) -> io::Result<Arc<SegmentFile>> {
        SegmentFile::create(self.root, self.id, self.path, self.encrypted)
    }
}

enum Claim {
    Active(Arc<SegmentFile>, u64),
    New(NewSegment),
}

impl Claim {
    /// The segment, the batch offset and whether the segment is new. Create a
    /// new segment file here, outside the set lock.
    fn open(self) -> io::Result<(Arc<SegmentFile>, u64, bool)> {
        match self {
            Self::Active(segment, offset) => Ok((segment, offset, false)),
            Self::New(reserved) => Ok((reserved.create()?, PAGE, true)),
        }
    }
}

/// Append through short holds of a segment set that `lock` returns. The set
/// is held only to plan and publish each batch. Hashing, encryption, writes
/// and syncs run without it. The caller serializes the writers of the set.
/// A new segment whose first batch does not publish is removed.
fn append_unlocked<G: DerefMut<Target = SegmentSet>>(
    lock: impl Fn() -> io::Result<G>,
    records: &[WriteRecord<'_>],
) -> io::Result<()> {
    let pending = lock()?.pending(records)?;
    let mut remaining = pending.as_slice();
    while let Some(first) = remaining.first() {
        let claim = lock()?.claim(record_extent(first))?;
        let (segment, offset, new) = claim.open()?;
        let published = segment.write_batch(offset, remaining).and_then(|(end, entries)| {
            let count = entries.len();
            lock()?.publish(&segment, end, entries);
            Ok(count)
        });
        match published {
            Ok(count) => remaining = &remaining[count..],
            Err(error) => {
                if new {
                    segment.discard();
                }
                return Err(error);
            }
        }
    }
    Ok(())
}

fn record_extent(record: &WriteRecord<'_>) -> u64 {
    2 * PAGE + record.pages.len() as u64
}

/// Lock order is `maintenance`, then `io_writer`, then `set`. `io_writer`
/// serializes persistent disk writes, so a capture holds `set` only to plan
/// and publish a batch, never across hashing, writes or syncs.
#[derive(Clone)]
pub struct ContextStore {
    pub(super) set: Arc<Mutex<SegmentSet>>,
    pub(super) io_writer: Arc<Mutex<()>>,
    flights: Arc<Singleflight<Payload>>,
    pub(super) maintenance: Arc<RwLock<()>>,
}

impl ContextStore {
    /// The directory is private to one store owner. Clones share that owner.
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let path = path.as_ref().to_path_buf();
        fs::create_dir_all(&path)?;
        let path = path.canonicalize()?;
        let lock = FileLock::try_acquire(&path.join(".context-store.lock")).map_err(|error| {
            if error.kind() == io::ErrorKind::WouldBlock {
                io::Error::new(
                    error.kind(),
                    format!("context store directory {} is locked by another process", path.display()),
                )
            } else {
                error
            }
        })?;
        let dir = File::open(&path)?;
        let root = Arc::new(StoreRoot {
            path,
            _lock: lock,
            dir,
            io: IoCounters::default(),
            #[cfg(test)]
            write_gate: Mutex::new(None),
            #[cfg(test)]
            failed_key: Mutex::new(None),
            #[cfg(test)]
            payload_barriers: AtomicU64::new(0),
            #[cfg(test)]
            fail_before_commit: AtomicBool::new(false),
        });
        let mut set = SegmentSet::new(root, None);
        let mut segments = BTreeMap::new();
        for entry in fs::read_dir(&set.root.path)? {
            let entry = entry?;
            let name = entry.file_name();
            let Some(name) = name.to_str() else { continue };
            if !entry.file_type()?.is_file() {
                continue;
            }
            if name.starts_with("ephemeral-") && name.ends_with(".seg") {
                fs::remove_file(entry.path())?;
            } else if let Some(hex) = name
                .strip_prefix("context-")
                .and_then(|stem| stem.strip_suffix(".seg"))
            {
                if hex.len() == 16
                    && let Ok(id) = u64::from_str_radix(hex, 16)
                {
                    segments.insert(id, entry.path());
                }
            }
        }
        for (id, path) in segments {
            set.next_id = id
                .checked_add(1)
                .ok_or_else(|| io::Error::other("segment ID exhausted"))?;
            set.recover(id, path)?;
        }
        Ok(Self {
            set: Arc::new(Mutex::new(set)),
            io_writer: Arc::default(),
            flights: Arc::default(),
            maintenance: Arc::default(),
        })
    }

    /// Run periodic collection away from the device owner. An in-progress
    /// capture can finish before collection takes the writer lock.
    pub fn collect_maintenance(&self, watermarks: super::gc::Watermarks) -> io::Result<()> {
        let _maintenance = self.maintenance.write().unwrap();
        self.advance_generation();
        self.collect_locked(watermarks).map(|_| ())
    }

    /// A device capture is optional. Skip it while collection runs. A disk
    /// write in progress holds the index only to plan and publish a batch, so
    /// it never skips a capture. Keep the guard for the whole capture so
    /// collection cannot start between index probes.
    pub(crate) fn try_capture(&self) -> Option<RwLockReadGuard<'_, ()>> {
        self.maintenance.try_read().ok()
    }

    /// Whether a committed record of `key` is indexed. Touch it like a lease
    /// without pinning its segment.
    pub fn contains(&self, key: BlockKey) -> bool {
        let set = self.set.lock().unwrap();
        set.index
            .get(&key)
            .inspect(|entry| entry.last_use.store(set.generation, Relaxed))
            .is_some()
    }

    pub fn lease(&self, key: BlockKey) -> Option<BlockLease> {
        let set = self.set.lock().unwrap();
        let entry = set.index.get(&key)?;
        entry.last_use.store(set.generation, Relaxed);
        Some(BlockLease(LeaseSource::Durable(SegmentPin::new(entry))))
    }

    /// Whether a committed record of `key` is indexed. A read-only cache probe uses it so
    /// that asking what a request could reuse leaves collection unchanged.
    pub fn indexed(&self, key: BlockKey) -> bool {
        self.set.lock().unwrap().index.contains_key(&key)
    }

    /// Read and verify a committed record without touching, pinning or invalidating it.
    /// A missing or damaged record is `None`. The segment file stays open while the record
    /// is read, so collection can unlink it meanwhile.
    pub fn peek(&self, key: BlockKey) -> Option<Payload> {
        let entry = Arc::clone(self.set.lock().unwrap().index.get(&key)?);
        if entry.invalidated.load(Acquire) {
            return None;
        }
        let payload = entry.read().ok()?;
        (!entry.invalidated.load(Acquire)).then_some(payload)
    }

    /// A missing, torn or modified record is a cache miss. Drop the invalid
    /// index entry so callers can capture the recomputed block again.
    pub fn restore(&self, key: BlockKey) -> io::Result<Option<Arc<Payload>>> {
        self.flights.restore(key, || self.load(key))
    }

    fn load(&self, key: BlockKey) -> io::Result<Option<Payload>> {
        let Some(lease) = self.lease(key) else {
            return Ok(None);
        };
        match lease.read() {
            Ok(payload) => Ok(Some(payload)),
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::InvalidData | io::ErrorKind::UnexpectedEof
                ) =>
            {
                self.invalidate(&lease);
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }

    /// Retire exactly the indexed record that this lease read.
    pub fn invalidate(&self, lease: &BlockLease) {
        if let LeaseSource::Durable(pin) = &lease.0 {
            self.set.lock().unwrap().invalidate(pin.0.id().key, Arc::as_ptr(&pin.0));
        }
    }

    pub fn io_counters(&self) -> DiskIo {
        self.set.lock().unwrap().root.io.snapshot()
    }

    pub fn ephemeral(&self, policy: EphemeralColdPolicy) -> io::Result<EphemeralStore> {
        let set = if policy == EphemeralColdPolicy::Encrypted {
            let token: String = crypto::random::<16>()?
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect();
            let root = Arc::clone(&self.set.lock().unwrap().root);
            Some(SegmentSet::new(root, Some(format!("ephemeral-{token}"))))
        } else {
            None
        };
        Ok(EphemeralStore {
            policy,
            target: Arc::new(EphemeralState {
                closed: AtomicBool::new(false),
                set: RwLock::new(set),
                io_writer: Mutex::new(()),
            }),
            flights: Singleflight::default(),
        })
    }

    /// Persist a batch from the write-behind writer. Hash, write and sync
    /// without the index lock so device captures and leases keep running.
    pub(super) fn capture(&self, records: &[WriteRecord<'_>]) -> io::Result<()> {
        let _writer = self.io_writer.lock().unwrap();
        append_unlocked(|| Ok(self.set.lock().unwrap()), records)
    }

    #[cfg(test)]
    pub(crate) fn hold_maintenance(&self) -> RwLockWriteGuard<'_, ()> {
        self.maintenance.write().unwrap()
    }

    #[cfg(test)]
    pub(crate) fn hold_writer(&self) -> std::sync::MutexGuard<'_, ()> {
        self.io_writer.lock().unwrap()
    }

    /// Fail every segment write that would include `key`.
    #[cfg(test)]
    pub(crate) fn fail_writes_of(&self, key: BlockKey) {
        let root = Arc::clone(&self.set.lock().unwrap().root);
        *root.failed_key.lock().unwrap() = Some(key);
    }

    /// Stop the next segment write after it starts. The writer meets the
    /// returned barrier twice: once on entry and once to resume.
    #[cfg(test)]
    pub(crate) fn pause_next_write(&self) -> Arc<std::sync::Barrier> {
        let gate = Arc::new(std::sync::Barrier::new(2));
        let root = Arc::clone(&self.set.lock().unwrap().root);
        *root.write_gate.lock().unwrap() = Some(Arc::clone(&gate));
        gate
    }
}

/// Session-owned handle. The writer holds revocable queue references only.
pub struct EphemeralStore {
    pub(super) policy: EphemeralColdPolicy,
    target: EphemeralTarget,
    flights: Singleflight<Payload>,
}

impl EphemeralStore {
    /// True when this ephemeral store writes encrypted cold blocks to disk and is still open.
    pub(crate) fn persists_cold(&self) -> bool {
        self.policy != EphemeralColdPolicy::MemoryOnly && !self.target.closed.load(Acquire)
    }
}

pub(super) type EphemeralTarget = Arc<EphemeralState>;

pub(super) struct EphemeralState {
    closed: AtomicBool,
    set: RwLock<Option<SegmentSet>>,
    /// Serializes the disk writes of this connection like `ContextStore::io_writer`.
    io_writer: Mutex<()>,
}

impl EphemeralState {
    /// The connection's segment set, or an error once it disconnected.
    fn live(&self) -> io::Result<LiveSet<'_>> {
        let live = self.set.write().unwrap();
        if self.closed.load(Acquire) {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "ephemeral context disconnected",
            ));
        }
        if live.is_none() {
            return Err(io::Error::other("ephemeral cold capture disabled"));
        }
        Ok(LiveSet(live))
    }
}

/// A write guard over a connection's set that `EphemeralState::live` checked.
struct LiveSet<'a>(RwLockWriteGuard<'a, Option<SegmentSet>>);

impl Deref for LiveSet<'_> {
    type Target = SegmentSet;

    fn deref(&self) -> &SegmentSet {
        self.0.as_ref().expect("a live connection set")
    }
}

impl DerefMut for LiveSet<'_> {
    fn deref_mut(&mut self) -> &mut SegmentSet {
        self.0.as_mut().expect("a live connection set")
    }
}

/// Persist a batch of one connection. Disconnect does not wait for the disk
/// write, and a batch that finishes after it fails to publish.
pub(super) fn capture_ephemeral(
    target: &EphemeralTarget,
    records: &[WriteRecord<'_>],
) -> io::Result<()> {
    let _writer = target.io_writer.lock().unwrap();
    append_unlocked(|| target.live(), records)
}

impl EphemeralStore {
    pub(super) fn capture_target(&self) -> Option<EphemeralTarget> {
        (!self.target.closed.load(Acquire)).then(|| Arc::clone(&self.target))
    }

    /// Whether a committed record of `key` is indexed. It does not read the record.
    pub fn contains(&self, key: BlockKey) -> bool {
        !self.target.closed.load(Acquire)
            && self
                .target
                .set
                .read()
                .unwrap()
                .as_ref()
                .is_some_and(|set| set.index.contains_key(&key))
    }

    pub fn lease(&self, key: BlockKey) -> Option<BlockLease> {
        let live = self.target.set.read().unwrap();
        if self.target.closed.load(Acquire) {
            return None;
        }
        let entry = live.as_ref()?.index.get(&key)?;
        Some(BlockLease(LeaseSource::Ephemeral {
            id: entry.id(),
            target: Arc::clone(&self.target),
            entry: Arc::downgrade(entry),
        }))
    }

    /// Read and verify a committed record without invalidating it. A connection lease pins
    /// nothing. A missing, damaged or disconnected record is `None`.
    pub fn peek(&self, key: BlockKey) -> Option<Payload> {
        self.lease(key)?.read().ok()
    }

    pub fn restore(&self, key: BlockKey) -> io::Result<Option<Arc<Payload>>> {
        if self.target.closed.load(Acquire) {
            return Ok(None);
        }
        let result = self.flights.restore(key, || self.load(key));
        if self.target.closed.load(Acquire) {
            return Ok(None);
        }
        result
    }

    fn load(&self, key: BlockKey) -> io::Result<Option<Payload>> {
        let Some(lease) = self.lease(key) else {
            return Ok(None);
        };
        match lease.read() {
            Ok(payload) => Ok(Some(payload)),
            Err(error) if error.kind() == io::ErrorKind::BrokenPipe => Ok(None),
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::InvalidData | io::ErrorKind::UnexpectedEof
                ) =>
            {
                self.invalidate(&lease);
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }

    /// Retire the leased record if it still belongs to this connection.
    pub fn invalidate(&self, lease: &BlockLease) {
        if let LeaseSource::Ephemeral { id, target, entry } = &lease.0
            && Arc::ptr_eq(&self.target, target)
            && let Some(set) = self.target.set.write().unwrap().as_mut()
        {
            set.invalidate(id.key, entry.as_ptr());
        }
    }

    /// Revoke pending captures, discard segment keys and unlink every file.
    /// Files whose unlink failed are treated as ciphertext orphans at reopen.
    pub fn disconnect(&self) -> io::Result<()> {
        self.target.closed.store(true, Release);
        let mut live = self.target.set.write().unwrap();
        let Some(mut set) = live.take() else {
            return Ok(());
        };
        let mut outcome = Ok(());
        let ids: Vec<_> = set.segments.keys().copied().collect();
        for id in ids {
            if let Err(error) = set.remove_segment(id) {
                outcome = Err(error);
            }
        }
        outcome
    }
}

impl Drop for EphemeralStore {
    fn drop(&mut self) {
        let _ = self.disconnect();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cell_batch_preserves_order_and_individual_errors() {
        let nonce = crypto::random::<8>().unwrap();
        let path = std::env::temp_dir().join(format!(
            "context-cell-batch-{:016x}", u64::from_ne_bytes(nonce)
        ));
        let store = ContextStore::open(&path).unwrap();
        let id = RecordId {
            key: BlockKey([3; 32]),
            kind: super::super::PayloadKind::Attention,
            end: 256,
        };
        let mut record = AlignedPages::new(PAGE_BYTES + 3 * CELL_BYTES);
        for (index, cell) in record.bytes_mut()[PAGE_BYTES..].chunks_exact_mut(CELL_BYTES).enumerate() {
            cell.fill((index + 1) as u8);
        }
        store.capture(&[WriteRecord {
            id, length: record.bytes().len(), cell_count: 3, pages: record.bytes(),
        }]).unwrap();

        let lease = store.lease(id.key).unwrap();
        let requests = [2, 3, 0, 1].map(|index| CellReadRequest { lease: &lease, index });
        for _ in 0..2 {
            let results = BlockLease::read_cells_batch(&requests);
            assert_eq!(results[1].as_ref().unwrap_err().kind(), io::ErrorKind::InvalidInput);
            for (position, expected) in [(0, 3), (2, 1), (3, 2)] {
                let actual: &[u8] = results[position].as_ref().unwrap().as_ref();
                assert_eq!(actual, vec![expected; CELL_BYTES]);
            }
        }
        let mut buffers = requests.each_ref().map(|_| AlignedPages::new(CELL_BYTES));
        let outputs = buffers.iter_mut().map(|buffer| uninit_view(buffer.bytes_mut())).collect();
        let results = BlockLease::read_cells_into(&requests, outputs);
        assert_eq!(results[1].as_ref().unwrap_err().kind(), io::ErrorKind::InvalidInput);
        for (position, expected) in [(0, 3), (2, 1), (3, 2)] {
            results[position].as_ref().unwrap();
            assert!(buffers[position].bytes().iter().all(|&byte| byte == expected));
        }

        lease.with_entry(|entry| {
            // The third cell follows the record directory, hot region and two cells.
            let offset = entry.entry.offset + PAGE + (PAGE_BYTES + 2 * CELL_BYTES) as u64;
            let file = OpenOptions::new().write(true).open(&entry.segment.path)?;
            std::os::unix::fs::FileExt::write_all_at(&file, &[0xff], offset)?;
            Ok(())
        }).unwrap();
        let outputs = buffers.iter_mut().map(|buffer| uninit_view(buffer.bytes_mut())).collect();
        let results = BlockLease::read_cells_into(&requests, outputs);
        assert_eq!(results[0].as_ref().unwrap_err().kind(), io::ErrorKind::InvalidData);
        assert!(results[2].is_ok() && results[3].is_ok());
        drop(lease);
        drop(store);
        fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn cell_digest_binds_identical_bytes_to_key_and_index() {
        let nonce = crypto::random::<8>().unwrap();
        let path = std::env::temp_dir().join(format!(
            "context-cell-digests-{:016x}",
            u64::from_ne_bytes(nonce)
        ));
        {
            let store = ContextStore::open(&path).unwrap();
            let plain = store.set.lock().unwrap().reserve().unwrap().create().unwrap();
            let ephemeral = store.ephemeral(EphemeralColdPolicy::Encrypted).unwrap();
            let encrypted = ephemeral
                .target
                .live()
                .unwrap()
                .reserve()
                .unwrap()
                .create()
                .unwrap();
            let bytes = vec![5; CELL_BYTES];
            for segment in [plain, encrypted] {
                let key = BlockKey([1; 32]);
                let digest = segment.cell_digest(key, 0, &bytes);
                assert_ne!(digest, segment.cell_digest(key, 1, &bytes));
                assert_ne!(digest, segment.cell_digest(BlockKey([2; 32]), 0, &bytes));
            }
        }
        fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn device_capture_skips_only_during_collection() {
        let nonce = super::super::crypto::random::<8>().unwrap();
        let path = std::env::temp_dir()
            .join(format!("context-capture-{:016x}", u64::from_ne_bytes(nonce)));
        let store = ContextStore::open(&path).unwrap();
        // Release each held lock before joining, so a probe that blocks fails
        // its timeout instead of hanging the test.
        let attempt = || {
            let worker = store.clone();
            let (tx, rx) = std::sync::mpsc::channel();
            let thread = std::thread::spawn(move || {
                let _ = tx.send(worker.try_capture().is_some());
            });
            (rx.recv_timeout(std::time::Duration::from_secs(5)), thread)
        };
        let held_writer = store.io_writer.lock().unwrap();
        let (writing, writing_thread) = attempt();
        let concurrent: Vec<_> = (0..4).map(|_| attempt()).collect();
        drop(held_writer);
        writing_thread.join().unwrap();
        let concurrent: Vec<_> = concurrent
            .into_iter()
            .map(|(result, thread)| {
                thread.join().unwrap();
                result
            })
            .collect();

        let held_gc = store.maintenance.write().unwrap();
        let (collecting, collecting_thread) = attempt();
        drop(held_gc);
        collecting_thread.join().unwrap();

        assert!(store.try_capture().is_some());
        drop(store);
        fs::remove_dir_all(path).unwrap();
        assert_eq!(writing, Ok(true));
        assert_eq!(concurrent, [Ok(true); 4]);
        assert_eq!(collecting, Ok(false));
    }

    #[test]
    fn opening_a_locked_directory_reports_its_path() {
        let nonce = super::super::crypto::random::<8>().unwrap();
        let path = std::env::temp_dir()
            .join(format!("context-lock-{:016x}", u64::from_ne_bytes(nonce)));
        let first = ContextStore::open(&path).unwrap();
        let error = ContextStore::open(&path).err().expect("second open should fail");
        let expected = format!(
            "context store directory {} is locked by another process",
            path.canonicalize().unwrap().display()
        );
        drop(first);
        drop(ContextStore::open(&path).unwrap());
        fs::remove_dir_all(path).unwrap();
        assert_eq!(error.kind(), io::ErrorKind::WouldBlock);
        assert_eq!(error.to_string(), expected);
    }

    #[test]
    fn write_batch_barriers_payload_before_commit_and_recovers_miss_on_pre_commit_crash() {
        let nonce = crypto::random::<8>().unwrap();
        let path = std::env::temp_dir()
            .join(format!("context-barrier-{:016x}", u64::from_ne_bytes(nonce)));
        let id1 = RecordId {
            key: BlockKey([11; 32]),
            kind: super::super::PayloadKind::Attention,
            end: 256,
        };
        let id2 = RecordId {
            key: BlockKey([22; 32]),
            kind: super::super::PayloadKind::Attention,
            end: 512,
        };
        let mut rec1 = AlignedPages::new(PAGE_BYTES + CELL_BYTES);
        rec1.bytes_mut().fill(0x3a);
        let mut rec2 = AlignedPages::new(PAGE_BYTES + CELL_BYTES);
        rec2.bytes_mut().fill(0x5c);

        {
            let store = ContextStore::open(&path).unwrap();
            store
                .capture(&[WriteRecord {
                    id: id1,
                    length: rec1.bytes().len(),
                    cell_count: 1,
                    pages: rec1.bytes(),
                }])
                .unwrap();
            let root = Arc::clone(&store.set.lock().unwrap().root);
            assert_eq!(root.payload_barriers.load(Relaxed), 1);

            root.fail_before_commit.store(true, Release);
            let err = store
                .capture(&[WriteRecord {
                    id: id2,
                    length: rec2.bytes().len(),
                    cell_count: 1,
                    pages: rec2.bytes(),
                }])
                .unwrap_err();
            assert!(err.to_string().contains("injected crash before commit write"));
            assert_eq!(root.payload_barriers.load(Relaxed), 2);
            assert!(!store.contains(id2.key));
        }

        let reopened = ContextStore::open(&path).unwrap();
        assert_eq!((*reopened.restore(id1.key).unwrap().unwrap()).as_ref(), rec1.bytes());
        assert!(!reopened.contains(id2.key));
        assert!(reopened.restore(id2.key).unwrap().is_none());
        drop(reopened);
        fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn corrupted_cold_cell_degrades_to_cache_miss_on_recovery_and_restore() {
        let nonce = crypto::random::<8>().unwrap();
        let path = std::env::temp_dir()
            .join(format!("context-cold-corrupt-{:016x}", u64::from_ne_bytes(nonce)));
        let id0 = RecordId {
            key: BlockKey([31; 32]),
            kind: super::super::PayloadKind::Attention,
            end: 256,
        };
        let id1 = RecordId {
            key: BlockKey([32; 32]),
            kind: super::super::PayloadKind::Attention,
            end: 512,
        };
        let mut rec0 = AlignedPages::new(PAGE_BYTES + 2 * CELL_BYTES);
        rec0.bytes_mut().fill(0x11);
        let mut rec1 = AlignedPages::new(PAGE_BYTES + 2 * CELL_BYTES);
        rec1.bytes_mut().fill(0x22);

        let (seg_path, rec0_cell_offset, rec1_cell_offset) = {
            let store = ContextStore::open(&path).unwrap();
            store
                .capture(&[
                    WriteRecord {
                        id: id0,
                        length: rec0.bytes().len(),
                        cell_count: 2,
                        pages: rec0.bytes(),
                    },
                    WriteRecord {
                        id: id1,
                        length: rec1.bytes().len(),
                        cell_count: 2,
                        pages: rec1.bytes(),
                    },
                ])
                .unwrap();
            let set = store.set.lock().unwrap();
            let e0 = &set.index[&id0.key];
            let e1 = &set.index[&id1.key];
            let p = e0.segment.path.clone();
            let o0 = e0.entry.offset + PAGE + (PAGE_BYTES + CELL_BYTES) as u64;
            let o1 = e1.entry.offset + PAGE + (PAGE_BYTES + CELL_BYTES) as u64;
            (p, o0, o1)
        };

        // Corrupt a cold cell of the trailing record on disk before reopening.
        {
            let file = OpenOptions::new().write(true).open(&seg_path).unwrap();
            std::os::unix::fs::FileExt::write_all_at(&file, &[0xfe], rec1_cell_offset).unwrap();
            writer::full_sync(&file).unwrap();
        }

        let reopened = ContextStore::open(&path).unwrap();
        assert!(reopened.peek(id1.key).is_none());
        assert!(reopened.restore(id1.key).unwrap().is_none());
        assert!(!reopened.contains(id1.key));
        assert_eq!((*reopened.restore(id0.key).unwrap().unwrap()).as_ref(), rec0.bytes());

        // Corrupt a cold cell of an already-indexed record and verify restore degrades to a miss.
        {
            let file = OpenOptions::new().write(true).open(&seg_path).unwrap();
            std::os::unix::fs::FileExt::write_all_at(&file, &[0xfd], rec0_cell_offset).unwrap();
            writer::full_sync(&file).unwrap();
        }
        assert!(reopened.peek(id0.key).is_none());
        assert!(reopened.restore(id0.key).unwrap().is_none());
        assert!(!reopened.contains(id0.key));

        drop(reopened);
        fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn payload_copied_zeroes_trailing_page_padding() {
        for len in [0usize, 1, 37, PAGE_BYTES - 1, PAGE_BYTES, PAGE_BYTES + 13] {
            let input: Vec<u8> = (0..len).map(|i| ((i * 73 + 19) & 0xff) as u8).collect();
            for payload in [Payload::copied(&input), Payload::try_copied(&input).unwrap()] {
                assert_eq!(payload.as_ref(), input.as_slice());
                let padded = payload.padded_bytes();
                assert_eq!(padded.len(), super::padded(len).max(PAGE_BYTES));
                assert!(
                    padded[len..].iter().all(|&b| b == 0),
                    "trailing padding must be zeroed for len={len}"
                );
            }
        }
    }

    #[test]
    fn parallel_cell_digests_roundtrip_and_detect_tampering() {
        let nonce = crypto::random::<8>().unwrap();
        let path = std::env::temp_dir()
            .join(format!("context-par-cells-{:016x}", u64::from_ne_bytes(nonce)));
        let id = RecordId {
            key: BlockKey([77; 32]),
            kind: super::super::PayloadKind::Attention,
            end: 256,
        };
        const CELLS: usize = 8;
        let mut raw = vec![0u8; PAGE_BYTES + CELLS * CELL_BYTES];
        for (i, byte) in raw.iter_mut().enumerate() {
            *byte = ((i.wrapping_mul(31).wrapping_add(7)) & 0xff) as u8;
        }
        let rec = AlignedPages::from_bytes(&raw);

        let (seg_path, target_offset) = {
            let store = ContextStore::open(&path).unwrap();
            store
                .capture(&[WriteRecord {
                    id,
                    length: rec.bytes().len(),
                    cell_count: CELLS,
                    pages: rec.bytes(),
                }])
                .unwrap();
            let restored = store.restore(id.key).unwrap().unwrap();
            assert_eq!((*restored).as_ref(), rec.bytes());
            let set = store.set.lock().unwrap();
            let entry = &set.index[&id.key];
            let offset = entry.entry.offset + PAGE + (PAGE_BYTES + 5 * CELL_BYTES + 123) as u64;
            (entry.segment.path.clone(), offset)
        };

        // Reopen and verify all 8 cells pass parallel verification.
        let reopened = ContextStore::open(&path).unwrap();
        assert_eq!((*reopened.restore(id.key).unwrap().unwrap()).as_ref(), rec.bytes());

        // Flip one byte in cell 5 and confirm parallel verification rejects it.
        {
            let file = OpenOptions::new().read(true).write(true).open(&seg_path).unwrap();
            let mut byte = [0u8; 1];
            std::os::unix::fs::FileExt::read_exact_at(&file, &mut byte, target_offset).unwrap();
            byte[0] ^= 0xff;
            std::os::unix::fs::FileExt::write_all_at(&file, &byte, target_offset).unwrap();
            writer::full_sync(&file).unwrap();
        }
        assert!(reopened.restore(id.key).unwrap().is_none());
        assert!(!reopened.contains(id.key));

        drop(reopened);
        fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn large_payload_exceeding_4mib_uses_preadv_and_matches_serial_digests() {
        let nonce = crypto::random::<8>().unwrap();
        let path = std::env::temp_dir()
            .join(format!("context-large-preadv-{:016x}", u64::from_ne_bytes(nonce)));
        let id = RecordId {
            key: BlockKey([91; 32]),
            kind: super::super::PayloadKind::Attention,
            end: 512,
        };
        // 70 cells plus 1 hot page is 4.45 MiB, exceeding the 4 MiB preadv threshold.
        const CELLS: usize = 70;
        let total = PAGE_BYTES + CELLS * CELL_BYTES;
        assert!(total > 4 * 1024 * 1024);
        let mut raw = vec![0u8; total];
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for byte in &mut raw {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *byte = (state >> 56) as u8;
        }
        let rec = AlignedPages::from_bytes(&raw);

        // Compute independent serial reference digests for every cold cell.
        let expected_digests: Vec<[u8; DIGEST_BYTES]> = raw[PAGE_BYTES..]
            .chunks_exact(CELL_BYTES)
            .enumerate()
            .map(|(index, cell)| {
                let mut binding = [0u8; 80];
                binding[..8].copy_from_slice(b"VFCTXCEL");
                binding[8..40].copy_from_slice(&id.key.0);
                binding[40..48].copy_from_slice(&(index as u64).to_le_bytes());
                binding[48..].copy_from_slice(&crypto::sha256(cell));
                crypto::sha256(&binding)
            })
            .collect();

        {
            let store = ContextStore::open(&path).unwrap();
            store
                .capture(&[WriteRecord {
                    id,
                    length: rec.bytes().len(),
                    cell_count: CELLS,
                    pages: rec.bytes(),
                }])
                .unwrap();
            {
                let set = store.set.lock().unwrap();
                let entry = &set.index[&id.key].entry;
                assert_eq!(entry.cell_digests.as_ref(), expected_digests.as_slice());
            }
            let restored = store.restore(id.key).unwrap().unwrap();
            assert_eq!((*restored).as_ref(), raw.as_slice());
        }

        // Reopen and verify restore works both outside and inside an external Rayon worker thread.
        let reopened = ContextStore::open(&path).unwrap();
        assert_eq!((*reopened.restore(id.key).unwrap().unwrap()).as_ref(), raw.as_slice());
        let inside_rayon = rayon::join(
            || reopened.restore(id.key).unwrap().unwrap(),
            || reopened.restore(id.key).unwrap().unwrap(),
        );
        assert_eq!((*inside_rayon.0).as_ref(), raw.as_slice());
        assert_eq!((*inside_rayon.1).as_ref(), raw.as_slice());

        drop(reopened);
        fs::remove_dir_all(path).unwrap();
    }
}
