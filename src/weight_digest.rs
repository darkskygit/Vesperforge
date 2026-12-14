//! Streaming full-shard SHA-256 weight digests with POSIX metadata caching.

use std::collections::HashMap;
use std::ffi::OsStr;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use crate::moss_lora::hex_sha256;
#[cfg(not(target_os = "macos"))]
use crate::moss_lora::Sha256;

pub(crate) const CHUNK_BYTES: usize = 1024 * 1024;
const MAX_PARALLEL_SHARDS: usize = 4;
const SIDECAR_FILENAME: &str = ".vf-weight-digests-v1";
const SIDECAR_HEADER: &str = "vf-weight-digest-v1";
const MAX_MEMORY_ENTRIES: usize = 16_384;
const MAX_SIDECAR_ENTRIES: usize = 4096;

/// Unforgeable POSIX/APFS metadata key for a hashed byte range. Any `write()` or
/// `utimes` call advances `st_ctime`, so restoring an older `mtime` still misses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct RegionKey {
    pub dev: u64,
    pub ino: u64,
    pub size: u64,
    pub mtime_sec: i64,
    pub mtime_nsec: i64,
    pub ctime_sec: i64,
    pub ctime_nsec: i64,
    pub start: u64,
    pub end: u64,
}

impl RegionKey {
    pub(crate) fn from_metadata(meta: &fs::Metadata, start: u64, end: u64) -> Self {
        Self {
            dev: meta.dev(),
            ino: meta.ino(),
            size: meta.len(),
            mtime_sec: meta.mtime(),
            mtime_nsec: meta.mtime_nsec(),
            ctime_sec: meta.ctime(),
            ctime_nsec: meta.ctime_nsec(),
            start,
            end,
        }
    }
}

static MEMORY_CACHE: OnceLock<Mutex<HashMap<RegionKey, [u8; 32]>>> = OnceLock::new();

fn memory_cache() -> &'static Mutex<HashMap<RegionKey, [u8; 32]>> {
    MEMORY_CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Set `VESPERFORGE_VERIFY_WEIGHT_DIGEST=1` to bypass the in-memory and sidecar
/// metadata digest caches and recompute every shard region SHA-256 from disk.
fn verify_from_env() -> bool {
    parse_verify_flag(std::env::var_os("VESPERFORGE_VERIFY_WEIGHT_DIGEST").as_deref())
}

fn parse_verify_flag(value: Option<&OsStr>) -> bool {
    value.is_some_and(|raw| raw == OsStr::new("1"))
}

/// Turn on `F_NOCACHE` so a read of a large shard does not evict the page cache. A
/// descriptor that refuses it fails the read instead of reading through the cache in silence.
fn enable_nocache(file: &File) -> io::Result<()> {
    #[cfg(target_os = "macos")]
    {
        use std::os::fd::AsRawFd;
        // SAFETY: `F_NOCACHE` takes an integer flag on an open descriptor.
        if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1) } == -1 {
            return Err(io::Error::last_os_error());
        }
    }
    #[cfg(not(target_os = "macos"))]
    let _ = file;
    Ok(())
}

#[cfg(target_os = "macos")]
pub(crate) struct StreamHasher {
    ctx: [u32; 26],
}

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn CC_SHA256_Init(c: *mut u32) -> i32;
    fn CC_SHA256_Update(c: *mut u32, data: *const core::ffi::c_void, len: u32) -> i32;
    fn CC_SHA256_Final(md: *mut u8, c: *mut u32) -> i32;
}

#[cfg(target_os = "macos")]
impl StreamHasher {
    pub(crate) fn new() -> Self {
        let mut ctx = [0u32; 26];
        unsafe { CC_SHA256_Init(ctx.as_mut_ptr()) };
        Self { ctx }
    }

    pub(crate) fn update(&mut self, data: &[u8]) {
        for chunk in data.chunks(u32::MAX as usize) {
            unsafe {
                CC_SHA256_Update(
                    self.ctx.as_mut_ptr(),
                    chunk.as_ptr().cast(),
                    chunk.len() as u32,
                );
            }
        }
    }

    pub(crate) fn finalize(mut self) -> [u8; 32] {
        let mut out = [0u8; 32];
        unsafe { CC_SHA256_Final(out.as_mut_ptr(), self.ctx.as_mut_ptr()) };
        out
    }
}

#[cfg(not(target_os = "macos"))]
pub(crate) type StreamHasher = Sha256;

#[cfg(target_os = "macos")]
struct AlignedBuf {
    ptr: *mut u8,
    layout: std::alloc::Layout,
}

#[cfg(target_os = "macos")]
impl AlignedBuf {
    const PAGE: u64 = 16 * 1024;

    fn zeroed(size: usize) -> io::Result<Self> {
        let len = size.max(Self::PAGE as usize).next_multiple_of(Self::PAGE as usize);
        let layout = std::alloc::Layout::from_size_align(len, Self::PAGE as usize)
            .map_err(|_| io::Error::other("invalid aligned buffer layout"))?;
        // SAFETY: layout has non-zero size and power-of-two alignment.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Ok(Self { ptr, layout })
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: self.ptr owns self.layout.size() zero-initialized writable bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.layout.size()) }
    }
}

#[cfg(target_os = "macos")]
impl Drop for AlignedBuf {
    fn drop(&mut self) {
        // SAFETY: self.ptr was allocated with self.layout in AlignedBuf::zeroed.
        unsafe { std::alloc::dealloc(self.ptr, self.layout) };
    }
}

pub(crate) fn check_cancelled(cancel: Option<&AtomicBool>) -> io::Result<()> {
    if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
        return Err(io::Error::new(io::ErrorKind::Interrupted, "weight load cancelled"));
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn for_each_aligned_chunk(
    file: &File,
    start: u64,
    end: u64,
    eof_message: &'static str,
    cancel: Option<&AtomicBool>,
    mut on_chunk: impl FnMut(&[u8]),
) -> io::Result<()> {
    // XNU/APFS silently ignores F_NOCACHE on unaligned pread offsets or buffers.
    // Align reads to 16 KiB pages while delivering only the exact [start..end) span.
    let file_len = file.metadata()?.len();
    if end > file_len {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, eof_message));
    }
    let aligned_start = start & !(AlignedBuf::PAGE - 1);
    let aligned_end = end
        .checked_add(AlignedBuf::PAGE - 1)
        .map_or(file_len, |v| (v & !(AlignedBuf::PAGE - 1)).min(file_len));
    let buf_len = (aligned_end - aligned_start).min(CHUNK_BYTES as u64) as usize;
    let mut aligned = AlignedBuf::zeroed(buf_len)?;
    let buf = aligned.as_mut_slice();
    let mut cursor = aligned_start;
    while cursor < aligned_end {
        check_cancelled(cancel)?;
        let want = ((aligned_end - cursor) as usize).min(buf.len());
        file.read_exact_at(&mut buf[..want], cursor)?;
        let slice_start = start.saturating_sub(cursor) as usize;
        let slice_end = end.min(cursor + want as u64).saturating_sub(cursor) as usize;
        if slice_start < slice_end {
            on_chunk(&buf[slice_start..slice_end]);
        }
        cursor += want as u64;
    }
    Ok(())
}

/// Read an exact byte range using 16 KiB-aligned `F_NOCACHE` chunks on macOS.
pub(crate) fn read_exact_aligned_at(file: &File, start: u64, dst: &mut [u8]) -> io::Result<()> {
    if dst.is_empty() {
        return Ok(());
    }
    #[cfg(target_os = "macos")]
    {
        enable_nocache(file)?;
        let end = start
            .checked_add(dst.len() as u64)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "aligned read overflow"))?;
        let mut copied = 0usize;
        for_each_aligned_chunk(file, start, end, "aligned read extends past end of file", None, |chunk| {
            let take = chunk.len();
            dst[copied..copied + take].copy_from_slice(chunk);
            copied += take;
        })?;
        debug_assert_eq!(copied, dst.len());
        return Ok(());
    }
    #[cfg(not(target_os = "macos"))]
    {
        file.read_exact_at(dst, start)
    }
}

fn stream_region_sha256(
    file: &File,
    start: u64,
    end: u64,
    cancel: Option<&AtomicBool>,
) -> io::Result<[u8; 32]> {
    let mut hasher = StreamHasher::new();
    let span = end - start;
    if span == 0 {
        return Ok(hasher.finalize());
    }
    #[cfg(target_os = "macos")]
    {
        for_each_aligned_chunk(file, start, end, "digest region extends past end of file", cancel, |chunk| {
            hasher.update(chunk);
        })?;
        return Ok(hasher.finalize());
    }
    #[cfg(not(target_os = "macos"))]
    {
        let buf_len = (span as usize).min(CHUNK_BYTES);
        let mut buf = vec![0u8; buf_len];
        let mut offset = start;
        while offset < end {
            check_cancelled(cancel)?;
            let want = ((end - offset) as usize).min(buf.len());
            file.read_exact_at(&mut buf[..want], offset)?;
            hasher.update(&buf[..want]);
            offset += want as u64;
        }
        Ok(hasher.finalize())
    }
}

fn resolve_cache_dir(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(dir) = explicit {
        return Some(dir.to_path_buf());
    }
    let dir = crate::paths::default_cache_dir().ok()?;
    crate::paths::prepare_cache_dir(&dir).ok()?;
    Some(dir)
}

fn parse_hex_sha256(hex: &str) -> Option<[u8; 32]> {
    if hex.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for (idx, chunk) in hex.as_bytes().chunks_exact(2).enumerate() {
        let text = std::str::from_utf8(chunk).ok()?;
        out[idx] = u8::from_str_radix(text, 16).ok()?;
    }
    Some(out)
}

fn parse_sidecar_line(line: &str) -> Option<(RegionKey, [u8; 32])> {
    let mut parts = line.split_ascii_whitespace();
    let key = RegionKey {
        dev: u64::from_str_radix(parts.next()?, 16).ok()?,
        ino: u64::from_str_radix(parts.next()?, 16).ok()?,
        size: u64::from_str_radix(parts.next()?, 16).ok()?,
        mtime_sec: u64::from_str_radix(parts.next()?, 16).ok()? as i64,
        mtime_nsec: u64::from_str_radix(parts.next()?, 16).ok()? as i64,
        ctime_sec: u64::from_str_radix(parts.next()?, 16).ok()? as i64,
        ctime_nsec: u64::from_str_radix(parts.next()?, 16).ok()? as i64,
        start: u64::from_str_radix(parts.next()?, 16).ok()?,
        end: u64::from_str_radix(parts.next()?, 16).ok()?,
    };
    let digest = parse_hex_sha256(parts.next()?)?;
    if parts.next().is_some() {
        return None;
    }
    Some((key, digest))
}

fn read_sidecar(path: &Path) -> HashMap<RegionKey, [u8; 32]> {
    let mut out = HashMap::new();
    let Ok(file) = File::open(path) else {
        return out;
    };
    let mut lines = BufReader::new(file).lines();
    let Some(Ok(header)) = lines.next() else {
        return out;
    };
    if header.trim_end() != SIDECAR_HEADER {
        return out;
    }
    for line in lines.map_while(Result::ok) {
        if let Some((key, digest)) = parse_sidecar_line(&line) {
            out.insert(key, digest);
        }
    }
    out
}

fn write_sidecar(dir: &Path, updates: &[(RegionKey, [u8; 32])]) {
    if updates.is_empty() {
        return;
    }
    if fs::create_dir_all(dir).is_err() {
        return;
    }
    let sidecar_path = dir.join(SIDECAR_FILENAME);
    let existing = read_sidecar(&sidecar_path);
    let mut merged: Vec<(RegionKey, [u8; 32])> = Vec::with_capacity(
        updates.len() + existing.len().min(MAX_SIDECAR_ENTRIES),
    );
    let mut seen: HashMap<RegionKey, usize> = HashMap::with_capacity(updates.len());
    for &(key, digest) in updates {
        if let Some(&idx) = seen.get(&key) {
            merged[idx] = (key, digest);
        } else {
            seen.insert(key, merged.len());
            merged.push((key, digest));
        }
    }
    for (key, digest) in existing {
        if merged.len() >= MAX_SIDECAR_ENTRIES {
            break;
        }
        if !seen.contains_key(&key) {
            merged.push((key, digest));
        }
    }

    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let pid = std::process::id();
    let mut tmp_path = None;
    let mut tmp_file = None;
    for _ in 0..8 {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = dir.join(format!("{SIDECAR_FILENAME}.{pid}.{seq}.tmp"));
        match OpenOptions::new().write(true).create_new(true).open(&candidate) {
            Ok(file) => {
                tmp_path = Some(candidate);
                tmp_file = Some(file);
                break;
            }
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(_) => return,
        }
    }
    let (Some(tmp_path), Some(file)) = (tmp_path, tmp_file) else {
        return;
    };

    let write_ok = (|| -> io::Result<()> {
        let mut writer = BufWriter::new(file);
        writeln!(writer, "{SIDECAR_HEADER}")?;
        for (key, digest) in &merged {
            writeln!(
                writer,
                "{:x} {:x} {:x} {:x} {:x} {:x} {:x} {:x} {:x} {}",
                key.dev,
                key.ino,
                key.size,
                key.mtime_sec as u64,
                key.mtime_nsec as u64,
                key.ctime_sec as u64,
                key.ctime_nsec as u64,
                key.start,
                key.end,
                hex_sha256(digest),
            )?;
        }
        writer.flush()
    })();
    if write_ok.is_err() || fs::rename(&tmp_path, &sidecar_path).is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
}

/// Record region digests that are already known, such as those computed while a file was
/// written, so the next fingerprint of these files skips reading them.
pub(crate) fn remember_digests(
    regions: &[(&File, u64, u64, [u8; 32])],
    cache_dir: Option<&Path>,
) -> io::Result<()> {
    let mut updates = Vec::with_capacity(regions.len());
    for &(file, start, end, digest) in regions {
        updates.push((RegionKey::from_metadata(&file.metadata()?, start, end), digest));
    }
    if let Ok(mut cache) = memory_cache().lock() {
        if cache.len() + updates.len() > MAX_MEMORY_ENTRIES {
            cache.clear();
        }
        cache.extend(updates.iter().copied());
    }
    if let Some(dir) = resolve_cache_dir(cache_dir) {
        write_sidecar(&dir, &updates);
    }
    Ok(())
}

struct OpenedRegion<'a> {
    idx: usize,
    file: &'a File,
    key: RegionKey,
}

fn hash_opened_region(
    item: &OpenedRegion<'_>,
    cancel: Option<&AtomicBool>,
) -> io::Result<([u8; 32], bool)> {
    check_cancelled(cancel)?;
    enable_nocache(item.file)?;
    let digest = stream_region_sha256(item.file, item.key.start, item.key.end, cancel)?;
    let stable = item
        .file
        .metadata()
        .is_ok_and(|after| RegionKey::from_metadata(&after, item.key.start, item.key.end) == item.key);
    Ok((digest, stable))
}

/// Compute streaming full-region `SHA-256` digests of open files, one for each
/// `(file, start, end)` entry in order. Uses up to four worker threads for multi-shard
/// checkpoints and caches digests by POSIX/APFS file metadata in memory and in an optional
/// cache directory sidecar.
pub(crate) fn digest_files_cancellable(
    files: &[(&File, u64, u64)],
    cache_dir: Option<&Path>,
    cancel: Option<&AtomicBool>,
) -> io::Result<Vec<[u8; 32]>> {
    digest_files_with_options(files, resolve_cache_dir(cache_dir).as_deref(), verify_from_env(), cancel)
}

/// Recompute digests from disk without consulting or updating the cache.
pub(crate) fn verify_files(files: &[(&File, u64, u64)]) -> io::Result<Vec<[u8; 32]>> {
    digest_files_with_options(files, None, true, None)
}

pub(crate) async fn digest_files_steps(
    files: &[(&File, u64, u64)],
    cache_dir: Option<&Path>,
    verify: bool,
) -> io::Result<Vec<[u8; 32]>> {
    let cache = if verify { None } else { resolve_cache_dir(cache_dir) };
    let verify = verify || verify_from_env();
    if !crate::text::cooperative_load() {
        return digest_files_with_options(files, cache.as_deref(), verify, None);
    }
    let owned = files.iter().map(|&(file, start, end)| Ok((file.try_clone()?, start, end)))
        .collect::<io::Result<Vec<_>>>()?;
    crate::text::load_io(true, move |cancel| {
        let files: Vec<_> = owned.iter().map(|(file, start, end)| (file, *start, *end)).collect();
        digest_files_with_options(&files, cache.as_deref(), verify, cancel)
    })
    .await
}

fn digest_files_with_options(
    files: &[(&File, u64, u64)],
    sidecar_dir: Option<&Path>,
    verify: bool,
    cancel: Option<&AtomicBool>,
) -> io::Result<Vec<[u8; 32]>> {
    if files.is_empty() {
        return Ok(Vec::new());
    }
    let mut opened = Vec::with_capacity(files.len());
    for (idx, &(file, start, end)) in files.iter().enumerate() {
        check_cancelled(cancel)?;
        if start > end {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("weight digest region start {start} exceeds end {end}"),
            ));
        }
        let meta = file.metadata()?;
        if end > meta.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("weight digest region {start}..{end} extends past {} bytes", meta.len()),
            ));
        }
        opened.push(OpenedRegion {
            idx,
            file,
            key: RegionKey::from_metadata(&meta, start, end),
        });
    }
    digest_opened_regions(opened, sidecar_dir, verify, cancel)
}

fn digest_opened_regions(
    opened: Vec<OpenedRegion<'_>>,
    sidecar_dir: Option<&Path>,
    verify: bool,
    cancel: Option<&AtomicBool>,
) -> io::Result<Vec<[u8; 32]>> {
    let mut out: Vec<Option<[u8; 32]>> = vec![None; opened.len()];
    let mut misses: Vec<OpenedRegion<'_>> = Vec::new();
    if verify {
        misses = opened;
    } else {
        let mut remaining = Vec::new();
        {
            let mem = memory_cache().lock().unwrap_or_else(|err| err.into_inner());
            for item in opened {
                if let Some(&digest) = mem.get(&item.key) {
                    out[item.idx] = Some(digest);
                } else {
                    remaining.push(item);
                }
            }
        }
        if !remaining.is_empty() {
            if let Some(dir) = sidecar_dir {
                let sidecar = read_sidecar(&dir.join(SIDECAR_FILENAME));
                let mut sidecar_hits = Vec::new();
                for item in remaining {
                    if let Some(&digest) = sidecar.get(&item.key) {
                        out[item.idx] = Some(digest);
                        sidecar_hits.push((item.key, digest));
                    } else {
                        misses.push(item);
                    }
                }
                if !sidecar_hits.is_empty() {
                    let mut mem = memory_cache().lock().unwrap_or_else(|err| err.into_inner());
                    if mem.len() + sidecar_hits.len() > MAX_MEMORY_ENTRIES {
                        mem.clear();
                    }
                    for (key, digest) in sidecar_hits {
                        mem.insert(key, digest);
                    }
                }
            } else {
                misses = remaining;
            }
        }
    }

    check_cancelled(cancel)?;
    if misses.is_empty() {
        return Ok(out.into_iter().map(Option::unwrap).collect());
    }

    let computed: Vec<(usize, RegionKey, [u8; 32], bool)> = if misses.len() == 1 {
        let item = &misses[0];
        let (digest, stable) = hash_opened_region(item, cancel)?;
        vec![(item.idx, item.key, digest, stable)]
    } else {
        let worker_count = misses.len().min(MAX_PARALLEL_SHARDS);
        let next = AtomicUsize::new(0);
        let slices: Vec<Vec<(usize, RegionKey, [u8; 32], bool)>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(worker_count);
            for _ in 0..worker_count {
                handles.push(scope.spawn(|| -> io::Result<Vec<(usize, RegionKey, [u8; 32], bool)>> {
                    let mut local = Vec::new();
                    loop {
                        let pos = next.fetch_add(1, Ordering::Relaxed);
                        let Some(item) = misses.get(pos) else {
                            break;
                        };
                        let (digest, stable) = hash_opened_region(item, cancel)?;
                        local.push((item.idx, item.key, digest, stable));
                    }
                    Ok(local)
                }));
            }
            let mut all = Vec::with_capacity(worker_count);
            for handle in handles {
                all.push(handle.join().expect("weight digest worker panicked")?);
            }
            Ok::<_, io::Error>(all)
        })?;
        slices.into_iter().flatten().collect()
    };

    check_cancelled(cancel)?;
    let mut cacheable = Vec::new();
    for (idx, key, digest, stable) in computed {
        out[idx] = Some(digest);
        if !verify && stable {
            cacheable.push((key, digest));
        }
    }
    if !cacheable.is_empty() {
        {
            let mut mem = memory_cache().lock().unwrap_or_else(|err| err.into_inner());
            if mem.len() + cacheable.len() > MAX_MEMORY_ENTRIES {
                mem.clear();
            }
            for &(key, digest) in &cacheable {
                mem.insert(key, digest);
            }
        }
        if let Some(dir) = sidecar_dir {
            write_sidecar(dir, &cacheable);
        }
    }

    Ok(out.into_iter().map(Option::unwrap).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Seek;

    /// A byte range of the file at `path`.
    #[derive(Clone, Copy)]
    struct Region<'a> {
        path: &'a Path,
        start: u64,
        end: u64,
    }

    impl<'a> Region<'a> {
        fn new(path: &'a Path, start: u64, end: u64) -> Self {
            Self { path, start, end }
        }
    }

    fn digest_regions_with_options(
        regions: &[Region<'_>],
        sidecar_dir: Option<&Path>,
        verify: bool,
    ) -> io::Result<Vec<[u8; 32]>> {
        let files = regions.iter().map(|region| File::open(region.path)).collect::<io::Result<Vec<_>>>()?;
        let spans: Vec<_> =
            regions.iter().zip(&files).map(|(region, file)| (file, region.start, region.end)).collect();
        digest_files_with_options(&spans, sidecar_dir, verify, None)
    }

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(name: &str) -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let seq = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "vf-weight-digest-{name}-{}-{seq}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn verify_env_flag_recognizes_only_one() {
        assert!(!parse_verify_flag(None));
        assert!(!parse_verify_flag(Some(OsStr::new(""))));
        assert!(!parse_verify_flag(Some(OsStr::new("0"))));
        assert!(parse_verify_flag(Some(OsStr::new("1"))));
    }

    #[test]
    fn full_region_hash_catches_interior_edit_and_mtime_rollback_across_sidecar() {
        let weights_dir = TempDir::new("weights");
        let cache_dir = TempDir::new("cache");
        let shard = weights_dir.path().join("shard.bin");
        let mut payload = vec![0x5au8; 10 * 1024 * 1024];
        payload[0] = 0x11;
        *payload.last_mut().unwrap() = 0x22;
        fs::write(&shard, &payload).unwrap();

        let regions = [Region::new(&shard, 64, payload.len() as u64)];
        let baseline = digest_regions_with_options(&regions, Some(cache_dir.path()), false).unwrap();
        assert!(cache_dir.path().join(SIDECAR_FILENAME).is_file());
        assert!(!weights_dir.path().join(SIDECAR_FILENAME).exists());

        // Clear memory cache entry for this key by checking sidecar directly and via verify=true.
        let verified = digest_regions_with_options(&regions, Some(cache_dir.path()), true).unwrap();
        assert_eq!(verified, baseline);

        let before = fs::metadata(&shard).unwrap();
        let old_mtime = before.modified().unwrap();
        let old_mtime_pair = (before.mtime(), before.mtime_nsec());
        let old_ctime_pair = (before.ctime(), before.ctime_nsec());

        // Flip 1 byte at offset 5 MiB + 17 and restore mtime. The ctime stamp still advances.
        let mut file = OpenOptions::new().read(true).write(true).open(&shard).unwrap();
        file.seek(io::SeekFrom::Start(5 * 1024 * 1024 + 17)).unwrap();
        file.write_all(&[0x5a ^ 0x01]).unwrap();
        file.flush().unwrap();
        file.set_modified(old_mtime).unwrap();
        drop(file);

        let after = fs::metadata(&shard).unwrap();
        assert_eq!((after.mtime(), after.mtime_nsec()), old_mtime_pair);
        assert_ne!((after.ctime(), after.ctime_nsec()), old_ctime_pair);

        let updated = digest_regions_with_options(&regions, Some(cache_dir.path()), false).unwrap();
        assert_ne!(updated, baseline);
        assert_eq!(
            updated,
            digest_regions_with_options(&regions, Some(cache_dir.path()), true).unwrap()
        );
    }

    #[test]
    fn parallel_multi_shard_digests_are_deterministic_and_populate_sidecar() {
        let weights_dir = TempDir::new("multi-weights");
        let cache_dir = TempDir::new("multi-cache");
        let mut paths = Vec::new();
        for idx in 0..6u8 {
            let p = weights_dir.path().join(format!("part-{idx}.bin"));
            let data = vec![idx.wrapping_mul(19).wrapping_add(3); 256 * 1024 + idx as usize * 17];
            fs::write(&p, data).unwrap();
            paths.push(p);
        }
        let regions: Vec<_> = paths
            .iter()
            .map(|p| Region::new(p, 0, fs::metadata(p).unwrap().len()))
            .collect();
        let parallel = digest_regions_with_options(&regions, Some(cache_dir.path()), false).unwrap();
        let sequential: Vec<_> = regions
            .iter()
            .map(|r| digest_regions_with_options(&[*r], None, true).unwrap()[0])
            .collect();
        assert_eq!(parallel, sequential);

        let sidecar = read_sidecar(&cache_dir.path().join(SIDECAR_FILENAME));
        assert_eq!(sidecar.len(), paths.len());
    }

    #[test]
    fn sidecar_cache_is_consulted_on_cold_memory_and_bypassed_by_verify() {
        let weights_dir = TempDir::new("sidecar-weights");
        let cache_dir = TempDir::new("sidecar-cache");
        let shard = weights_dir.path().join("model.bin");
        fs::write(&shard, b"synthetic-shard-payload").unwrap();
        let meta = fs::metadata(&shard).unwrap();
        let key = RegionKey::from_metadata(&meta, 0, meta.len());
        let sentinel = [0x42u8; 32];
        write_sidecar(cache_dir.path(), &[(key, sentinel)]);

        let regions = [Region::new(&shard, 0, meta.len())];
        let from_sidecar =
            digest_regions_with_options(&regions, Some(cache_dir.path()), false).unwrap();
        assert_eq!(from_sidecar, vec![sentinel]);

        let recomputed =
            digest_regions_with_options(&regions, Some(cache_dir.path()), true).unwrap();
        assert_ne!(recomputed, vec![sentinel]);
    }

    #[test]
    fn stream_hasher_matches_reference_sha256() {
        let dir = TempDir::new("sha256-parity");
        let path = dir.path().join("payload.bin");
        let payload: Vec<u8> = (0..(CHUNK_BYTES + 4099))
            .map(|i| ((i.wrapping_mul(31).wrapping_add(7)) & 0xff) as u8)
            .collect();
        fs::write(&path, &payload).unwrap();
        let file = File::open(&path).unwrap();
        for &(start, end) in &[
            (0u64, 0u64),
            (0, 1),
            (3, 67),
            (16_381, 16_384),
            (16_381, 32_773),
            (0, payload.len() as u64),
            (17, (CHUNK_BYTES + 123) as u64),
            ((payload.len() - 19) as u64, payload.len() as u64),
        ] {
            let mut reference = crate::moss_lora::Sha256::new();
            reference.update(&payload[start as usize..end as usize]);
            assert_eq!(stream_region_sha256(&file, start, end, None).unwrap(), reference.finalize());
            let mut got = vec![0u8; (end - start) as usize];
            read_exact_aligned_at(&file, start, &mut got).unwrap();
            assert_eq!(got, &payload[start as usize..end as usize]);
        }
        let mut oob = vec![0u8; 64];
        let err = read_exact_aligned_at(&file, payload.len() as u64 - 16, &mut oob).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
    }
}
