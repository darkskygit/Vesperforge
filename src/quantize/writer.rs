//! Crash-safe output files written around the page cache.
//!
//! A file goes to `<name>.part`, is flushed to stable storage with `F_FULLFSYNC`, renamed
//! into place and made durable with a sync of its directory. Writes reach the kernel in
//! 16 KiB-aligned blocks with `F_NOCACHE`, so a multi-gigabyte shard does not evict the page
//! cache, and the SHA-256 of the whole file and of its SafeTensors payload come out of the
//! same pass.

use std::{
    fs::{self, File, OpenOptions},
    io::{self, Write},
    os::unix::fs::OpenOptionsExt,
    path::{Path, PathBuf},
};

use crate::weight_digest::StreamHasher;

/// Write and read granularity. APFS honors `F_NOCACHE` only for page-aligned I/O.
pub(crate) const ALIGN: usize = 16 * 1024;
const BUFFER_BYTES: usize = 8 * 1024 * 1024;

/// Bypass the unified buffer cache for this descriptor on macOS.
pub(crate) fn nocache(file: &File) -> io::Result<()> {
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

/// Flush `file` to stable storage. `fsync` on macOS stops at the drive cache, so this
/// asks for `F_FULLFSYNC` and falls back to `fsync` on a file system that refuses it.
pub(crate) fn full_sync(file: &File) -> io::Result<()> {
    #[cfg(target_os = "macos")]
    {
        use std::os::fd::AsRawFd;
        // SAFETY: `F_FULLFSYNC` takes no argument on an open descriptor.
        if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_FULLFSYNC) } != -1 {
            return Ok(());
        }
    }
    file.sync_all()
}

/// Flush `path` to stable storage.
pub(crate) fn full_sync_path(path: &Path) -> io::Result<()> {
    full_sync(&File::open(path)?)
}

/// Make a rename or unlink inside `dir` durable.
pub(crate) fn sync_dir(dir: &Path) -> io::Result<()> {
    full_sync_path(dir)
}

/// An exclusive non-blocking `flock` held until dropped.
pub(crate) struct FileLock(File);

impl FileLock {
    fn lock_nonblocking(file: File) -> io::Result<Self> {
        use std::os::fd::AsRawFd;
        // SAFETY: `flock` takes an open descriptor and a flag set.
        if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } == -1 {
            return Err(io::Error::last_os_error());
        }
        Ok(Self(file))
    }

    /// Open or create `path` and acquire an exclusive non-blocking `flock`.
    pub(crate) fn try_acquire(path: &Path) -> io::Result<Self> {
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .mode(0o600)
            .open(path)?;
        Self::lock_nonblocking(file)
    }

    /// Create a brand-new file at `path` and acquire an exclusive lock atomically before
    /// any bytes are written.
    pub(crate) fn try_acquire_new(path: &Path) -> io::Result<Self> {
        #[cfg(target_os = "macos")]
        {
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .mode(0o600)
                .custom_flags(libc::O_EXLOCK | libc::O_NONBLOCK)
                .open(path)?;
            Ok(Self(file))
        }
        #[cfg(not(target_os = "macos"))]
        {
            use std::os::fd::AsRawFd;
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(path)?;
            // SAFETY: `flock` takes an open descriptor and a flag set.
            if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) } == -1 {
                return Err(io::Error::last_os_error());
            }
            Ok(Self(file))
        }
    }

    /// Open an existing regular file at `path` without following symlinks and acquire an
    /// exclusive non-blocking `flock`.
    pub(crate) fn try_acquire_existing(path: &Path) -> io::Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(libc::O_NOFOLLOW)
            .open(path)?;
        Self::lock_nonblocking(file)
    }

    pub(crate) fn file(&self) -> &File {
        &self.0
    }

    pub(crate) fn file_mut(&mut self) -> &mut File {
        &mut self.0
    }
}

impl Drop for FileLock {
    fn drop(&mut self) {
        #[cfg(unix)]
        {
            use std::os::fd::AsRawFd;
            // SAFETY: `flock` takes an open descriptor and a flag set. Unlocking before
            // `File::drop` closes the descriptor releases the lock even if a spawned child
            // temporarily holds a duplicated descriptor to the same open file description.
            unsafe {
                let _ = libc::flock(self.0.as_raw_fd(), libc::LOCK_UN);
            }
        }
    }
}

/// `<path>.part`, the name a file has until it is complete.
pub(crate) fn part_path(path: &Path) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(".part");
    path.with_file_name(name)
}

/// Write `bytes` to `path` with the `.part`, flush, rename and directory sync sequence.
pub(crate) fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let part = part_path(path);
    let mut file = File::create(&part)?;
    file.write_all(bytes)?;
    full_sync(&file)?;
    drop(file);
    fs::rename(&part, path)?;
    sync_dir(path.parent().unwrap_or(Path::new(".")))
}

/// A heap buffer aligned to [`ALIGN`].
struct AlignedBuf {
    ptr: *mut u8,
    layout: std::alloc::Layout,
}

impl AlignedBuf {
    fn new(len: usize) -> Self {
        let layout = std::alloc::Layout::from_size_align(len, ALIGN).expect("aligned buffer layout");
        // SAFETY: the layout has a non-zero size and a power-of-two alignment.
        let ptr = unsafe { std::alloc::alloc(layout) };
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Self { ptr, layout }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `ptr` owns `layout.size()` writable bytes. Callers only read bytes they wrote.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.layout.size()) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        // SAFETY: `ptr` was allocated with `layout` in `AlignedBuf::new`.
        unsafe { std::alloc::dealloc(self.ptr, self.layout) };
    }
}

/// A finished file and the SHA-256 digests computed while it was written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Written {
    pub size: u64,
    pub sha256: [u8; 32],
    /// SHA-256 of the bytes from `payload_start` to the end, the region the weight
    /// fingerprint hashes for a SafeTensors file.
    pub payload_start: u64,
    pub payload_sha256: [u8; 32],
}

/// Sequential writer that only issues full aligned blocks until the final tail.
pub(crate) struct UncachedFileWriter {
    file: File,
    part: PathBuf,
    path: PathBuf,
    buf: AlignedBuf,
    filled: usize,
    written: u64,
    hasher: StreamHasher,
    payload_start: u64,
    payload: StreamHasher,
}

impl UncachedFileWriter {
    /// Start `path` as an empty `.part` file. Bytes from `payload_start` on also feed the
    /// payload digest.
    pub(crate) fn create(path: &Path, payload_start: u64) -> io::Result<Self> {
        let part = part_path(path);
        let file = OpenOptions::new().write(true).create(true).truncate(true).open(&part)?;
        nocache(&file)?;
        Ok(Self {
            file,
            part,
            path: path.to_path_buf(),
            buf: AlignedBuf::new(BUFFER_BYTES),
            filled: 0,
            written: 0,
            hasher: StreamHasher::new(),
            payload_start,
            payload: StreamHasher::new(),
        })
    }

    pub(crate) fn write_all(&mut self, mut data: &[u8]) -> io::Result<()> {
        let total = self.written + self.filled as u64;
        let payload_skip = self.payload_start.saturating_sub(total).min(data.len() as u64) as usize;
        self.hasher.update(data);
        self.payload.update(&data[payload_skip..]);
        while !data.is_empty() {
            let take = (BUFFER_BYTES - self.filled).min(data.len());
            self.buf.as_mut_slice()[self.filled..self.filled + take].copy_from_slice(&data[..take]);
            self.filled += take;
            data = &data[take..];
            if self.filled == BUFFER_BYTES {
                self.flush_aligned()?;
            }
        }
        Ok(())
    }

    fn flush_aligned(&mut self) -> io::Result<()> {
        let aligned = self.filled - self.filled % ALIGN;
        if aligned == 0 {
            return Ok(());
        }
        let buf = self.buf.as_mut_slice();
        self.file.write_all(&buf[..aligned])?;
        buf.copy_within(aligned..self.filled, 0);
        self.filled -= aligned;
        self.written += aligned as u64;
        Ok(())
    }

    /// Write the tail, flush, rename into place and sync the directory.
    pub(crate) fn finish(mut self) -> io::Result<Written> {
        let tail = self.filled;
        self.file.write_all(&self.buf.as_mut_slice()[..tail])?;
        let size = self.written + tail as u64;
        full_sync(&self.file)?;
        drop(self.file);
        fs::rename(&self.part, &self.path)?;
        sync_dir(self.path.parent().unwrap_or(Path::new(".")))?;
        Ok(Written {
            size,
            sha256: self.hasher.finalize(),
            payload_start: self.payload_start.min(size),
            payload_sha256: self.payload.finalize(),
        })
    }
}

/// One tensor of a SafeTensors file, declared before its bytes are written.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TensorSpec {
    pub name: String,
    pub dtype: &'static str,
    pub shape: Vec<usize>,
    pub bytes: u64,
}

/// The `[8-byte length][JSON header]` prefix of a SafeTensors file whose tensors follow in
/// `specs` order. The header is padded with spaces to a multiple of 8 bytes.
pub(crate) fn safetensors_header(specs: &[TensorSpec]) -> Vec<u8> {
    let mut map = serde_json::Map::new();
    map.insert("__metadata__".into(), serde_json::json!({"format": "pt"}));
    let mut offset = 0u64;
    for spec in specs {
        map.insert(
            spec.name.clone(),
            serde_json::json!({"dtype": spec.dtype, "shape": spec.shape, "data_offsets": [offset, offset + spec.bytes]}),
        );
        offset += spec.bytes;
    }
    let mut json = serde_json::to_vec(&serde_json::Value::Object(map)).expect("header JSON");
    json.resize(json.len().next_multiple_of(8), b' ');
    let mut out = Vec::with_capacity(8 + json.len());
    out.extend_from_slice(&(json.len() as u64).to_le_bytes());
    out.extend_from_slice(&json);
    out
}

/// A SafeTensors file written tensor by tensor through an [`UncachedFileWriter`].
pub(crate) struct SafeTensorsWriter {
    inner: UncachedFileWriter,
    remaining: std::vec::IntoIter<TensorSpec>,
    current: Option<(TensorSpec, u64)>,
}

impl SafeTensorsWriter {
    pub(crate) fn create(path: &Path, specs: Vec<TensorSpec>) -> io::Result<Self> {
        let header = safetensors_header(&specs);
        let mut inner = UncachedFileWriter::create(path, header.len() as u64)?;
        inner.write_all(&header)?;
        Ok(Self { inner, remaining: specs.into_iter(), current: None })
    }

    /// Begin the next declared tensor and return its spec.
    pub(crate) fn next_tensor(&mut self) -> io::Result<TensorSpec> {
        self.end_tensor()?;
        let spec = self.remaining.next().ok_or_else(|| io::Error::other("no tensor left to write"))?;
        self.current = Some((spec.clone(), 0));
        Ok(spec)
    }

    pub(crate) fn write(&mut self, data: &[u8]) -> io::Result<()> {
        let (spec, done) = self.current.as_mut().ok_or_else(|| io::Error::other("no tensor open"))?;
        *done += data.len() as u64;
        if *done > spec.bytes {
            return Err(io::Error::other(format!("tensor {} overflows its declared size", spec.name)));
        }
        self.inner.write_all(data)
    }

    fn end_tensor(&mut self) -> io::Result<()> {
        if let Some((spec, done)) = self.current.take()
            && done != spec.bytes
        {
            return Err(io::Error::other(format!("tensor {} wrote {done} of {} bytes", spec.name, spec.bytes)));
        }
        Ok(())
    }

    pub(crate) fn finish(mut self) -> io::Result<Written> {
        self.end_tensor()?;
        if let Some(spec) = self.remaining.next() {
            return Err(io::Error::other(format!("tensor {} was not written", spec.name)));
        }
        self.inner.finish()
    }
}

/// How [`place_file`] put a file at its destination.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Placement {
    Renamed,
    Cloned,
    Linked,
    Copied,
}

/// Put `src` at `dst` without a second copy where the file system allows. `consume` moves
/// the file. Otherwise the source stays and the destination is an APFS clone, a hard link,
/// or as a last resort a streamed copy. A symbolic link is never used: the loader rejects
/// files that resolve outside the checkpoint.
pub(crate) fn place_file(src: &Path, dst: &Path, consume: bool) -> io::Result<Placement> {
    let parent = dst.parent().unwrap_or(Path::new("."));
    if consume {
        match fs::rename(src, dst) {
            Ok(()) => {
                sync_dir(parent)?;
                return Ok(Placement::Renamed);
            }
            Err(err) if err.raw_os_error() != Some(libc::EXDEV) => return Err(err),
            Err(_) => {}
        }
    } else {
        #[cfg(target_os = "macos")]
        {
            use std::{ffi::CString, os::unix::ffi::OsStrExt};
            let c = |path: &Path| {
                CString::new(path.as_os_str().as_bytes())
                    .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path holds a NUL byte"))
            };
            let (from, to) = (c(src)?, c(dst)?);
            // SAFETY: both arguments are NUL-terminated paths that outlive the call.
            if unsafe { libc::clonefile(from.as_ptr(), to.as_ptr(), 0) } == 0 {
                sync_dir(parent)?;
                return Ok(Placement::Cloned);
            }
        }
        if fs::hard_link(src, dst).is_ok() {
            sync_dir(parent)?;
            return Ok(Placement::Linked);
        }
    }
    copy_file(src, dst)?;
    if consume {
        fs::remove_file(src)?;
        sync_dir(src.parent().unwrap_or(Path::new(".")))?;
    }
    Ok(Placement::Copied)
}

/// Stream `src` into `dst` with the crash-safe writer.
pub(crate) fn copy_file(src: &Path, dst: &Path) -> io::Result<Written> {
    let file = File::open(src)?;
    let len = file.metadata()?.len();
    let mut writer = UncachedFileWriter::create(dst, 0)?;
    let mut buf = vec![0u8; BUFFER_BYTES];
    let mut offset = 0u64;
    while offset < len {
        let take = ((len - offset) as usize).min(buf.len());
        crate::weight_digest::read_exact_aligned_at(&file, offset, &mut buf[..take])?;
        writer.write_all(&buf[..take])?;
        offset += take as u64;
    }
    writer.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::moss_lora::sha256_bytes;

    #[test]
    fn writer_digests_match_the_file_and_payload_across_buffer_boundaries() {
        let dir = std::env::temp_dir().join(format!("vf-quantize-writer-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("a.bin");
        let data: Vec<u8> = (0..BUFFER_BYTES * 2 + 12_345).map(|i| (i * 31 % 251) as u8).collect();
        let mut writer = UncachedFileWriter::create(&path, 100).unwrap();
        for chunk in data.chunks(ALIGN * 3 + 7) {
            writer.write_all(chunk).unwrap();
        }
        assert!(part_path(&path).exists());
        let written = writer.finish().unwrap();
        assert!(!part_path(&path).exists());
        assert_eq!(fs::read(&path).unwrap(), data);
        assert_eq!(written.size, data.len() as u64);
        assert_eq!(written.sha256, sha256_bytes(&data));
        assert_eq!(written.payload_sha256, sha256_bytes(&data[100..]));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn safetensors_writer_rejects_short_and_long_tensors() {
        let dir = std::env::temp_dir().join(format!("vf-quantize-st-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let spec = |name: &str| TensorSpec { name: name.into(), dtype: "U8", shape: vec![4], bytes: 4 };
        let mut writer = SafeTensorsWriter::create(&dir.join("a.safetensors"), vec![spec("a"), spec("b")]).unwrap();
        writer.next_tensor().unwrap();
        writer.write(&[1, 2, 3]).unwrap();
        assert!(writer.next_tensor().is_err());
        let mut writer = SafeTensorsWriter::create(&dir.join("b.safetensors"), vec![spec("a")]).unwrap();
        writer.next_tensor().unwrap();
        assert!(writer.write(&[0; 5]).is_err());
        let mut writer = SafeTensorsWriter::create(&dir.join("c.safetensors"), vec![spec("a"), spec("b")]).unwrap();
        writer.next_tensor().unwrap();
        writer.write(&[0; 4]).unwrap();
        assert!(writer.finish().is_err());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn file_lock_enforces_mutual_exclusion_and_rejects_symlinks() {
        let dir = std::env::temp_dir().join(format!("vf-quantize-lock-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let lock_path = dir.join("lock");
        let first = FileLock::try_acquire(&lock_path).unwrap();
        let err = FileLock::try_acquire(&lock_path).err().expect("second lock must fail");
        assert_eq!(err.kind(), io::ErrorKind::WouldBlock);
        drop(first);
        let second = FileLock::try_acquire(&lock_path).unwrap();
        drop(second);

        let target = dir.join("real");
        fs::write(&target, b"ok").unwrap();
        let link = dir.join("link");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        assert!(FileLock::try_acquire_existing(&link).is_err());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn file_lock_drop_unlocks_even_with_cloned_descriptor() {
        let dir = std::env::temp_dir().join(format!("vf-quantize-lock-clone-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let lock_path = dir.join("lock");
        let first = FileLock::try_acquire(&lock_path).unwrap();
        let cloned_fd = first.file().try_clone().unwrap();
        drop(first);
        let second = FileLock::try_acquire(&lock_path).expect("drop must release flock while a cloned fd stays open");
        drop(second);
        drop(cloned_fd);
        fs::remove_dir_all(&dir).unwrap();
    }
}
