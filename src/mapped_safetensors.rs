//! Read-only storage for checkpoint tensors gathered on the host.

use std::{
    collections::BTreeMap,
    fs::File,
    io::{self, Read},
    mem::MaybeUninit,
    ops::Range,
    os::fd::AsRawFd,
    ptr::NonNull,
    sync::Arc,
};

use serde::Deserialize;

const MAX_HEADER: usize = 100_000_000;

pub(crate) fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

#[derive(Deserialize)]
pub(crate) struct Entry {
    pub(crate) dtype: String,
    pub(crate) shape: Vec<usize>,
    data_offsets: [usize; 2],
}

pub(crate) struct Header {
    pub(crate) entries: BTreeMap<String, serde_json::Value>,
    data_start: usize,
    pub(crate) file_len: usize,
}

impl Header {
    pub(crate) fn read(file: &mut File) -> io::Result<Self> {
        let metadata = file.metadata()?;
        if !metadata.is_file() {
            return Err(invalid("safetensors input is not a regular file"));
        }
        let file_len = usize::try_from(metadata.len())
            .map_err(|_| invalid("file too large for this address space"))?;
        let mut length = [0; 8];
        file.read_exact(&mut length)?;
        let length = usize::try_from(u64::from_le_bytes(length))
            .map_err(|_| invalid("invalid safetensors header length"))?;
        if length == 0 || length >= MAX_HEADER || 8 + length > file_len {
            return Err(invalid("invalid safetensors header length"));
        }
        let data_start = 8 + length;
        let mut json = vec![0; length];
        file.read_exact(&mut json)?;
        let mut entries: BTreeMap<_, _> = serde_json::from_slice(&json)?;
        entries.remove("__metadata__");
        Ok(Self {
            entries,
            data_start,
            file_len,
        })
    }

    pub(crate) fn range(&self, entry: &Entry, bytes: usize) -> io::Result<Range<usize>> {
        let [start, end] = entry.data_offsets;
        let absolute_end = self.data_start.checked_add(end);
        if end.checked_sub(start) != Some(bytes)
            || !absolute_end.is_some_and(|end| end <= self.file_len)
        {
            return Err(invalid("invalid safetensors data offsets"));
        }
        Ok(self.data_start + start..self.data_start + end)
    }
}

pub(crate) struct Mapping {
    base: NonNull<u8>,
    len: usize,
}

// The mappings are privately owned and read-only. We don't expose references
// into them. Checkpoint files must stay immutable while a model is loaded
// (replacing a path with rename is fine, overwriting/truncating its inode isn't).
unsafe impl Send for Mapping {}
unsafe impl Sync for Mapping {}

impl Mapping {
    pub(crate) fn open(file: &File, len: usize) -> io::Result<Self> {
        if len > isize::MAX as usize || file.metadata()?.len() != len as u64 {
            return Err(invalid("invalid safetensors mapping length"));
        }
        // SAFETY: The open regular file supplies the range validated by Header.
        let base = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if base == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let Some(base) = NonNull::new(base.cast::<u8>()) else {
            // SAFETY: mmap succeeded, but address zero cannot back a Rust pointer.
            unsafe { libc::munmap(base, len) };
            return Err(invalid("null safetensors mapping"));
        };
        // SAFETY: The advice applies only to this live private mapping.
        unsafe { libc::madvise(base.as_ptr().cast(), len, libc::MADV_RANDOM) };
        Ok(Self { base, len })
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: This is the exact mapping, released after its last owner.
        unsafe { libc::munmap(self.base.as_ptr().cast(), self.len) };
    }
}

pub(crate) struct Tensor {
    pub(crate) file: Arc<Mapping>,
    pub(crate) start: usize,
}

impl Tensor {
    pub(crate) fn as_ptr(&self) -> *const u8 {
        self.file.base.as_ptr().wrapping_add(self.start)
    }

    // Caller selects a component with row width N and a row below the
    // validated shard size. The output buffer must be separate.
    pub(crate) unsafe fn copy_row<const N: usize>(
        &self,
        row: usize,
        output: &mut [MaybeUninit<u8>; N],
    ) {
        // SAFETY: Loader validated the entire component range.
        unsafe {
            let input = self.as_ptr().add(row * N);
            std::ptr::copy_nonoverlapping(input, output.as_mut_ptr().cast::<u8>(), N);
        }
    }
}
