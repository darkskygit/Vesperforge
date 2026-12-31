//! MOSS-Image 124-dialect LoRA normalizer, `F_NOCACHE` pristine tensor reader,
//! and `VariantKey` generation lease tracking.

use std::{
    alloc::{Layout, alloc, dealloc},
    collections::{BTreeMap, BTreeSet, HashMap},
    error::Error,
    fmt,
    fs::{self, File, Metadata, OpenOptions},
    io,
    ops::Range,
    os::{fd::AsRawFd, unix::fs::{MetadataExt, OpenOptionsExt}},
    path::{Path, PathBuf},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use serde::{Deserialize, Serialize};

pub use crate::protocol::MossLoraLayer;

const MAX_SAFETENSORS_HEADER: usize = 100_000_000;
/// 16 KiB Apple Silicon page alignment for `F_NOCACHE` `pread`.
pub const PRISTINE_PAGE_SIZE: usize = 16 * 1024;
/// Bounded temporary slab (`32 MiB <= 108 MiB`), freed immediately on drop.
pub const PRISTINE_MAX_SLAB_BYTES: usize = 32 * 1024 * 1024;

#[derive(Debug)]
pub enum LoraError {
    UnsupportedTensorKey {
        path: PathBuf,
        key: String,
        reason: String,
    },
    IncompleteAdapter {
        path: PathBuf,
        module: String,
        missing: &'static str,
    },
    InvalidShape {
        path: PathBuf,
        key: String,
        expected: String,
        actual: Vec<usize>,
    },
    InvalidDtype {
        path: PathBuf,
        key: String,
        dtype: String,
    },
    InvalidScale {
        path: PathBuf,
        scale: f32,
    },
    InvalidSafetensors {
        path: PathBuf,
        detail: String,
    },
    MissingBaseTensor {
        path: PathBuf,
        tensor: String,
    },
    VariantBusy {
        requested: VariantKey,
        active_readers: usize,
    },
    Io {
        path: PathBuf,
        source: io::Error,
    },
}

impl fmt::Display for LoraError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedTensorKey { path, key, reason } => write!(
                f,
                "unsupported LoRA tensor key `{key}` in {}: {reason}",
                path.display()
            ),
            Self::IncompleteAdapter {
                path,
                module,
                missing,
            } => write!(
                f,
                "incomplete LoRA adapter for `{module}` in {}: missing {missing}",
                path.display()
            ),
            Self::InvalidShape {
                path,
                key,
                expected,
                actual,
            } => write!(
                f,
                "invalid shape for `{key}` in {}: expected {expected}, got {actual:?}",
                path.display()
            ),
            Self::InvalidDtype { path, key, dtype } => write!(
                f,
                "unsupported dtype `{dtype}` for `{key}` in {}",
                path.display()
            ),
            Self::InvalidScale { path, scale } => write!(
                f,
                "non-finite LoRA scale {scale} for {}",
                path.display()
            ),
            Self::InvalidSafetensors { path, detail } => {
                write!(f, "invalid safetensors {}: {detail}", path.display())
            }
            Self::MissingBaseTensor { path, tensor } => {
                write!(f, "missing base tensor `{tensor}` in {}", path.display())
            }
            Self::VariantBusy {
                requested,
                active_readers,
            } => write!(
                f,
                "cannot swap fused LoRA variant to {requested}: {active_readers} active reader(s) in flight"
            ),
            Self::Io { path, source } => {
                write!(f, "I/O error on {}: {source}", path.display())
            }
        }
    }
}

impl Error for LoraError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}

/// Minimal FIPS 180-4 SHA-256 hasher (zero external dependencies).
#[derive(Clone)]
pub struct Sha256 {
    state: [u32; 8],
    len_bits: u64,
    buf: [u8; 64],
    buf_len: usize,
}

impl Sha256 {
    const INIT: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    pub fn new() -> Self {
        Self {
            state: Self::INIT,
            len_bits: 0,
            buf: [0; 64],
            buf_len: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.len_bits = self.len_bits.wrapping_add((data.len() as u64) * 8);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                Self::compress(&mut self.state, &block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let (block, rest) = data.split_at(64);
            Self::compress(&mut self.state, block.try_into().unwrap());
            data = rest;
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..].fill(0);
            let block = self.buf;
            Self::compress(&mut self.state, &block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&self.len_bits.to_be_bytes());
        let block = self.buf;
        Self::compress(&mut self.state, &block);
        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(block[i * 4..i * 4 + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(Self::K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

pub fn hex_sha256(digest: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in digest {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

pub fn sha256_file(path: &Path) -> Result<[u8; 32], LoraError> {
    let file = File::open(path).map_err(|source| LoraError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    enable_nocache(&file, path)?;
    sha256_fd(&file, path)
}

fn sha256_fd(file: &File, path: &Path) -> Result<[u8; 32], LoraError> {
    let file_len = file
        .metadata()
        .map_err(|source| LoraError::Io {
            path: path.to_path_buf(),
            source,
        })?
        .len();
    let mut hasher = Sha256::new();
    let slab_len = (file_len as usize)
        .max(PRISTINE_PAGE_SIZE)
        .min(1024 * 1024);
    let slab_len = align_up(slab_len, PRISTINE_PAGE_SIZE);
    let mut slab = AlignedSlab::new(slab_len, PRISTINE_PAGE_SIZE);
    let mut offset = 0u64;
    while offset < file_len {
        let to_read = ((file_len - offset) as usize).min(slab.len());
        let read_len = pread_exact(file, path, offset, &mut slab.as_mut_slice()[..to_read])?;
        if read_len == 0 {
            return Err(adapter_changed(path));
        }
        hasher.update(&slab.as_slice()[..read_len]);
        offset += read_len as u64;
    }
    Ok(hasher.finalize())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum SafetensorsDType {
    F32,
    BF16,
    F16,
    F64,
    I8,
    U8,
    Other,
}

impl SafetensorsDType {
    pub fn from_raw(s: &str) -> (Self, usize) {
        match s {
            "F32" => (Self::F32, 4),
            "BF16" => (Self::BF16, 2),
            "F16" => (Self::F16, 2),
            "F64" => (Self::F64, 8),
            "I8" => (Self::I8, 1),
            "U8" => (Self::U8, 1),
            "I64" | "U64" => (Self::Other, 8),
            "I32" | "U32" => (Self::Other, 4),
            "I16" | "U16" => (Self::Other, 2),
            "BOOL" | "F8_E4M3" | "F8_E5M2" => (Self::Other, 1),
            _ => (Self::Other, 0),
        }
    }

    pub fn is_supported_float(self) -> bool {
        matches!(self, Self::F32 | Self::BF16 | Self::F16 | Self::F64)
    }

    pub fn is_lora_float(self) -> bool {
        matches!(self, Self::F32 | Self::BF16 | Self::F16)
    }

    pub fn is_dit_loadable(self) -> bool {
        matches!(self, Self::F32 | Self::BF16 | Self::F16 | Self::I8 | Self::U8)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::BF16 => "BF16",
            Self::F16 => "F16",
            Self::F64 => "F64",
            Self::I8 => "I8",
            Self::U8 => "U8",
            Self::Other => "OTHER",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SafetensorsTensorMeta {
    pub dtype: SafetensorsDType,
    pub raw_dtype: String,
    pub shape: Vec<usize>,
    pub file_offset_start: u64,
    pub file_offset_end: u64,
}

#[derive(Clone, Debug)]
pub struct SafetensorsHeader {
    pub data_start: u64,
    pub file_len: u64,
    pub metadata: BTreeMap<String, String>,
    pub tensors: BTreeMap<String, SafetensorsTensorMeta>,
}

#[derive(Deserialize)]
struct RawEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

impl SafetensorsHeader {
    pub fn read(path: &Path) -> Result<Self, LoraError> {
        let file = File::open(path).map_err(|source| LoraError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        enable_nocache(&file, path)?;
        Self::read_from_fd(&file, path)
    }

    pub(crate) fn read_from_fd(file: &File, path: &Path) -> Result<Self, LoraError> {
        let meta = file.metadata().map_err(|source| LoraError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        if !meta.is_file() {
            return Err(LoraError::InvalidSafetensors {
                path: path.to_path_buf(),
                detail: "input is not a regular file".into(),
            });
        }
        let file_len = meta.len();
        if file_len < 8 {
            return Err(LoraError::InvalidSafetensors {
                path: path.to_path_buf(),
                detail: "file shorter than 8-byte header prefix".into(),
            });
        }
        let mut len_buf = [0u8; 8];
        pread_full(file, path, 0, &mut len_buf)?;
        let header_len_u64 = u64::from_le_bytes(len_buf);
        let header_len =
            usize::try_from(header_len_u64).map_err(|_| LoraError::InvalidSafetensors {
                path: path.to_path_buf(),
                detail: "header length exceeds address space".into(),
            })?;
        if header_len == 0
            || header_len >= MAX_SAFETENSORS_HEADER
            || 8u64.saturating_add(header_len_u64) > file_len
        {
            return Err(LoraError::InvalidSafetensors {
                path: path.to_path_buf(),
                detail: "invalid safetensors header length".into(),
            });
        }
        let data_start = 8 + header_len_u64;
        let mut json_bytes = vec![0u8; header_len];
        pread_full(file, path, 8, &mut json_bytes)?;
        let mut raw_map: BTreeMap<String, serde_json::Value> =
            serde_json::from_slice(&json_bytes).map_err(|e| LoraError::InvalidSafetensors {
                path: path.to_path_buf(),
                detail: format!("malformed header JSON: {e}"),
            })?;
        let mut metadata = BTreeMap::new();
        if let Some(meta_val) = raw_map.remove("__metadata__") {
            if let Some(obj) = meta_val.as_object() {
                for (k, v) in obj {
                    let s = match v {
                        serde_json::Value::String(s) => s.clone(),
                        other => other.to_string(),
                    };
                    metadata.insert(k.clone(), s);
                }
            }
        }
        let mut tensors = BTreeMap::new();
        for (name, val) in raw_map {
            let entry: RawEntry =
                serde_json::from_value(val).map_err(|e| LoraError::InvalidSafetensors {
                    path: path.to_path_buf(),
                    detail: format!("invalid tensor entry `{name}`: {e}"),
                })?;
            let (dtype, elem_bytes) = SafetensorsDType::from_raw(&entry.dtype);
            let [rel_start, rel_end] = entry.data_offsets;
            if rel_end < rel_start {
                return Err(LoraError::InvalidSafetensors {
                    path: path.to_path_buf(),
                    detail: format!("descending data_offsets on `{name}`"),
                });
            }
            let expected_bytes = entry
                .shape
                .iter()
                .try_fold(1u64, |acc, &d| acc.checked_mul(d as u64))
                .and_then(|elems| elems.checked_mul(elem_bytes as u64));
            if elem_bytes > 0 && expected_bytes != Some(rel_end - rel_start) {
                return Err(LoraError::InvalidSafetensors {
                    path: path.to_path_buf(),
                    detail: format!("byte size mismatch on `{name}`"),
                });
            }
            let abs_start = data_start
                .checked_add(rel_start)
                .ok_or_else(|| LoraError::InvalidSafetensors {
                    path: path.to_path_buf(),
                    detail: format!("offset overflow on `{name}`"),
                })?;
            let abs_end = data_start
                .checked_add(rel_end)
                .ok_or_else(|| LoraError::InvalidSafetensors {
                    path: path.to_path_buf(),
                    detail: format!("offset overflow on `{name}`"),
                })?;
            if abs_end > file_len {
                return Err(LoraError::InvalidSafetensors {
                    path: path.to_path_buf(),
                    detail: format!("data_offsets out of bounds on `{name}`"),
                });
            }
            tensors.insert(
                name,
                SafetensorsTensorMeta {
                    dtype,
                    raw_dtype: entry.dtype,
                    shape: entry.shape,
                    file_offset_start: abs_start,
                    file_offset_end: abs_end,
                },
            );
        }
        Ok(Self {
            data_start,
            file_len,
            metadata,
            tensors,
        })
    }
}

fn enable_nocache(file: &File, path: &Path) -> Result<(), LoraError> {
    #[cfg(target_os = "macos")]
    {
        // SAFETY: `F_NOCACHE` with `1` is a documented macOS fcntl advisory/control flag
        // on an open regular file descriptor; it disables UBC page caching for I/O on this fd.
        let rc = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1) };
        if rc == -1 {
            return Err(LoraError::Io {
                path: path.to_path_buf(),
                source: io::Error::last_os_error(),
            });
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (file, path);
    }
    Ok(())
}

fn align_up(value: usize, align: usize) -> usize {
    debug_assert!(align.is_power_of_two());
    (value + align - 1) & !(align - 1)
}

fn align_down_u64(value: u64, align: u64) -> u64 {
    debug_assert!(align.is_power_of_two());
    value & !(align - 1)
}

fn pread_exact(
    file: &File,
    path: &Path,
    offset: u64,
    buf: &mut [u8],
) -> Result<usize, LoraError> {
    let mut total = 0usize;
    while total < buf.len() {
        let rc = unsafe {
            libc::pread(
                file.as_raw_fd(),
                buf[total..].as_mut_ptr().cast(),
                buf.len() - total,
                (offset + total as u64) as libc::off_t,
            )
        };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(LoraError::Io {
                path: path.to_path_buf(),
                source: err,
            });
        }
        if rc == 0 {
            break;
        }
        total += rc as usize;
    }
    Ok(total)
}

fn pread_full(file: &File, path: &Path, offset: u64, buf: &mut [u8]) -> Result<(), LoraError> {
    let got = pread_exact(file, path, offset, buf)?;
    if got != buf.len() {
        return Err(LoraError::InvalidSafetensors {
            path: path.to_path_buf(),
            detail: format!("unexpected EOF reading {} bytes at {offset}", buf.len()),
        });
    }
    Ok(())
}

struct AlignedSlab {
    ptr: NonNull<u8>,
    layout: Layout,
}

impl AlignedSlab {
    fn new(size: usize, align: usize) -> Self {
        let size = size.max(align);
        let layout = Layout::from_size_align(size, align).expect("valid aligned slab layout");
        // SAFETY: `size > 0` and `align` is a non-zero power of two.
        let raw = unsafe { alloc(layout) };
        let ptr = NonNull::new(raw).expect("aligned slab allocation failed");
        Self { ptr, layout }
    }

    fn len(&self) -> usize {
        self.layout.size()
    }

    fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr` is valid for `layout.size()` bytes; caller only reads initialized prefix.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.layout.size()) }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `ptr` is uniquely owned and valid for `layout.size()` bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.layout.size()) }
    }
}

impl Drop for AlignedSlab {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was allocated with `self.layout`.
        unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
    }
}

fn pread_nocache_aligned_range(
    file: &File,
    path: &Path,
    file_len: u64,
    start: u64,
    end: u64,
    out: &mut [u8],
) -> Result<(), LoraError> {
    let want = usize::try_from(end - start).map_err(|_| LoraError::InvalidSafetensors {
        path: path.to_path_buf(),
        detail: "tensor exceeds address space".into(),
    })?;
    if out.len() != want {
        return Err(LoraError::InvalidSafetensors {
            path: path.to_path_buf(),
            detail: format!("output buffer len {} != tensor bytes {want}", out.len()),
        });
    }
    if want == 0 {
        return Ok(());
    }
    let page = PRISTINE_PAGE_SIZE as u64;
    let aligned_start = align_down_u64(start, page);
    let aligned_end_unclamped = align_down_u64(end + page - 1, page);
    let total_aligned = (aligned_end_unclamped - aligned_start) as usize;
    let slab_size = total_aligned.min(PRISTINE_MAX_SLAB_BYTES);
    let mut slab = AlignedSlab::new(slab_size, PRISTINE_PAGE_SIZE);

    let mut cur_aligned = aligned_start;
    let mut out_written = 0usize;
    while out_written < want {
        let remaining_to_file_end = (file_len - cur_aligned) as usize;
        let chunk_aligned_span = (aligned_end_unclamped - cur_aligned) as usize;
        let read_req = chunk_aligned_span.min(slab.len()).min(remaining_to_file_end);
        let got = pread_exact(
            file,
            path,
            cur_aligned,
            &mut slab.as_mut_slice()[..read_req],
        )?;
        if got == 0 {
            return Err(LoraError::InvalidSafetensors {
                path: path.to_path_buf(),
                detail: format!("unexpected EOF in aligned pread at {cur_aligned}"),
            });
        }
        let chunk_start = cur_aligned;
        let chunk_end = cur_aligned + got as u64;
        let copy_from = start.max(chunk_start);
        let copy_to = end.min(chunk_end);
        if copy_to > copy_from {
            let src_off = (copy_from - chunk_start) as usize;
            let n = (copy_to - copy_from) as usize;
            out[out_written..out_written + n].copy_from_slice(&slab.as_slice()[src_off..src_off + n]);
            out_written += n;
        }
        cur_aligned += got as u64;
    }
    Ok(())
}

/// Raw pristine tensor read from disk without `mmap` or OS UBC caching.
#[derive(Clone, Debug)]
pub struct PristineTensor {
    pub name: String,
    pub dtype: SafetensorsDType,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

#[derive(PartialEq, Eq)]
struct AdapterIdentity {
    dev: u64,
    ino: u64,
    size: u64,
    modified: (i64, i64),
    changed: (i64, i64),
}

impl From<Metadata> for AdapterIdentity {
    fn from(meta: Metadata) -> Self {
        Self {
            dev: meta.dev(),
            ino: meta.ino(),
            size: meta.len(),
            modified: (meta.mtime(), meta.mtime_nsec()),
            changed: (meta.ctime(), meta.ctime_nsec()),
        }
    }
}

fn adapter_changed(path: &Path) -> LoraError {
    LoraError::InvalidSafetensors {
        path: path.to_owned(),
        detail: "LoRA adapter changed during or after preparation. Prepare the request again.".into(),
    }
}

/// Unique base-checkpoint source using `F_NOCACHE` + `16 KiB` page-aligned `pread`.
pub struct PristineSource {
    path: PathBuf,
    file: File,
    header: SafetensorsHeader,
    adapter_identity: Option<AdapterIdentity>,
}

impl PristineSource {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, LoraError> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path).map_err(|source| LoraError::Io {
            path: path.clone(),
            source,
        })?;
        Self::from_file(path, file)
    }

    pub(crate) fn from_file(path: PathBuf, file: File) -> Result<Self, LoraError> {
        enable_nocache(&file, &path)?;
        let header = SafetensorsHeader::read_from_fd(&file, &path)?;
        Ok(Self { path, file, header, adapter_identity: None })
    }

    fn open_adapter(path: &Path, flags: i32) -> Result<Self, LoraError> {
        let file = OpenOptions::new().read(true)
            .custom_flags(flags | libc::O_NONBLOCK)
            .open(path)
            .map_err(|source| LoraError::Io { path: path.to_owned(), source })?;
        let identity = file.metadata().map(AdapterIdentity::from).map_err(|_| adapter_changed(path))?;
        let mut source = Self::from_file(path.to_owned(), file)?;
        source.adapter_identity = Some(identity);
        source.validate_adapter_fd()?;
        Ok(source)
    }

    fn validate_adapter_fd(&self) -> Result<(), LoraError> {
        if let Some(expected) = &self.adapter_identity
            && self.file.metadata().map(AdapterIdentity::from).as_ref().ok() != Some(expected)
        {
            return Err(adapter_changed(&self.path));
        }
        Ok(())
    }

    pub(crate) fn file(&self) -> &File {
        &self.file
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn header(&self) -> &SafetensorsHeader {
        &self.header
    }

    pub fn read_tensor(&self, name: &str) -> Result<PristineTensor, LoraError> {
        self.validate_adapter_fd()?;
        let meta = self
            .header
            .tensors
            .get(name)
            .ok_or_else(|| LoraError::MissingBaseTensor {
                path: self.path.clone(),
                tensor: name.to_string(),
            })?;
        let byte_len = (meta.file_offset_end - meta.file_offset_start) as usize;
        let mut data = vec![0u8; byte_len];
        pread_nocache_aligned_range(
            &self.file,
            &self.path,
            self.header.file_len,
            meta.file_offset_start,
            meta.file_offset_end,
            &mut data,
        )?;
        self.validate_adapter_fd()?;
        Ok(PristineTensor {
            name: name.to_string(),
            dtype: meta.dtype,
            shape: meta.shape.clone(),
            data,
        })
    }

    pub fn read_tensor_into(
        &self,
        name: &str,
        out: &mut [u8],
    ) -> Result<(SafetensorsDType, Vec<usize>), LoraError> {
        self.validate_adapter_fd()?;
        let meta = self
            .header
            .tensors
            .get(name)
            .ok_or_else(|| LoraError::MissingBaseTensor {
                path: self.path.clone(),
                tensor: name.to_string(),
            })?;
        pread_nocache_aligned_range(
            &self.file,
            &self.path,
            self.header.file_len,
            meta.file_offset_start,
            meta.file_offset_end,
            out,
        )?;
        self.validate_adapter_fd()?;
        Ok((meta.dtype, meta.shape.clone()))
    }
}

pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut e = -14i32;
        let mut m = mant;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 0x1f {
        let f_mant = mant << 13;
        return f32::from_bits(sign | 0x7f80_0000 | f_mant);
    }
    let f_exp = (exp + 112) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

fn decode_scalar_f64(bytes: &[u8], dtype: SafetensorsDType) -> Option<f64> {
    match (dtype, bytes.len()) {
        (SafetensorsDType::F32, 4) => Some(f32::from_le_bytes(bytes.try_into().ok()?) as f64),
        (SafetensorsDType::F64, 8) => Some(f64::from_le_bytes(bytes.try_into().ok()?)),
        (SafetensorsDType::BF16, 2) => {
            Some(bf16_to_f32(u16::from_le_bytes(bytes.try_into().ok()?)) as f64)
        }
        (SafetensorsDType::F16, 2) => {
            Some(f16_to_f32(u16::from_le_bytes(bytes.try_into().ok()?)) as f64)
        }
        _ => None,
    }
}

/// Target slice in the base MOSS DiT model weights.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TargetSlice {
    pub tensor_name: String,
    pub target_rows: Range<u32>,
    pub lora_row_offset: u32,
    pub out_dim: u32,
    pub in_dim: u32,
    pub is_bias: bool,
    pub is_1d: bool,
}

#[derive(Clone, Debug)]
struct TargetEntry {
    canonical_module: String,
    weight_slices: Vec<TargetSlice>,
    bias_tensor: Option<TargetSlice>,
    total_out: u32,
    total_in: u32,
    weight_is_1d: bool,
}

/// Base model target vocabulary built directly from the base SafeTensors header
/// (or default 42-layer MOSS DiT schema), plus collision-checked Kohya underscore map.
#[derive(Clone, Debug)]
pub struct TargetModel {
    dotted: HashMap<String, TargetEntry>,
    underscore: HashMap<String, String>,
    non_float_tensors: HashMap<String, String>,
}

impl TargetModel {
    pub fn from_header(header: &SafetensorsHeader) -> Result<Self, LoraError> {
        let mut modules: BTreeMap<String, (&SafetensorsTensorMeta, Option<&SafetensorsTensorMeta>)> =
            BTreeMap::new();
        let mut non_float_tensors = HashMap::new();
        for (name, meta) in &header.tensors {
            if (name.ends_with(".weight") || name.ends_with(".bias")) && !meta.dtype.is_lora_float()
            {
                non_float_tensors.insert(name.clone(), meta.raw_dtype.clone());
            }
            if let Some(stem) = name.strip_suffix(".weight") {
                modules.entry(stem.to_string()).or_insert((meta, None)).0 = meta;
            } else if let Some(stem) = name.strip_suffix(".bias") {
                if let Some(entry) = modules.get_mut(stem) {
                    entry.1 = Some(meta);
                } else {
                    // Check if .weight arrives later in sorted order.
                    modules.insert(stem.to_string(), (meta, Some(meta)));
                }
            }
        }
        let mut specs = Vec::new();
        for (stem, (w_meta, b_meta)) in &modules {
            let weight_name = format!("{stem}.weight");
            if !header.tensors.contains_key(&weight_name) {
                continue;
            }
            let (out_dim, in_dim, is_1d) = match w_meta.shape.as_slice() {
                [out, inp] => (*out as u32, *inp as u32, false),
                [out] => (*out as u32, 1, true),
                _ => continue,
            };
            let bias_out = b_meta.and_then(|b| (b.shape.len() == 1).then_some(b.shape[0] as u32));
            specs.push((stem.clone(), out_dim, in_dim, is_1d, bias_out));
        }
        let mut model = Self::build_from_specs(&specs)?;
        model.non_float_tensors = non_float_tensors;
        Ok(model)
    }

    /// Default 42-layer MOSS-Image DiT vocabulary for dry-run / unit tests.
    pub fn moss_default() -> Self {
        let mut specs = Vec::new();
        for layer in 0..42 {
            specs.push((format!("layers.{layer}.proj.qkv"), 9216, 3072, false, None));
            specs.push((format!("layers.{layer}.proj.o"), 3072, 3072, false, None));
            specs.push((
                format!("layers.{layer}.proj.ffn_up_gate"),
                16384,
                3072,
                false,
                None,
            ));
            specs.push((
                format!("layers.{layer}.proj.ffn_down"),
                3072,
                8192,
                false,
                None,
            ));
            specs.push((format!("layers.{layer}.norm1"), 3072, 1, true, None));
            specs.push((format!("layers.{layer}.norm2"), 3072, 1, true, None));
            specs.push((format!("layers.{layer}.q_norm"), 128, 1, true, None));
            specs.push((format!("layers.{layer}.k_norm"), 128, 1, true, None));
        }
        specs.push(("text_embedder.proj".into(), 3072, 4096, false, Some(3072)));
        for block in 0..2 {
            specs.push((
                format!("text_embedder.blocks.{block}.qkv"),
                9216,
                3072,
                false,
                Some(9216),
            ));
            specs.push((
                format!("text_embedder.blocks.{block}.proj"),
                3072,
                3072,
                false,
                Some(3072),
            ));
            specs.push((
                format!("text_embedder.blocks.{block}.ffn_up"),
                8192,
                3072,
                false,
                Some(8192),
            ));
            specs.push((
                format!("text_embedder.blocks.{block}.ffn_gate"),
                8192,
                3072,
                false,
                Some(8192),
            ));
            specs.push((
                format!("text_embedder.blocks.{block}.ffn_down"),
                3072,
                8192,
                false,
                Some(3072),
            ));
            specs.push((
                format!("text_embedder.blocks.{block}.norm1"),
                3072,
                1,
                true,
                None,
            ));
            specs.push((
                format!("text_embedder.blocks.{block}.norm2"),
                3072,
                1,
                true,
                None,
            ));
            specs.push((
                format!("text_embedder.blocks.{block}.q_norm"),
                128,
                1,
                true,
                None,
            ));
            specs.push((
                format!("text_embedder.blocks.{block}.k_norm"),
                128,
                1,
                true,
                None,
            ));
        }
        specs.push(("time_embedding.0".into(), 3072, 256, false, Some(3072)));
        specs.push(("time_embedding.2".into(), 3072, 3072, false, Some(3072)));
        specs.push((
            "shared_block_modulation".into(),
            18432,
            3072,
            false,
            Some(18432),
        ));
        specs.push(("video_embedder".into(), 3072, 128, false, Some(3072)));
        specs.push((
            "video_head_modulation".into(),
            6144,
            3072,
            false,
            Some(6144),
        ));
        specs.push(("final_norm_video".into(), 3072, 1, true, None));
        specs.push(("final_linear_video".into(), 128, 3072, false, None));
        Self::build_from_specs(&specs).expect("default MOSS vocabulary has no collisions")
    }

    fn build_from_specs(specs: &[(String, u32, u32, bool, Option<u32>)]) -> Result<Self, LoraError> {
        let mut dotted = HashMap::new();
        let spec_map: HashMap<&str, (u32, u32, bool, Option<u32>)> = specs
            .iter()
            .map(|(n, o, i, d1, b)| (n.as_str(), (*o, *i, *d1, *b)))
            .collect();

        let insert_entry = |map: &mut HashMap<String, TargetEntry>,
                            key: String,
                            entry: TargetEntry| {
            map.insert(key, entry);
        };

        for (stem, out_dim, in_dim, is_1d, bias_out) in specs {
            let weight_name = format!("{stem}.weight");
            let bias_slice = bias_out.map(|bo| TargetSlice {
                tensor_name: format!("{stem}.bias"),
                target_rows: 0..bo,
                lora_row_offset: 0,
                out_dim: bo,
                in_dim: 1,
                is_bias: true,
                is_1d: true,
            });
            let base_entry = TargetEntry {
                canonical_module: stem.clone(),
                weight_slices: vec![TargetSlice {
                    tensor_name: weight_name.clone(),
                    target_rows: 0..*out_dim,
                    lora_row_offset: 0,
                    out_dim: *out_dim,
                    in_dim: *in_dim,
                    is_bias: false,
                    is_1d: *is_1d,
                }],
                bias_tensor: bias_slice.clone(),
                total_out: *out_dim,
                total_in: *in_dim,
                weight_is_1d: *is_1d,
            };
            insert_entry(&mut dotted, stem.clone(), base_entry.clone());

            if let Some(layer) = stem
                .strip_prefix("layers.")
                .and_then(|s| s.strip_suffix(".proj.qkv"))
            {
                if !*is_1d && *out_dim % 3 == 0 {
                    let d = *out_dim / 3;
                    for (idx, (proj_sub, attn_sub)) in
                        [("q", "q_proj"), ("k", "k_proj"), ("v", "v_proj")]
                            .into_iter()
                            .enumerate()
                    {
                        let r0 = (idx as u32) * d;
                        let r1 = r0 + d;
                        let slice_entry = TargetEntry {
                            canonical_module: format!("layers.{layer}.proj.{proj_sub}"),
                            weight_slices: vec![TargetSlice {
                                tensor_name: weight_name.clone(),
                                target_rows: r0..r1,
                                lora_row_offset: 0,
                                out_dim: d,
                                in_dim: *in_dim,
                                is_bias: false,
                                is_1d: false,
                            }],
                            bias_tensor: None,
                            total_out: d,
                            total_in: *in_dim,
                            weight_is_1d: false,
                        };
                        insert_entry(
                            &mut dotted,
                            format!("layers.{layer}.proj.{proj_sub}"),
                            slice_entry.clone(),
                        );
                        insert_entry(
                            &mut dotted,
                            format!("layers.{layer}.attention.{attn_sub}"),
                            slice_entry,
                        );
                    }
                    insert_entry(
                        &mut dotted,
                        format!("layers.{layer}.attention.qkv"),
                        base_entry,
                    );
                }
            } else if let Some(layer) = stem
                .strip_prefix("layers.")
                .and_then(|s| s.strip_suffix(".proj.o"))
            {
                insert_entry(
                    &mut dotted,
                    format!("layers.{layer}.attention.o_proj"),
                    base_entry.clone(),
                );
                insert_entry(
                    &mut dotted,
                    format!("layers.{layer}.attention.out_proj"),
                    base_entry,
                );
            } else if let Some(layer) = stem
                .strip_prefix("layers.")
                .and_then(|s| s.strip_suffix(".proj.ffn_up_gate"))
            {
                insert_entry(
                    &mut dotted,
                    format!("layers.{layer}.ffn.up_gate"),
                    base_entry,
                );
                if !*is_1d && *out_dim % 2 == 0 {
                    let f = *out_dim / 2;
                    for (idx, sub) in ["up", "gate"].into_iter().enumerate() {
                        let r0 = (idx as u32) * f;
                        let r1 = r0 + f;
                        let part_entry = TargetEntry {
                            canonical_module: format!("layers.{layer}.proj.ffn_{sub}"),
                            weight_slices: vec![TargetSlice {
                                tensor_name: weight_name.clone(),
                                target_rows: r0..r1,
                                lora_row_offset: 0,
                                out_dim: f,
                                in_dim: *in_dim,
                                is_bias: false,
                                is_1d: false,
                            }],
                            bias_tensor: None,
                            total_out: f,
                            total_in: *in_dim,
                            weight_is_1d: false,
                        };
                        insert_entry(
                            &mut dotted,
                            format!("layers.{layer}.proj.ffn_{sub}"),
                            part_entry.clone(),
                        );
                        insert_entry(
                            &mut dotted,
                            format!("layers.{layer}.ffn.{sub}"),
                            part_entry,
                        );
                    }
                }
            } else if let Some(layer) = stem
                .strip_prefix("layers.")
                .and_then(|s| s.strip_suffix(".proj.ffn_down"))
            {
                insert_entry(&mut dotted, format!("layers.{layer}.ffn.down"), base_entry);
            } else if let Some(layer) = stem
                .strip_prefix("layers.")
                .and_then(|s| s.strip_suffix(".q_norm"))
            {
                insert_entry(
                    &mut dotted,
                    format!("layers.{layer}.attention.q_norm"),
                    base_entry,
                );
            } else if let Some(layer) = stem
                .strip_prefix("layers.")
                .and_then(|s| s.strip_suffix(".k_norm"))
            {
                insert_entry(
                    &mut dotted,
                    format!("layers.{layer}.attention.k_norm"),
                    base_entry,
                );
            } else if let Some(block) = stem
                .strip_prefix("text_embedder.blocks.")
                .and_then(|s| s.strip_suffix(".qkv"))
            {
                if !*is_1d && *out_dim % 3 == 0 {
                    let d = *out_dim / 3;
                    for (idx, (proj_sub, attn_sub)) in
                        [("q", "q_proj"), ("k", "k_proj"), ("v", "v_proj")]
                            .into_iter()
                            .enumerate()
                    {
                        let r0 = (idx as u32) * d;
                        let r1 = r0 + d;
                        let slice_bias = bias_out.filter(|&bo| bo == *out_dim).map(|_| TargetSlice {
                            tensor_name: format!("{stem}.bias"),
                            target_rows: r0..r1,
                            lora_row_offset: 0,
                            out_dim: d,
                            in_dim: 1,
                            is_bias: true,
                            is_1d: true,
                        });
                        let slice_entry = TargetEntry {
                            canonical_module: format!("text_embedder.blocks.{block}.{proj_sub}"),
                            weight_slices: vec![TargetSlice {
                                tensor_name: weight_name.clone(),
                                target_rows: r0..r1,
                                lora_row_offset: 0,
                                out_dim: d,
                                in_dim: *in_dim,
                                is_bias: false,
                                is_1d: false,
                            }],
                            bias_tensor: slice_bias,
                            total_out: d,
                            total_in: *in_dim,
                            weight_is_1d: false,
                        };
                        insert_entry(
                            &mut dotted,
                            format!("text_embedder.blocks.{block}.{proj_sub}"),
                            slice_entry.clone(),
                        );
                        insert_entry(
                            &mut dotted,
                            format!("text_embedder.blocks.{block}.attention.{attn_sub}"),
                            slice_entry,
                        );
                    }
                    insert_entry(
                        &mut dotted,
                        format!("text_embedder.blocks.{block}.attention.qkv"),
                        base_entry,
                    );
                }
            } else if let Some(block) = stem
                .strip_prefix("text_embedder.blocks.")
                .and_then(|s| s.strip_suffix(".proj"))
            {
                insert_entry(
                    &mut dotted,
                    format!("text_embedder.blocks.{block}.attention.o_proj"),
                    base_entry.clone(),
                );
                insert_entry(
                    &mut dotted,
                    format!("text_embedder.blocks.{block}.attention.out_proj"),
                    base_entry,
                );
            }
        }

        // Bidirectional split-base support: if a base checkpoint has split q/k/v tensors
        // (e.g. `layers.N.proj.{q,k,v}.weight` or `layers.N.attention.{q_proj,k_proj,v_proj}.weight`),
        // also register fused `qkv` targets spanning the three base tensors.
        for (stem, _, _, _, _) in specs {
            if let Some(layer) = stem
                .strip_prefix("layers.")
                .and_then(|s| s.strip_suffix(".proj.q"))
            {
                let qk = format!("layers.{layer}.proj.q");
                let kk = format!("layers.{layer}.proj.k");
                let vk = format!("layers.{layer}.proj.v");
                if let (Some((qo, qi, false, _)), Some((ko, ki, false, _)), Some((vo, vi, false, _))) = (
                    spec_map.get(qk.as_str()),
                    spec_map.get(kk.as_str()),
                    spec_map.get(vk.as_str()),
                ) {
                    if qi == ki && ki == vi && qo == ko && ko == vo {
                        let d = *qo;
                        let fused = TargetEntry {
                            canonical_module: format!("layers.{layer}.proj.qkv"),
                            weight_slices: vec![
                                TargetSlice {
                                    tensor_name: format!("{qk}.weight"),
                                    target_rows: 0..d,
                                    lora_row_offset: 0,
                                    out_dim: d,
                                    in_dim: *qi,
                                    is_bias: false,
                                    is_1d: false,
                                },
                                TargetSlice {
                                    tensor_name: format!("{kk}.weight"),
                                    target_rows: 0..d,
                                    lora_row_offset: d,
                                    out_dim: d,
                                    in_dim: *qi,
                                    is_bias: false,
                                    is_1d: false,
                                },
                                TargetSlice {
                                    tensor_name: format!("{vk}.weight"),
                                    target_rows: 0..d,
                                    lora_row_offset: 2 * d,
                                    out_dim: d,
                                    in_dim: *qi,
                                    is_bias: false,
                                    is_1d: false,
                                },
                            ],
                            bias_tensor: None,
                            total_out: 3 * d,
                            total_in: *qi,
                            weight_is_1d: false,
                        };
                        dotted
                            .entry(format!("layers.{layer}.proj.qkv"))
                            .or_insert_with(|| fused.clone());
                        dotted
                            .entry(format!("layers.{layer}.attention.qkv"))
                            .or_insert(fused);
                        for (src, dst) in [
                            (qk, format!("layers.{layer}.attention.q_proj")),
                            (kk, format!("layers.{layer}.attention.k_proj")),
                            (vk, format!("layers.{layer}.attention.v_proj")),
                        ] {
                            if let Some(e) = dotted.get(&src).cloned() {
                                dotted.entry(dst).or_insert(e);
                            }
                        }
                    }
                }
            }
        }

        let mut underscore = HashMap::with_capacity(dotted.len());
        for key in dotted.keys() {
            let under = key.replace('.', "_");
            if let Some(prev) = underscore.insert(under.clone(), key.clone()) {
                return Err(LoraError::InvalidSafetensors {
                    path: PathBuf::from("<base-vocabulary>"),
                    detail: format!(
                        "Kohya underscore lookup collision on `{under}` between `{prev}` and `{key}`"
                    ),
                });
            }
        }
        Ok(Self {
            dotted,
            underscore,
            non_float_tensors: HashMap::new(),
        })
    }

    pub fn underscore_vocab_len(&self) -> usize {
        self.underscore.len()
    }

    fn resolve_module<'a>(&'a self, stem: &str, underscore_hint: bool) -> Option<&'a TargetEntry> {
        if !underscore_hint {
            if let Some(entry) = self.dotted.get(stem) {
                return Some(entry);
            }
        }
        if let Some(dotted_name) = self.underscore.get(stem) {
            return self.dotted.get(dotted_name);
        }
        if underscore_hint {
            if let Some(entry) = self.dotted.get(stem) {
                return Some(entry);
            }
        }
        None
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PartSuffix {
    Down,
    Up,
    Alpha,
    DiffWeight,
    DiffBias,
}

fn split_suffix(key: &str) -> Result<(&str, PartSuffix), &'static str> {
    const REJECT_SUFFIXES: &[(&str, &str)] = &[
        (".dora_scale", "DoRA magnitude/scale keys are not supported"),
        (
            ".lora_magnitude_vector",
            "DoRA magnitude/scale keys are not supported",
        ),
        (".hada_w1_a", "LoHa keys are not supported"),
        (".hada_w1_b", "LoHa keys are not supported"),
        (".hada_w2_a", "LoHa keys are not supported"),
        (".hada_w2_b", "LoHa keys are not supported"),
        (".hada_t1", "LoHa keys are not supported"),
        (".hada_t2", "LoHa keys are not supported"),
        (".lokr_w1", "LoKr keys are not supported"),
        (".lokr_w1_a", "LoKr keys are not supported"),
        (".lokr_w1_b", "LoKr keys are not supported"),
        (".lokr_w2", "LoKr keys are not supported"),
        (".lokr_w2_a", "LoKr keys are not supported"),
        (".lokr_w2_b", "LoKr keys are not supported"),
        (".lokr_t2", "LoKr keys are not supported"),
    ];
    for (bad, reason) in REJECT_SUFFIXES {
        if key.ends_with(bad) {
            return Err(reason);
        }
    }
    const SUFFIXES: &[(&str, PartSuffix)] = &[
        (".lora_linear_layer.down.weight", PartSuffix::Down),
        (".lora_linear_layer.up.weight", PartSuffix::Up),
        (".lora_A.default.weight", PartSuffix::Down),
        (".lora_B.default.weight", PartSuffix::Up),
        (".lora_down.weight", PartSuffix::Down),
        (".lora_up.weight", PartSuffix::Up),
        (".lora.down.weight", PartSuffix::Down),
        (".lora.up.weight", PartSuffix::Up),
        (".lora_A.weight", PartSuffix::Down),
        (".lora_B.weight", PartSuffix::Up),
        (".lora_down", PartSuffix::Down),
        (".lora_up", PartSuffix::Up),
        (".lora_A", PartSuffix::Down),
        (".lora_B", PartSuffix::Up),
        (".alpha", PartSuffix::Alpha),
        (".diff_b", PartSuffix::DiffBias),
        (".diff", PartSuffix::DiffWeight),
    ];
    for (suffix, kind) in SUFFIXES {
        if let Some(stem) = key.strip_suffix(suffix) {
            return Ok((stem, *kind));
        }
    }
    Err("unrecognized LoRA tensor suffix (fail-closed)")
}

fn strip_outer_prefix(stem: &str) -> Result<(&str, bool), &'static str> {
    if stem.starts_with("lora_te_")
        || stem.starts_with("lora_te1_")
        || stem.starts_with("lora_te2_")
        || stem.starts_with("text_encoder.")
        || stem.starts_with("model.language_model.")
    {
        return Err("Text Encoder LoRA keys are not supported");
    }
    let stem = stem.strip_prefix("base_model.model.").unwrap_or(stem);
    if let Some(rest) = stem.strip_prefix("transformer.") {
        return Ok((rest, false));
    }
    if let Some(rest) = stem.strip_prefix("diffusion_model.") {
        return Ok((rest, false));
    }
    if let Some(rest) = stem.strip_prefix("lora_unet_") {
        return Ok((rest, true));
    }
    if let Some(rest) = stem.strip_prefix("lycoris_") {
        return Ok((rest, !rest.contains('.')));
    }
    Ok((stem, false))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlphaSource {
    Tensor,
    AdapterConfig,
    MetadataAlpha,
    DefaultRank,
    Diff,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AdapterOpKind {
    LowRank { rank: u32 },
    FullWeight,
    FullBias,
}

/// Single normalized fusion operation targeting a slice of a base MOSS DiT tensor.
#[derive(Clone, Debug)]
pub struct LoraOp {
    pub file_index: usize,
    pub source_path: PathBuf,
    pub target_tensor: String,
    pub target_rows: Range<u32>,
    pub lora_row_offset: u32,
    pub out_dim: u32,
    pub in_dim: u32,
    pub is_bias: bool,
    pub is_1d: bool,
    pub kind: AdapterOpKind,
    pub effective_scale: f32,
    pub alpha_source: AlphaSource,
    pub down_tensor: Option<String>,
    pub up_tensor: Option<String>,
    pub diff_tensor: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct NormalizedFileReceipt {
    pub path: PathBuf,
    pub sha256: String,
    pub user_scale: f32,
    pub adapters: usize,
    pub ops: usize,
    pub alpha_sources: Vec<AlphaSource>,
}

#[derive(Clone, Debug)]
pub struct LoraPlan {
    pub variant_key: VariantKey,
    pub files: Vec<NormalizedFileReceipt>,
    pub ops: Vec<LoraOp>,
    pub touched_tensors: BTreeSet<String>,
}

impl LoraPlan {
    pub fn empty() -> Self {
        Self {
            variant_key: VariantKey::base(),
            files: Vec::new(),
            ops: Vec::new(),
            touched_tensors: BTreeSet::new(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }
}

/// Canonical variant identity hashed over ordered `(canonical_lora_sha256, scale.to_bits())`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub struct VariantKey(pub [u8; 32]);

impl VariantKey {
    pub fn base() -> Self {
        Self::from_layers(&[])
    }

    pub fn from_layers(layers: &[([u8; 32], f32)]) -> Self {
        let mut h = Sha256::new();
        h.update(b"vesperforge.moss.variant.v1\0");
        h.update(&(layers.len() as u64).to_le_bytes());
        for &(sha, scale) in layers {
            h.update(&sha);
            let bits = if scale == 0.0 {
                0.0f32.to_bits()
            } else {
                scale.to_bits()
            };
            h.update(&bits.to_le_bytes());
        }
        Self(h.finalize())
    }

    pub fn to_hex(self) -> String {
        hex_sha256(&self.0)
    }
}

impl fmt::Display for VariantKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex()[..16])
    }
}

#[derive(Default)]
struct ModuleGroup<'a> {
    canonical_key: String,
    entry: Option<&'a TargetEntry>,
    down: Option<(String, &'a SafetensorsTensorMeta)>,
    up: Option<(String, &'a SafetensorsTensorMeta)>,
    alpha: Option<(String, &'a SafetensorsTensorMeta)>,
    diff_weight: Option<(String, &'a SafetensorsTensorMeta)>,
    diff_bias: Option<(String, &'a SafetensorsTensorMeta)>,
}

struct MetadataAlpha {
    default_alpha: Option<(f64, AlphaSource)>,
    use_rslora: bool,
    per_module: HashMap<String, f64>,
}

fn parse_metadata_alpha(metadata: &BTreeMap<String, String>) -> MetadataAlpha {
    let mut out = MetadataAlpha {
        default_alpha: None,
        use_rslora: false,
        per_module: HashMap::new(),
    };
    if let Some(cfg_str) = metadata.get("adapter_config") {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(cfg_str) {
            if let Some(rs) = val.get("use_rslora").and_then(|v| v.as_bool()) {
                out.use_rslora = rs;
            }
            if let Some(a) = val.get("lora_alpha").and_then(|v| v.as_f64()) {
                if a.is_finite() {
                    out.default_alpha = Some((a, AlphaSource::AdapterConfig));
                }
            }
            if let Some(mods) = val.get("modules").and_then(|v| v.as_object()) {
                for (name, mval) in mods {
                    if let Some(a) = mval.get("alpha").and_then(|v| v.as_f64()) {
                        if a.is_finite() {
                            out.per_module.insert(name.clone(), a);
                        }
                    }
                }
            }
        }
    }
    if let Some(lam_str) = metadata.get("lora_adapter_metadata") {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(lam_str) {
            if let Some(rs) = val.get("use_rslora").and_then(|v| v.as_bool()) {
                out.use_rslora = rs;
            }
            if out.default_alpha.is_none() {
                if let Some(a) = val.get("lora_alpha").and_then(|v| v.as_f64()) {
                    if a.is_finite() {
                        out.default_alpha = Some((a, AlphaSource::MetadataAlpha));
                    }
                }
            }
        }
    }
    if let Some(rs_str) = metadata.get("use_rslora") {
        if rs_str == "true" || rs_str == "True" || rs_str == "1" {
            out.use_rslora = true;
        }
    }
    if out.default_alpha.is_none() {
        for key in [
            "ss_network_alpha",
            "lora_alpha",
            "transformer.lora_alpha",
            "diffusion_model.lora_alpha",
        ] {
            if let Some(raw) = metadata.get(key) {
                if let Ok(a) = raw.trim().parse::<f64>() {
                    if a.is_finite() {
                        out.default_alpha = Some((a, AlphaSource::MetadataAlpha));
                        break;
                    }
                }
            }
        }
    }
    out
}

/// A normalized plan and the read-only descriptors used to validate and price its factors.
pub struct PreparedLoras {
    plan: LoraPlan,
    sources: HashMap<PathBuf, PristineSource>,
}

impl PreparedLoras {
    pub fn plan(&self) -> &LoraPlan {
        &self.plan
    }

    pub fn source_header(&self, path: &Path) -> Option<&SafetensorsHeader> {
        self.sources.get(path).map(PristineSource::header)
    }

    /// Reject replaced paths and in-place edits before device allocations.
    pub fn validate(&self) -> Result<(), LoraError> {
        for source in self.sources.values() {
            source.validate_adapter_fd()?;
            if fs::metadata(source.path()).map(AdapterIdentity::from).ok() != source.adapter_identity {
                return Err(adapter_changed(source.path()));
            }
        }
        Ok(())
    }

    pub(crate) fn into_parts(self) -> (LoraPlan, HashMap<PathBuf, PristineSource>) {
        (self.plan, self.sources)
    }
}

/// Normalize an ordered list of LoRA files against `target` with strict Fail-Closed checks.
pub fn normalize_lora_layers(
    layers: &[MossLoraLayer],
    target: &TargetModel,
) -> Result<LoraPlan, LoraError> {
    Ok(prepare_lora_layers_with_flags(layers, target, 0)?.plan)
}

/// Bind normalization, factor headers and later factor reads to the same descriptors.
pub fn prepare_lora_layers(
    layers: &[MossLoraLayer],
    target: &TargetModel,
) -> Result<PreparedLoras, LoraError> {
    prepare_lora_layers_with_flags(layers, target, libc::O_NOFOLLOW)
}

fn prepare_lora_layers_with_flags(
    layers: &[MossLoraLayer],
    target: &TargetModel,
    flags: i32,
) -> Result<PreparedLoras, LoraError> {
    let mut sources = HashMap::new();
    let mut file_keys = Vec::with_capacity(layers.len());
    let mut receipts = Vec::with_capacity(layers.len());
    let mut ops = Vec::new();
    let mut touched_tensors = BTreeSet::new();

    for (file_index, layer) in layers.iter().enumerate() {
        let path = PathBuf::from(&layer.path);
        if !layer.scale.is_finite() {
            return Err(LoraError::InvalidScale {
                path,
                scale: layer.scale,
            });
        }
        let source = match sources.entry(path.clone()) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => {
                entry.insert(PristineSource::open_adapter(&path, flags)?)
            }
        };
        let sha256 = sha256_fd(source.file(), &path)?;
        source.validate_adapter_fd()?;
        file_keys.push((sha256, layer.scale));
        let header = source.header();
        if header.tensors.is_empty() {
            return Err(LoraError::InvalidSafetensors {
                path,
                detail: "LoRA file contains zero tensors".into(),
            });
        }
        let meta_alpha = parse_metadata_alpha(&header.metadata);
        let mut groups: BTreeMap<String, ModuleGroup<'_>> = BTreeMap::new();

        for (raw_key, tmeta) in &header.tensors {
            let (stem, suffix) =
                split_suffix(raw_key).map_err(|reason| LoraError::UnsupportedTensorKey {
                    path: path.clone(),
                    key: raw_key.clone(),
                    reason: reason.to_string(),
                })?;
            let (stripped, underscore_hint) =
                strip_outer_prefix(stem).map_err(|reason| LoraError::UnsupportedTensorKey {
                    path: path.clone(),
                    key: raw_key.clone(),
                    reason: reason.to_string(),
                })?;
            let entry = target
                .resolve_module(stripped, underscore_hint)
                .ok_or_else(|| LoraError::UnsupportedTensorKey {
                    path: path.clone(),
                    key: raw_key.clone(),
                    reason: format!("unknown MOSS DiT module `{stripped}`"),
                })?;
            if !tmeta.dtype.is_supported_float() {
                return Err(LoraError::InvalidDtype {
                    path: path.clone(),
                    key: raw_key.clone(),
                    dtype: tmeta.raw_dtype.clone(),
                });
            }
            if suffix != PartSuffix::Alpha && !tmeta.dtype.is_lora_float() {
                return Err(LoraError::InvalidDtype {
                    path: path.clone(),
                    key: raw_key.clone(),
                    dtype: tmeta.raw_dtype.clone(),
                });
            }
            let group_key = if underscore_hint || stripped != entry.canonical_module {
                // Keep aliases distinct only if they resolve to different canonical slices.
                // `proj.q` and `attention.q_proj` map to the same canonical module.
                entry.canonical_module.clone()
            } else {
                entry.canonical_module.clone()
            };
            let grp = groups.entry(group_key.clone()).or_insert_with(|| ModuleGroup {
                canonical_key: group_key,
                entry: Some(entry),
                ..Default::default()
            });
            match suffix {
                PartSuffix::Down => {
                    if grp.down.is_some() {
                        return Err(LoraError::InvalidSafetensors {
                            path: path.clone(),
                            detail: format!("duplicate down tensor for `{}`", grp.canonical_key),
                        });
                    }
                    grp.down = Some((raw_key.clone(), tmeta));
                }
                PartSuffix::Up => {
                    if grp.up.is_some() {
                        return Err(LoraError::InvalidSafetensors {
                            path: path.clone(),
                            detail: format!("duplicate up tensor for `{}`", grp.canonical_key),
                        });
                    }
                    grp.up = Some((raw_key.clone(), tmeta));
                }
                PartSuffix::Alpha => {
                    if grp.alpha.is_some() {
                        return Err(LoraError::InvalidSafetensors {
                            path: path.clone(),
                            detail: format!("duplicate alpha tensor for `{}`", grp.canonical_key),
                        });
                    }
                    grp.alpha = Some((raw_key.clone(), tmeta));
                }
                PartSuffix::DiffWeight => {
                    if grp.diff_weight.is_some() {
                        return Err(LoraError::InvalidSafetensors {
                            path: path.clone(),
                            detail: format!("duplicate .diff tensor for `{}`", grp.canonical_key),
                        });
                    }
                    grp.diff_weight = Some((raw_key.clone(), tmeta));
                }
                PartSuffix::DiffBias => {
                    if grp.diff_bias.is_some() {
                        return Err(LoraError::InvalidSafetensors {
                            path: path.clone(),
                            detail: format!("duplicate .diff_b tensor for `{}`", grp.canonical_key),
                        });
                    }
                    grp.diff_bias = Some((raw_key.clone(), tmeta));
                }
            }
        }

        let mut file_adapters = 0usize;
        let mut file_ops = 0usize;
        let mut alpha_sources = Vec::new();

        for (mod_name, grp) in groups {
            let entry = grp.entry.expect("group has target entry");

            if grp.down.is_some() || grp.up.is_some() || grp.alpha.is_some() {
                let (down_key, down_meta) = grp.down.ok_or_else(|| LoraError::IncompleteAdapter {
                    path: path.clone(),
                    module: mod_name.clone(),
                    missing: "lora_A / lora_down",
                })?;
                let (up_key, up_meta) = grp.up.ok_or_else(|| LoraError::IncompleteAdapter {
                    path: path.clone(),
                    module: mod_name.clone(),
                    missing: "lora_B / lora_up",
                })?;
                if entry.weight_is_1d {
                    return Err(LoraError::UnsupportedTensorKey {
                        path: path.clone(),
                        key: down_key,
                        reason: "low-rank LoRA cannot target 1D norm weights (use .diff)".into(),
                    });
                }
                if down_meta.shape.len() != 2 || down_meta.shape[1] != entry.total_in as usize {
                    return Err(LoraError::InvalidShape {
                        path: path.clone(),
                        key: down_key,
                        expected: format!("[rank, {}]", entry.total_in),
                        actual: down_meta.shape.clone(),
                    });
                }
                let rank = down_meta.shape[0];
                if rank == 0
                    || up_meta.shape.len() != 2
                    || up_meta.shape[0] != entry.total_out as usize
                    || up_meta.shape[1] != rank
                {
                    return Err(LoraError::InvalidShape {
                        path: path.clone(),
                        key: up_key,
                        expected: format!("[{}, {rank}]", entry.total_out),
                        actual: up_meta.shape.clone(),
                    });
                }
                let (alpha_val, alpha_src) = if let Some((alpha_key, alpha_meta)) = grp.alpha {
                    let elem_count: usize = alpha_meta.shape.iter().product();
                    if elem_count != 1 {
                        return Err(LoraError::InvalidShape {
                            path: path.clone(),
                            key: alpha_key,
                            expected: "scalar [] or [1]".into(),
                            actual: alpha_meta.shape.clone(),
                        });
                    }
                    let byte_len =
                        (alpha_meta.file_offset_end - alpha_meta.file_offset_start) as usize;
                    let mut buf = vec![0u8; byte_len];
                    pread_nocache_aligned_range(
                        source.file(),
                        &path,
                        header.file_len,
                        alpha_meta.file_offset_start,
                        alpha_meta.file_offset_end,
                        &mut buf,
                    )?;
                    let val = decode_scalar_f64(&buf, alpha_meta.dtype).ok_or_else(|| {
                        LoraError::InvalidDtype {
                            path: path.clone(),
                            key: alpha_key.clone(),
                            dtype: alpha_meta.raw_dtype.clone(),
                        }
                    })?;
                    if !val.is_finite() {
                        return Err(LoraError::InvalidSafetensors {
                            path: path.clone(),
                            detail: format!("non-finite .alpha value in `{alpha_key}`"),
                        });
                    }
                    (val, AlphaSource::Tensor)
                } else if let Some(&a) = meta_alpha.per_module.get(&mod_name) {
                    (a, AlphaSource::AdapterConfig)
                } else if let Some((a, src)) = meta_alpha.default_alpha {
                    (a, src)
                } else {
                    (rank as f64, AlphaSource::DefaultRank)
                };
                let denom = if meta_alpha.use_rslora && alpha_src != AlphaSource::Tensor {
                    (rank as f64).sqrt()
                } else {
                    rank as f64
                };
                let effective_scale = (f64::from(layer.scale) * (alpha_val / denom)) as f32;
                if !effective_scale.is_finite() {
                    return Err(LoraError::InvalidScale {
                        path: path.clone(),
                        scale: effective_scale,
                    });
                }
                file_adapters += 1;
                if !alpha_sources.contains(&alpha_src) {
                    alpha_sources.push(alpha_src);
                }
                for slice in &entry.weight_slices {
                    if let Some(dtype) = target.non_float_tensors.get(&slice.tensor_name) {
                        return Err(LoraError::UnsupportedTensorKey {
                            path: path.clone(),
                            key: down_key.clone(),
                            reason: format!(
                                "static LoRA fusion does not support non-float base tensor `{}` ({dtype})",
                                slice.tensor_name
                            ),
                        });
                    }
                    touched_tensors.insert(slice.tensor_name.clone());
                    ops.push(LoraOp {
                        file_index,
                        source_path: path.clone(),
                        target_tensor: slice.tensor_name.clone(),
                        target_rows: slice.target_rows.clone(),
                        lora_row_offset: slice.lora_row_offset,
                        out_dim: slice.out_dim,
                        in_dim: slice.in_dim,
                        is_bias: false,
                        is_1d: false,
                        kind: AdapterOpKind::LowRank { rank: rank as u32 },
                        effective_scale,
                        alpha_source: alpha_src,
                        down_tensor: Some(down_key.clone()),
                        up_tensor: Some(up_key.clone()),
                        diff_tensor: None,
                    });
                    file_ops += 1;
                }
            }

            if let Some((diff_key, diff_meta)) = grp.diff_weight {
                let expected_shape = if entry.weight_is_1d {
                    vec![entry.total_out as usize]
                } else {
                    vec![entry.total_out as usize, entry.total_in as usize]
                };
                if diff_meta.shape != expected_shape {
                    return Err(LoraError::InvalidShape {
                        path: path.clone(),
                        key: diff_key,
                        expected: format!("{expected_shape:?}"),
                        actual: diff_meta.shape.clone(),
                    });
                }
                file_adapters += 1;
                if !alpha_sources.contains(&AlphaSource::Diff) {
                    alpha_sources.push(AlphaSource::Diff);
                }
                for slice in &entry.weight_slices {
                    if let Some(dtype) = target.non_float_tensors.get(&slice.tensor_name) {
                        return Err(LoraError::UnsupportedTensorKey {
                            path: path.clone(),
                            key: diff_key.clone(),
                            reason: format!(
                                "static LoRA fusion does not support non-float base tensor `{}` ({dtype})",
                                slice.tensor_name
                            ),
                        });
                    }
                    touched_tensors.insert(slice.tensor_name.clone());
                    ops.push(LoraOp {
                        file_index,
                        source_path: path.clone(),
                        target_tensor: slice.tensor_name.clone(),
                        target_rows: slice.target_rows.clone(),
                        lora_row_offset: slice.lora_row_offset,
                        out_dim: slice.out_dim,
                        in_dim: slice.in_dim,
                        is_bias: false,
                        is_1d: slice.is_1d,
                        kind: AdapterOpKind::FullWeight,
                        effective_scale: layer.scale,
                        alpha_source: AlphaSource::Diff,
                        down_tensor: None,
                        up_tensor: None,
                        diff_tensor: Some(diff_key.clone()),
                    });
                    file_ops += 1;
                }
            }

            if let Some((diffb_key, diffb_meta)) = grp.diff_bias {
                let bias_slice =
                    entry
                        .bias_tensor
                        .as_ref()
                        .ok_or_else(|| LoraError::UnsupportedTensorKey {
                            path: path.clone(),
                            key: diffb_key.clone(),
                            reason: format!(
                                "target `{mod_name}` has no bias tensor in base model"
                            ),
                        })?;
                if diffb_meta.shape != [bias_slice.out_dim as usize] {
                    return Err(LoraError::InvalidShape {
                        path: path.clone(),
                        key: diffb_key,
                        expected: format!("[{}]", bias_slice.out_dim),
                        actual: diffb_meta.shape.clone(),
                    });
                }
                file_adapters += 1;
                if !alpha_sources.contains(&AlphaSource::Diff) {
                    alpha_sources.push(AlphaSource::Diff);
                }
                if let Some(dtype) = target.non_float_tensors.get(&bias_slice.tensor_name) {
                    return Err(LoraError::UnsupportedTensorKey {
                        path: path.clone(),
                        key: diffb_key.clone(),
                        reason: format!(
                            "static LoRA fusion does not support non-float base tensor `{}` ({dtype})",
                            bias_slice.tensor_name
                        ),
                    });
                }
                touched_tensors.insert(bias_slice.tensor_name.clone());
                ops.push(LoraOp {
                    file_index,
                    source_path: path.clone(),
                    target_tensor: bias_slice.tensor_name.clone(),
                    target_rows: bias_slice.target_rows.clone(),
                    lora_row_offset: bias_slice.lora_row_offset,
                    out_dim: bias_slice.out_dim,
                    in_dim: 1,
                    is_bias: true,
                    is_1d: true,
                    kind: AdapterOpKind::FullBias,
                    effective_scale: layer.scale,
                    alpha_source: AlphaSource::Diff,
                    down_tensor: None,
                    up_tensor: None,
                    diff_tensor: Some(diffb_key),
                });
                file_ops += 1;
            }
        }

        receipts.push(NormalizedFileReceipt {
            path,
            sha256: hex_sha256(&sha256),
            user_scale: layer.scale,
            adapters: file_adapters,
            ops: file_ops,
            alpha_sources,
        });
    }

    let variant_key = VariantKey::from_layers(&file_keys);
    let prepared = PreparedLoras {
        plan: LoraPlan { variant_key, files: receipts, ops, touched_tensors },
        sources,
    };
    prepared.validate()?;
    Ok(prepared)
}

#[derive(Clone, Debug)]
struct LiveSlot {
    variant_key: VariantKey,
    generation: u64,
    active_readers: usize,
    touched_tensors: BTreeSet<String>,
}

#[derive(Debug)]
struct LeaseInner {
    max_live_variants: usize,
    next_generation: u64,
    slots: Vec<LiveSlot>,
}

/// RAII lease guard keeping `active_readers > 0` until dropped after GPU fence completion.
pub struct VariantLease {
    inner: Arc<Mutex<LeaseInner>>,
    slot_index: usize,
    variant_key: VariantKey,
    generation: u64,
}

impl VariantLease {
    pub fn variant_key(&self) -> VariantKey {
        self.variant_key
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn slot_index(&self) -> usize {
        self.slot_index
    }
}

impl Drop for VariantLease {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.inner.lock() {
            if let Some(slot) = guard.slots.get_mut(self.slot_index) {
                if slot.variant_key == self.variant_key && slot.generation == self.generation {
                    slot.active_readers = slot.active_readers.saturating_sub(1);
                }
            }
        }
    }
}

pub enum AcquireOutcome {
    /// Requested `VariantKey` is already fused and live: zero I/O direct reuse.
    Hit(VariantLease),
    /// A free slot (zero in-flight readers) is ready to be swapped atomically.
    NeedsSwap(PendingSwap),
}

pub struct PendingSwap {
    inner: Arc<Mutex<LeaseInner>>,
    slot_index: usize,
    target_variant: VariantKey,
    previous_variant: Option<VariantKey>,
    previous_touched: BTreeSet<String>,
}

impl PendingSwap {
    pub fn previous_variant(&self) -> Option<VariantKey> {
        self.previous_variant
    }

    pub fn previous_touched(&self) -> &BTreeSet<String> {
        &self.previous_touched
    }

    /// Union of tensors modified by the previous variant and the new plan.
    pub fn tensors_to_restore(&self, new_touched: &BTreeSet<String>) -> BTreeSet<String> {
        self.previous_touched.union(new_touched).cloned().collect()
    }

    /// Commit the slot transition after GPU fence + pristine reload/fusion finishes.
    pub fn commit(self, new_touched: BTreeSet<String>) -> VariantLease {
        let mut guard = self.inner.lock().expect("lease mutex poisoned");
        guard.next_generation += 1;
        let generation = guard.next_generation;
        let slot = LiveSlot {
            variant_key: self.target_variant,
            generation,
            active_readers: 1,
            touched_tensors: new_touched,
        };
        if self.slot_index < guard.slots.len() {
            guard.slots[self.slot_index] = slot;
        } else {
            guard.slots.push(slot);
        }
        VariantLease {
            inner: Arc::clone(&self.inner),
            slot_index: self.slot_index,
            variant_key: self.target_variant,
            generation,
        }
    }
}

/// Generation lease tracker for fused model variants (default `max_live_variants = 1`).
#[derive(Clone, Debug)]
pub struct VariantLeaseManager {
    inner: Arc<Mutex<LeaseInner>>,
}

impl Default for VariantLeaseManager {
    fn default() -> Self {
        Self::new(1)
    }
}

impl VariantLeaseManager {
    pub fn new(max_live_variants: usize) -> Self {
        let cap = max_live_variants.max(1);
        Self {
            inner: Arc::new(Mutex::new(LeaseInner {
                max_live_variants: cap,
                next_generation: 1,
                slots: vec![LiveSlot {
                    variant_key: VariantKey::base(),
                    generation: 1,
                    active_readers: 0,
                    touched_tensors: BTreeSet::new(),
                }],
            })),
        }
    }

    pub fn max_live_variants(&self) -> usize {
        self.inner.lock().unwrap().max_live_variants
    }

    pub fn current_variant(&self) -> Option<VariantKey> {
        let guard = self.inner.lock().unwrap();
        guard.slots.last().map(|s| s.variant_key)
    }

    pub fn active_readers(&self) -> usize {
        let guard = self.inner.lock().unwrap();
        guard.slots.iter().map(|s| s.active_readers).sum()
    }

    pub fn begin_acquire(&self, requested: VariantKey) -> Result<AcquireOutcome, LoraError> {
        let mut guard = self.inner.lock().unwrap();
        if let Some((idx, slot)) = guard
            .slots
            .iter_mut()
            .enumerate()
            .find(|(_, s)| s.variant_key == requested)
        {
            slot.active_readers += 1;
            return Ok(AcquireOutcome::Hit(VariantLease {
                inner: Arc::clone(&self.inner),
                slot_index: idx,
                variant_key: slot.variant_key,
                generation: slot.generation,
            }));
        }
        if guard.slots.len() < guard.max_live_variants {
            let slot_index = guard.slots.len();
            return Ok(AcquireOutcome::NeedsSwap(PendingSwap {
                inner: Arc::clone(&self.inner),
                slot_index,
                target_variant: requested,
                previous_variant: None,
                previous_touched: BTreeSet::new(),
            }));
        }
        let Some((slot_index, _)) = guard
            .slots
            .iter()
            .enumerate()
            .min_by_key(|(_, s)| (s.active_readers > 0, s.generation))
        else {
            unreachable!("max_live_variants >= 1");
        };
        let victim = &guard.slots[slot_index];
        if victim.active_readers > 0 {
            return Err(LoraError::VariantBusy {
                requested,
                active_readers: victim.active_readers,
            });
        }
        Ok(AcquireOutcome::NeedsSwap(PendingSwap {
            inner: Arc::clone(&self.inner),
            slot_index,
            target_variant: requested,
            previous_variant: Some(victim.variant_key),
            previous_touched: victim.touched_tensors.clone(),
        }))
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moss_bound_adapter_rejects_in_place_changes_before_factor_read() {
        use std::io::Write as _;

        let path = std::env::temp_dir()
            .join(format!("vf_moss_bound_adapter_{}.safetensors", std::process::id()));
        let header = br#"{"factor":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#;
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(header);
        file.extend_from_slice(&[0, 0]);
        let mut writer = OpenOptions::new().write(true).create_new(true).open(&path).unwrap();
        writer.write_all(&file).unwrap();

        let source = PristineSource::open_adapter(&path, libc::O_NOFOLLOW).unwrap();
        let initial = source.read_tensor("factor");
        writer.set_len(header.len() as u64 + 12).unwrap();
        let changed = source.read_tensor("factor");
        fs::remove_file(&path).unwrap();

        assert_eq!(initial.unwrap().data, [0, 0]);
        assert!(changed.err().unwrap().to_string().contains("LoRA adapter changed"));
    }
}
