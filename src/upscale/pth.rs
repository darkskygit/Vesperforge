//! Python-free checkpoint reader for super-resolution weights.
//!
//! Three containers are understood:
//!
//! 1. `.safetensors` (with optional `__metadata__`, e.g. `vf.cugan.pro=true`);
//! 2. PyTorch ZIP checkpoints (`<prefix>/data.pkl` + `<prefix>/data/<key>`,
//!    STORE or DEFLATE members);
//! 3. legacy PyTorch streams (magic number, protocol `1001`, system info,
//!    object, storage key list, then `u64` element counts followed by raw
//!    storage bytes).
//!
//! Pickle streams are *interpreted as data*: only a fixed opcode set and the
//! globals `collections.OrderedDict`, `torch._utils._rebuild_tensor_v2`,
//! `torch._utils._rebuild_parameter` and `torch.<Type>Storage` are accepted.
//! Nothing is ever called or imported; any other global, opcode or malformed
//! structure is a hard error.

use std::{
    collections::{BTreeMap, HashMap},
    ffi::{c_int, c_uint, c_ulong},
    fmt, fs,
    path::Path,
};

/// Bounds that keep a hostile file from exhausting memory or time.
const MAX_FILE: usize = 4 << 30;
const MAX_PICKLE_OPS: usize = 50_000_000;
const MAX_STACK: usize = 1 << 20;
const MAX_MEMO: usize = 1 << 22;
const MAX_STRING: usize = 1 << 20;
const MAX_TENSORS: usize = 1 << 16;
const MAX_RANK: usize = 8;
const MAX_ZIP_ENTRIES: usize = 1 << 17;

/// Magic number written first by legacy `torch.save`.
const LEGACY_MAGIC: u128 = 0x1950a86a20f9469cfc6c;
const LEGACY_PROTOCOL: i64 = 1001;

#[derive(Debug)]
pub struct PthError(pub String);

impl fmt::Display for PthError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for PthError {}

impl From<std::io::Error> for PthError {
    fn from(error: std::io::Error) -> Self {
        Self(error.to_string())
    }
}

fn err<T>(message: impl Into<String>) -> Result<T, PthError> {
    Err(PthError(message.into()))
}

pub type Result<T, E = PthError> = std::result::Result<T, E>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    F64,
    F32,
    F16,
    BF16,
    I64,
    I32,
    I16,
    I8,
    U8,
    Bool,
}

impl DType {
    pub fn size(self) -> usize {
        match self {
            Self::F64 | Self::I64 => 8,
            Self::F32 | Self::I32 => 4,
            Self::F16 | Self::BF16 | Self::I16 => 2,
            Self::I8 | Self::U8 | Self::Bool => 1,
        }
    }

    fn from_storage(name: &str) -> Option<Self> {
        Some(match name {
            "DoubleStorage" => Self::F64,
            "FloatStorage" => Self::F32,
            "HalfStorage" => Self::F16,
            "BFloat16Storage" => Self::BF16,
            "LongStorage" => Self::I64,
            "IntStorage" => Self::I32,
            "ShortStorage" => Self::I16,
            "CharStorage" => Self::I8,
            "ByteStorage" => Self::U8,
            "BoolStorage" => Self::Bool,
            _ => return None,
        })
    }

    fn from_safetensors(name: &str) -> Option<Self> {
        Some(match name {
            "F64" => Self::F64,
            "F32" => Self::F32,
            "F16" => Self::F16,
            "BF16" => Self::BF16,
            "I64" => Self::I64,
            "I32" => Self::I32,
            "I16" => Self::I16,
            "I8" => Self::I8,
            "U8" => Self::U8,
            "BOOL" => Self::Bool,
            _ => return None,
        })
    }

    pub fn safetensors_name(self) -> &'static str {
        match self {
            Self::F64 => "F64",
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::I64 => "I64",
            Self::I32 => "I32",
            Self::I16 => "I16",
            Self::I8 => "I8",
            Self::U8 => "U8",
            Self::Bool => "BOOL",
        }
    }
}

/// A dense, row-major, little-endian host tensor.
#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

impl Tensor {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// Exact widening to `f32` for floating storages (`f64` is rounded).
    pub fn to_f32(&self) -> Result<Vec<f32>> {
        let n = self.numel();
        let mut out = Vec::with_capacity(n);
        match self.dtype {
            DType::F32 => out.extend(
                self.data.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
            ),
            DType::F16 => out.extend(
                self.data.chunks_exact(2).map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]]))),
            ),
            DType::BF16 => out.extend(self.data.chunks_exact(2).map(|b| {
                f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16)
            })),
            DType::F64 => out.extend(self.data.chunks_exact(8).map(|b| {
                f64::from_le_bytes(b.try_into().expect("chunk of 8")) as f32
            })),
            other => return err(format!("tensor dtype {other:?} is not floating point")),
        }
        if out.len() != n {
            return err("tensor byte length does not match its shape");
        }
        Ok(out)
    }
}

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h >> 15) << 31;
    let exp = u32::from((h >> 10) & 0x1f);
    let frac = u32::from(h & 0x3ff);
    let bits = match (exp, frac) {
        (0, 0) => sign,
        (0, _) => {
            // Subnormal: normalise.
            let mut e = 127 - 15 + 1;
            let mut f = frac;
            while f & 0x400 == 0 {
                f <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((f & 0x3ff) << 13)
        }
        (31, 0) => sign | 0x7f80_0000,
        (31, _) => sign | 0x7fc0_0000 | (frac << 13),
        _ => sign | ((exp + 127 - 15) << 23) | (frac << 13),
    };
    f32::from_bits(bits)
}

/// Round-to-nearest-even `f32 -> f16` conversion.
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = mant | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let rem = m & ((1 << shift) - 1);
        let mut out = m >> shift;
        if rem > half || (rem == half && out & 1 == 1) {
            out += 1;
        }
        return sign | out as u16;
    }
    let mut out = ((e as u32) << 10) | (mant >> 13);
    let rem = mant & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && out & 1 == 1) {
        out += 1;
    }
    sign | out as u16
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Container {
    Safetensors,
    TorchZip,
    TorchLegacy,
}

/// The flattened state dict of one checkpoint.
#[derive(Clone, Debug, Default)]
pub struct Checkpoint {
    pub tensors: BTreeMap<String, Tensor>,
    /// Non-tensor scalar entries found next to the tensors (e.g. `pro`).
    pub scalars: BTreeMap<String, i64>,
    /// `__metadata__` of safetensors files.
    pub metadata: BTreeMap<String, String>,
    /// Wrapper keys stripped on the way to the state dict.
    pub wrapper: Vec<String>,
    pub container: Option<Container>,
}

impl Checkpoint {
    /// Real-CUGAN Pro checkpoints carry a top-level integer `pro = 1`, or the
    /// `vf.cugan.pro=true` metadata once converted to safetensors.
    pub fn cugan_pro(&self) -> bool {
        self.scalars.get("pro").is_some_and(|v| *v != 0)
            || self.metadata.get("vf.cugan.pro").is_some_and(|v| v == "true" || v == "1")
    }

    pub fn get(&self, name: &str) -> Option<&Tensor> {
        self.tensors.get(name)
    }
}

pub fn load(path: &Path) -> Result<Checkpoint> {
    let len = fs::metadata(path)?.len();
    if len > MAX_FILE as u64 {
        return err(format!("{} exceeds the {} GiB checkpoint limit", path.display(), MAX_FILE >> 30));
    }
    let bytes = fs::read(path)?;
    load_bytes(&bytes).map_err(|e| PthError(format!("{}: {}", path.display(), e.0)))
}

pub fn detect(bytes: &[u8]) -> Result<Container> {
    if bytes.len() >= 4 && bytes[..4] == *b"PK\x03\x04" {
        return Ok(Container::TorchZip);
    }
    if bytes.len() >= 2 && bytes[0] == 0x80 && (2..=5).contains(&bytes[1]) {
        return Ok(Container::TorchLegacy);
    }
    if bytes.len() >= 10 {
        let n = u64::from_le_bytes(bytes[..8].try_into().expect("8 bytes"));
        if n > 1 && n < bytes.len() as u64 && bytes[8] == b'{' {
            return Ok(Container::Safetensors);
        }
    }
    err("unrecognised checkpoint container (expected safetensors, PyTorch ZIP or legacy)")
}

pub fn load_bytes(bytes: &[u8]) -> Result<Checkpoint> {
    if bytes.len() > MAX_FILE {
        return err("checkpoint too large");
    }
    let container = detect(bytes)?;
    let mut checkpoint = match container {
        Container::Safetensors => read_safetensors(bytes)?,
        Container::TorchZip => read_zip(bytes)?,
        Container::TorchLegacy => read_legacy(bytes)?,
    };
    checkpoint.container = Some(container);
    Ok(checkpoint)
}

// ---------------------------------------------------------------- safetensors

fn read_safetensors(bytes: &[u8]) -> Result<Checkpoint> {
    let n = u64::from_le_bytes(bytes[..8].try_into().expect("8 bytes")) as usize;
    let start = 8usize.checked_add(n).filter(|end| *end <= bytes.len());
    let Some(start) = start else {
        return err("invalid safetensors header length");
    };
    let header: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&bytes[8..start]).map_err(|e| PthError(format!("safetensors header: {e}")))?;
    let mut checkpoint = Checkpoint::default();
    let mut spans = Vec::new();
    for (name, entry) in header {
        if name == "__metadata__" {
            let Some(map) = entry.as_object() else {
                return err("safetensors __metadata__ is not an object");
            };
            for (k, v) in map {
                let Some(v) = v.as_str() else {
                    return err("safetensors metadata values must be strings");
                };
                checkpoint.metadata.insert(k.clone(), v.to_owned());
            }
            continue;
        }
        let dtype = entry.get("dtype").and_then(|v| v.as_str()).and_then(DType::from_safetensors);
        let shape = entry.get("shape").and_then(|v| v.as_array()).and_then(|a| {
            a.iter().map(|d| d.as_u64().map(|d| d as usize)).collect::<Option<Vec<_>>>()
        });
        let offsets = entry.get("data_offsets").and_then(|v| v.as_array()).and_then(|a| {
            (a.len() == 2).then(|| Some([a[0].as_u64()? as usize, a[1].as_u64()? as usize]))?
        });
        let (Some(dtype), Some(shape), Some([lo, hi])) = (dtype, shape, offsets) else {
            return err(format!("malformed safetensors entry {name}"));
        };
        if shape.len() > MAX_RANK {
            return err(format!("tensor {name} rank too large"));
        }
        let numel = checked_numel(&shape)?;
        let expected = numel.checked_mul(dtype.size());
        if hi < lo || Some(hi - lo) != expected || start.checked_add(hi).is_none_or(|e| e > bytes.len()) {
            return err(format!("invalid data offsets for {name}"));
        }
        spans.push((lo, hi, name.clone()));
        let data = bytes[start + lo..start + hi].to_vec();
        insert_tensor(&mut checkpoint, name, Tensor { dtype, shape, data })?;
    }
    spans.sort();
    for pair in spans.windows(2) {
        if pair[1].0 < pair[0].1 {
            return err(format!("tensors {} and {} overlap", pair[0].2, pair[1].2));
        }
    }
    Ok(checkpoint)
}

/// Writes a plain F32/F16 safetensors file (used by the importer).
pub fn write_safetensors(checkpoint: &Checkpoint, metadata: &BTreeMap<String, String>) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    if !metadata.is_empty() {
        header.insert(
            "__metadata__".into(),
            serde_json::Value::Object(
                metadata.iter().map(|(k, v)| (k.clone(), serde_json::Value::String(v.clone()))).collect(),
            ),
        );
    }
    let mut offset = 0usize;
    for (name, tensor) in &checkpoint.tensors {
        let end = offset + tensor.data.len();
        header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": tensor.dtype.safetensors_name(),
                "shape": tensor.shape,
                "data_offsets": [offset, end],
            }),
        );
        offset = end;
    }
    let mut json = serde_json::to_vec(&header).expect("serialisable header");
    while json.len() % 8 != 0 {
        json.push(b' ');
    }
    let mut out = Vec::with_capacity(8 + json.len() + offset);
    out.extend_from_slice(&(json.len() as u64).to_le_bytes());
    out.extend_from_slice(&json);
    for tensor in checkpoint.tensors.values() {
        out.extend_from_slice(&tensor.data);
    }
    out
}

// ------------------------------------------------------------------------ zip

#[link(name = "z")]
unsafe extern "C" {
    fn crc32(crc: c_ulong, buf: *const u8, len: c_uint) -> c_ulong;
    fn zlibVersion() -> *const std::ffi::c_char;
    fn inflateInit2_(strm: *mut ZStream, window_bits: c_int, version: *const std::ffi::c_char, size: c_int) -> c_int;
    fn inflate(strm: *mut ZStream, flush: c_int) -> c_int;
    fn inflateEnd(strm: *mut ZStream) -> c_int;
}

#[repr(C)]
struct ZStream {
    next_in: *const u8,
    avail_in: c_uint,
    total_in: c_ulong,
    next_out: *mut u8,
    avail_out: c_uint,
    total_out: c_ulong,
    msg: *const std::ffi::c_char,
    state: *mut std::ffi::c_void,
    zalloc: *const std::ffi::c_void,
    zfree: *const std::ffi::c_void,
    opaque: *mut std::ffi::c_void,
    data_type: c_int,
    adler: c_ulong,
    reserved: c_ulong,
}

pub(crate) fn crc32_of(data: &[u8]) -> u32 {
    let mut crc: c_ulong = 0;
    for chunk in data.chunks(1 << 30) {
        // SAFETY: zlib reads exactly `len` bytes from a live slice.
        crc = unsafe { crc32(crc, chunk.as_ptr(), chunk.len() as c_uint) };
    }
    crc as u32
}

/// Raw DEFLATE (no zlib header) into exactly `expected` bytes.
fn inflate_raw(input: &[u8], expected: usize) -> Result<Vec<u8>> {
    if input.len() > u32::MAX as usize || expected > u32::MAX as usize {
        return err("deflate member too large");
    }
    let mut out = vec![0u8; expected];
    // SAFETY: zeroed z_stream with null allocators selects zlib's defaults.
    let mut stream: ZStream = unsafe { std::mem::zeroed() };
    stream.next_in = input.as_ptr();
    stream.avail_in = input.len() as c_uint;
    stream.next_out = out.as_mut_ptr();
    stream.avail_out = expected as c_uint;
    // SAFETY: the stream structure matches zlib's ABI (size passed for check).
    let rc = unsafe { inflateInit2_(&mut stream, -15, zlibVersion(), std::mem::size_of::<ZStream>() as c_int) };
    if rc != 0 {
        return err(format!("inflateInit2 failed ({rc})"));
    }
    // SAFETY: input/output buffers outlive the call; Z_FINISH = 4.
    let rc = unsafe { inflate(&mut stream, 4) };
    let produced = stream.total_out as usize;
    // SAFETY: matched with the successful init above.
    unsafe { inflateEnd(&mut stream) };
    // Z_STREAM_END = 1.
    if rc != 1 || produced != expected {
        return err(format!("corrupt deflate member (rc {rc}, {produced}/{expected} bytes)"));
    }
    Ok(out)
}

fn u16_at(b: &[u8], at: usize) -> Result<u16> {
    b.get(at..at + 2).map(|s| u16::from_le_bytes([s[0], s[1]])).ok_or_else(|| PthError("truncated zip".into()))
}

fn u32_at(b: &[u8], at: usize) -> Result<u32> {
    b.get(at..at + 4)
        .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        .ok_or_else(|| PthError("truncated zip".into()))
}

fn u64_at(b: &[u8], at: usize) -> Result<u64> {
    b.get(at..at + 8)
        .map(|s| u64::from_le_bytes(s.try_into().expect("8 bytes")))
        .ok_or_else(|| PthError("truncated zip".into()))
}

struct ZipEntry {
    method: u16,
    crc: u32,
    compressed: u64,
    uncompressed: u64,
    local: u64,
}

struct Zip<'a> {
    bytes: &'a [u8],
    entries: HashMap<String, ZipEntry>,
}

impl<'a> Zip<'a> {
    fn open(bytes: &'a [u8]) -> Result<Self> {
        let floor = bytes.len().saturating_sub(22 + 0xffff);
        let eocd = (floor..=bytes.len().saturating_sub(22))
            .rev()
            .find(|&i| bytes[i..i + 4] == *b"PK\x05\x06")
            .ok_or_else(|| PthError("zip end of central directory not found".into()))?;
        let mut count = u64::from(u16_at(bytes, eocd + 10)?);
        let mut cd_size = u64::from(u32_at(bytes, eocd + 12)?);
        let mut cd_offset = u64::from(u32_at(bytes, eocd + 16)?);
        if eocd >= 20 && bytes[eocd - 20..eocd - 16] == *b"PK\x06\x07" {
            let z64 = u64_at(bytes, eocd - 12)? as usize;
            if bytes.get(z64..z64 + 4) != Some(b"PK\x06\x06") {
                return err("bad zip64 end of central directory");
            }
            count = u64_at(bytes, z64 + 32)?;
            cd_size = u64_at(bytes, z64 + 40)?;
            cd_offset = u64_at(bytes, z64 + 48)?;
        }
        if count as usize > MAX_ZIP_ENTRIES || cd_offset.checked_add(cd_size).is_none_or(|e| e > bytes.len() as u64) {
            return err("zip central directory out of bounds");
        }
        let mut entries = HashMap::new();
        let mut at = cd_offset as usize;
        for _ in 0..count {
            if u32_at(bytes, at)? != 0x0201_4b50 {
                return err("bad zip central directory entry");
            }
            let flags = u16_at(bytes, at + 8)?;
            let method = u16_at(bytes, at + 10)?;
            let crc = u32_at(bytes, at + 16)?;
            let mut compressed = u64::from(u32_at(bytes, at + 20)?);
            let mut uncompressed = u64::from(u32_at(bytes, at + 24)?);
            let name_len = usize::from(u16_at(bytes, at + 28)?);
            let extra_len = usize::from(u16_at(bytes, at + 30)?);
            let comment_len = usize::from(u16_at(bytes, at + 32)?);
            let mut local = u64::from(u32_at(bytes, at + 42)?);
            let name = bytes
                .get(at + 46..at + 46 + name_len)
                .ok_or_else(|| PthError("truncated zip name".into()))?;
            let name = std::str::from_utf8(name).map_err(|_| PthError("non-UTF-8 zip member name".into()))?;
            if flags & 1 != 0 {
                return err("encrypted zip members are not supported");
            }
            // ZIP64 extended information.
            let extra = bytes
                .get(at + 46 + name_len..at + 46 + name_len + extra_len)
                .ok_or_else(|| PthError("truncated zip extra".into()))?;
            let mut e = 0;
            while e + 4 <= extra.len() {
                let id = u16_at(extra, e)?;
                let size = usize::from(u16_at(extra, e + 2)?);
                if id == 1 {
                    let mut f = e + 4;
                    if uncompressed == 0xffff_ffff {
                        uncompressed = u64_at(extra, f)?;
                        f += 8;
                    }
                    if compressed == 0xffff_ffff {
                        compressed = u64_at(extra, f)?;
                        f += 8;
                    }
                    if local == 0xffff_ffff {
                        local = u64_at(extra, f)?;
                    }
                }
                e += 4 + size;
            }
            if entries
                .insert(name.to_owned(), ZipEntry { method, crc, compressed, uncompressed, local })
                .is_some()
            {
                return err(format!("duplicate zip member {name}"));
            }
            at += 46 + name_len + extra_len + comment_len;
        }
        Ok(Self { bytes, entries })
    }

    fn read(&self, name: &str) -> Result<Vec<u8>> {
        let entry = self.entries.get(name).ok_or_else(|| PthError(format!("zip member {name} missing")))?;
        let at = usize::try_from(entry.local).map_err(|_| PthError("zip offset".into()))?;
        if u32_at(self.bytes, at)? != 0x0403_4b50 {
            return err(format!("bad local header for {name}"));
        }
        let name_len = usize::from(u16_at(self.bytes, at + 26)?);
        let extra_len = usize::from(u16_at(self.bytes, at + 28)?);
        let start = at + 30 + name_len + extra_len;
        let end = start
            .checked_add(entry.compressed as usize)
            .filter(|e| *e <= self.bytes.len())
            .ok_or_else(|| PthError(format!("zip member {name} out of bounds")))?;
        let raw = &self.bytes[start..end];
        let data = match entry.method {
            0 => {
                if entry.compressed != entry.uncompressed {
                    return err(format!("stored member {name} has mismatched sizes"));
                }
                raw.to_vec()
            }
            8 => inflate_raw(raw, entry.uncompressed as usize)?,
            m => return err(format!("zip member {name} uses unsupported method {m}")),
        };
        if crc32_of(&data) != entry.crc {
            return err(format!("CRC mismatch in zip member {name}"));
        }
        Ok(data)
    }
}

fn read_zip(bytes: &[u8]) -> Result<Checkpoint> {
    let zip = Zip::open(bytes)?;
    let pkl = zip
        .entries
        .keys()
        .filter(|name| name.ends_with("/data.pkl") && name.matches('/').count() == 1)
        .min()
        .cloned()
        .ok_or_else(|| PthError("zip checkpoint has no <prefix>/data.pkl".into()))?;
    let prefix = &pkl[..pkl.len() - "data.pkl".len()];
    if let Some(order) = zip.entries.get(&format!("{prefix}byteorder")).map(|_| zip.read(&format!("{prefix}byteorder"))) {
        if order? != b"little" {
            return err("big-endian checkpoints are not supported");
        }
    }
    let pickle = zip.read(&pkl)?;
    let parsed = Unpickler::new(&pickle, StorageMode::Zip).run()?;
    let mut cache: HashMap<String, std::rc::Rc<Vec<u8>>> = HashMap::new();
    let mut storages = |key: &str, dtype: DType, numel: Option<usize>| -> Result<std::rc::Rc<Vec<u8>>> {
        if let Some(data) = cache.get(key) {
            return Ok(data.clone());
        }
        let data = zip.read(&format!("{prefix}data/{key}"))?;
        if data.len() % dtype.size() != 0 || numel.is_some_and(|n| n * dtype.size() != data.len()) {
            return err(format!("storage {key} has inconsistent size"));
        }
        let data = std::rc::Rc::new(data);
        cache.insert(key.to_owned(), data.clone());
        Ok(data)
    };
    flatten(parsed, &mut storages)
}

// --------------------------------------------------------------------- legacy

fn read_legacy(bytes: &[u8]) -> Result<Checkpoint> {
    let mut at = 0usize;
    let mut next = |mode: StorageMode| -> Result<Value> {
        let mut u = Unpickler::new(&bytes[at..], mode);
        let value = u.run()?;
        at += u.pos;
        Ok(value)
    };
    match next(StorageMode::None)? {
        Value::Int(v) if v as u128 == LEGACY_MAGIC => {}
        Value::BigInt(v) if v == LEGACY_MAGIC => {}
        _ => return err("not a PyTorch legacy checkpoint (bad magic number)"),
    }
    match next(StorageMode::None)? {
        Value::Int(LEGACY_PROTOCOL) => {}
        other => return err(format!("unsupported legacy protocol {other:?}")),
    }
    let info = next(StorageMode::None)?;
    if let Value::Dict(items) = &info {
        for (k, v) in items {
            if matches!(k, Value::Str(s) if s == "little_endian") && matches!(v, Value::Bool(false)) {
                return err("big-endian checkpoints are not supported");
            }
        }
    } else {
        return err("legacy system info is not a dict");
    }
    let object = next(StorageMode::Legacy)?;
    let keys = match next(StorageMode::None)? {
        Value::List(items) => items
            .into_iter()
            .map(|v| match v {
                Value::Str(s) => Ok(s),
                _ => err("legacy storage key is not a string"),
            })
            .collect::<Result<Vec<_>>>()?,
        _ => return err("legacy storage key list missing"),
    };
    // Storage records follow back to back: u64 element count, then the raw
    // bytes. Element sizes come from the storage types seen in the object.
    let mut types: HashMap<String, (DType, usize)> = HashMap::new();
    collect_storage_types(&object, &mut types)?;
    let mut data: HashMap<String, std::rc::Rc<Vec<u8>>> = HashMap::new();
    for key in &keys {
        let Some(&(dtype, declared)) = types.get(key) else {
            return err(format!("legacy storage {key} is not referenced by any tensor"));
        };
        let count = bytes
            .get(at..at + 8)
            .map(|b| u64::from_le_bytes(b.try_into().expect("8 bytes")) as usize)
            .ok_or_else(|| PthError("truncated legacy storage header".into()))?;
        at += 8;
        if count != declared {
            return err(format!("legacy storage {key}: {count} elements, object declares {declared}"));
        }
        let len = count
            .checked_mul(dtype.size())
            .filter(|len| at + len <= bytes.len())
            .ok_or_else(|| PthError(format!("legacy storage {key} truncated")))?;
        if data.insert(key.clone(), std::rc::Rc::new(bytes[at..at + len].to_vec())).is_some() {
            return err(format!("legacy storage {key} listed twice"));
        }
        at += len;
    }
    if at != bytes.len() {
        return err(format!("{} trailing bytes after legacy storages", bytes.len() - at));
    }
    let mut storages = |key: &str, _: DType, _: Option<usize>| -> Result<std::rc::Rc<Vec<u8>>> {
        data.get(key).cloned().ok_or_else(|| PthError(format!("legacy storage {key} missing")))
    };
    flatten(object, &mut storages)
}

fn collect_storage_types(value: &Value, out: &mut HashMap<String, (DType, usize)>) -> Result<()> {
    match value {
        Value::Tensor(t) => {
            let numel = t.storage.numel.ok_or_else(|| PthError("legacy storage without size".into()))?;
            if let Some(prev) = out.insert(t.storage.key.clone(), (t.storage.dtype, numel)) {
                if prev != (t.storage.dtype, numel) {
                    return err(format!("storage {} declared with two types", t.storage.key));
                }
            }
        }
        Value::Dict(items) => {
            for (_, v) in items {
                collect_storage_types(v, out)?;
            }
        }
        Value::List(items) | Value::Tuple(items) => {
            for v in items {
                collect_storage_types(v, out)?;
            }
        }
        _ => {}
    }
    Ok(())
}

// --------------------------------------------------------------- state dict

type StorageFetch<'a> = dyn FnMut(&str, DType, Option<usize>) -> Result<std::rc::Rc<Vec<u8>>> + 'a;

/// Descends through training wrappers to the state dict and materialises
/// every tensor contiguously.
fn flatten(root: Value, storages: &mut StorageFetch<'_>) -> Result<Checkpoint> {
    let mut checkpoint = Checkpoint::default();
    let mut dict = match root {
        Value::Dict(items) => items,
        _ => return err("checkpoint root is not a dict"),
    };
    // `params_ema` (preferred) / `params` (Real-ESRGAN, BasicSR), `state_dict`
    // or `model` (generic trainers) hold the actual weights.
    loop {
        let has_tensor = dict.iter().any(|(_, v)| matches!(v, Value::Tensor(_)));
        if has_tensor {
            break;
        }
        let pick = ["params_ema", "params", "state_dict", "model", "net", "generator"]
            .iter()
            .find_map(|want| {
                dict.iter().position(|(k, v)| matches!(k, Value::Str(s) if s == want) && matches!(v, Value::Dict(_)))
            });
        let Some(index) = pick else {
            return err("no tensor state dict found in checkpoint");
        };
        let (key, value) = dict.swap_remove(index);
        if let (Value::Str(key), Value::Dict(items)) = (key, value) {
            checkpoint.wrapper.push(key);
            dict = items;
        }
    }
    for (key, value) in dict {
        let Value::Str(key) = key else {
            return err("state dict key is not a string");
        };
        match value {
            Value::Tensor(t) => {
                let tensor = materialise(&t, storages)?;
                let key = key.strip_prefix("module.").map(str::to_owned).unwrap_or(key);
                insert_tensor(&mut checkpoint, key, tensor)?;
            }
            Value::Int(v) => {
                checkpoint.scalars.insert(key, v);
            }
            Value::Bool(v) => {
                checkpoint.scalars.insert(key, i64::from(v));
            }
            // Other metadata (strings, nested dicts, None) is ignored.
            _ => {}
        }
    }
    Ok(checkpoint)
}

fn insert_tensor(checkpoint: &mut Checkpoint, key: String, tensor: Tensor) -> Result<()> {
    if checkpoint.tensors.len() >= MAX_TENSORS {
        return err("too many tensors");
    }
    if checkpoint.tensors.insert(key.clone(), tensor).is_some() {
        return err(format!("duplicate tensor {key}"));
    }
    Ok(())
}

fn checked_numel(shape: &[usize]) -> Result<usize> {
    shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .filter(|n| *n <= MAX_FILE)
        .ok_or_else(|| PthError("tensor shape overflows".into()))
}

fn materialise(t: &TensorRef, storages: &mut StorageFetch<'_>) -> Result<Tensor> {
    if t.shape.len() > MAX_RANK || t.stride.len() != t.shape.len() {
        return err("tensor rank/stride mismatch");
    }
    let data = storages(&t.storage.key, t.storage.dtype, t.storage.numel)?;
    let size = t.storage.dtype.size();
    let elements = data.len() / size;
    let numel = checked_numel(&t.shape)?;
    let mut out = Vec::with_capacity(numel * size);
    if numel > 0 {
        // Largest touched element must stay inside the storage.
        let mut last = t.offset;
        for (&d, &s) in t.shape.iter().zip(&t.stride) {
            last = last
                .checked_add((d - 1).checked_mul(s).ok_or_else(|| PthError("stride overflow".into()))?)
                .ok_or_else(|| PthError("stride overflow".into()))?;
        }
        if last >= elements {
            return err(format!("tensor view exceeds storage {}", t.storage.key));
        }
        let contiguous = {
            let mut expect = 1;
            let mut ok = true;
            for (&d, &s) in t.shape.iter().zip(&t.stride).rev() {
                if d != 1 && s != expect {
                    ok = false;
                }
                expect *= d;
            }
            ok
        };
        if contiguous {
            out.extend_from_slice(&data[t.offset * size..(t.offset + numel) * size]);
        } else {
            let mut index = vec![0usize; t.shape.len()];
            for _ in 0..numel {
                let e = t.offset + index.iter().zip(&t.stride).map(|(i, s)| i * s).sum::<usize>();
                out.extend_from_slice(&data[e * size..(e + 1) * size]);
                for axis in (0..index.len()).rev() {
                    index[axis] += 1;
                    if index[axis] < t.shape[axis] {
                        break;
                    }
                    index[axis] = 0;
                }
            }
        }
    }
    Ok(Tensor { dtype: t.storage.dtype, shape: t.shape.clone(), data: out })
}

// -------------------------------------------------------------------- pickle

#[derive(Clone, Debug, PartialEq)]
struct StorageRef {
    key: String,
    dtype: DType,
    numel: Option<usize>,
}

#[derive(Clone, Debug, PartialEq)]
struct TensorRef {
    storage: StorageRef,
    offset: usize,
    shape: Vec<usize>,
    stride: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq)]
enum Global {
    OrderedDict,
    RebuildTensorV2,
    RebuildParameter,
    StorageType(DType),
}

#[derive(Clone, Debug, PartialEq)]
enum Value {
    None,
    Bool(bool),
    Int(i64),
    BigInt(u128),
    Float(f64),
    Str(String),
    Bytes(Vec<u8>),
    Tuple(Vec<Value>),
    List(Vec<Value>),
    Dict(Vec<(Value, Value)>),
    Global(Global),
    Storage(StorageRef),
    Tensor(TensorRef),
    Mark,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StorageMode {
    /// Persistent IDs are forbidden.
    None,
    /// `('storage', type, key, location, numel)`.
    Zip,
    /// `('storage', type, key, location, numel, view_metadata)`.
    Legacy,
}

struct Unpickler<'a> {
    data: &'a [u8],
    pos: usize,
    stack: Vec<Value>,
    memo: HashMap<u32, Value>,
    mode: StorageMode,
}

impl<'a> Unpickler<'a> {
    fn new(data: &'a [u8], mode: StorageMode) -> Self {
        Self { data, pos: 0, stack: Vec::new(), memo: HashMap::new(), mode }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).filter(|e| *e <= self.data.len());
        let Some(end) = end else {
            return err("truncated pickle");
        };
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn line(&mut self) -> Result<&'a str> {
        let rest = &self.data[self.pos..];
        let n = rest.iter().take(256).position(|&b| b == b'\n').ok_or_else(|| PthError("bad pickle line".into()))?;
        let s = std::str::from_utf8(&rest[..n]).map_err(|_| PthError("non-UTF-8 pickle line".into()))?;
        self.pos += n + 1;
        Ok(s)
    }

    fn push(&mut self, v: Value) -> Result<()> {
        if self.stack.len() >= MAX_STACK {
            return err("pickle stack too deep");
        }
        self.stack.push(v);
        Ok(())
    }

    fn pop(&mut self) -> Result<Value> {
        match self.stack.pop() {
            Some(Value::Mark) | None => err("pickle stack underflow"),
            Some(v) => Ok(v),
        }
    }

    fn pop_mark(&mut self) -> Result<Vec<Value>> {
        let Some(mark) = self.stack.iter().rposition(|v| matches!(v, Value::Mark)) else {
            return err("pickle MARK missing");
        };
        let items = self.stack.split_off(mark + 1);
        self.stack.pop();
        Ok(items)
    }

    fn top_mut(&mut self) -> Result<&mut Value> {
        match self.stack.last_mut() {
            Some(Value::Mark) | None => err("pickle stack underflow"),
            Some(v) => Ok(v),
        }
    }

    fn string(&mut self, n: usize) -> Result<Value> {
        if n > MAX_STRING {
            return err("pickle string too long");
        }
        let b = self.take(n)?;
        Ok(Value::Str(std::str::from_utf8(b).map_err(|_| PthError("invalid UTF-8 in pickle".into()))?.to_owned()))
    }

    fn memo_put(&mut self, key: u32) -> Result<()> {
        if self.memo.len() >= MAX_MEMO {
            return err("pickle memo too large");
        }
        let v = match self.stack.last() {
            Some(Value::Mark) | None => return err("pickle PUT on empty stack"),
            Some(v) => v.clone(),
        };
        self.memo.insert(key, v);
        Ok(())
    }

    fn global(module: &str, name: &str) -> Result<Global> {
        Ok(match (module, name) {
            ("collections", "OrderedDict") => Global::OrderedDict,
            ("torch._utils", "_rebuild_tensor_v2") => Global::RebuildTensorV2,
            ("torch._utils", "_rebuild_parameter") => Global::RebuildParameter,
            ("torch", storage) => match DType::from_storage(storage) {
                Some(dtype) => Global::StorageType(dtype),
                None => return err(format!("pickle global torch.{storage} is not allowed")),
            },
            _ => return err(format!("pickle global {module}.{name} is not allowed")),
        })
    }

    fn persistent(&self, pid: Value) -> Result<Value> {
        let Value::Tuple(items) = pid else {
            return err("persistent id is not a tuple");
        };
        let expected = match self.mode {
            StorageMode::None => return err("unexpected persistent id"),
            StorageMode::Zip => 5,
            StorageMode::Legacy => 6,
        };
        if items.len() != expected || !matches!(&items[0], Value::Str(s) if s == "storage") {
            return err("unsupported persistent id");
        }
        let Value::Global(Global::StorageType(dtype)) = items[1] else {
            return err("persistent id has no storage type");
        };
        let key = match &items[2] {
            Value::Str(s) => s.clone(),
            Value::Int(i) => i.to_string(),
            _ => return err("persistent id key"),
        };
        if key.is_empty() || key.len() > 64 || !key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
            return err("invalid storage key");
        }
        let numel = match &items[4] {
            Value::Int(n) if *n >= 0 => Some(*n as usize),
            _ => return err("persistent id element count"),
        };
        if self.mode == StorageMode::Legacy && items[5] != Value::None {
            return err("legacy storage views are not supported");
        }
        Ok(Value::Storage(StorageRef { key, dtype, numel }))
    }

    fn ints(value: &Value) -> Result<Vec<usize>> {
        let Value::Tuple(items) = value else {
            return err("expected an integer tuple");
        };
        items
            .iter()
            .map(|v| match v {
                Value::Int(i) if *i >= 0 => Ok(*i as usize),
                _ => err("expected a non-negative integer"),
            })
            .collect()
    }

    fn reduce(callable: Value, args: Value) -> Result<Value> {
        let Value::Global(global) = callable else {
            return err("REDUCE of a non-global callable");
        };
        let Value::Tuple(args) = args else {
            return err("REDUCE arguments are not a tuple");
        };
        match global {
            Global::OrderedDict if args.is_empty() => Ok(Value::Dict(Vec::new())),
            Global::RebuildTensorV2 if (6..=7).contains(&args.len()) => {
                let Value::Storage(storage) = args[0].clone() else {
                    return err("_rebuild_tensor_v2 without storage");
                };
                let Value::Int(offset) = args[1] else {
                    return err("_rebuild_tensor_v2 offset");
                };
                if offset < 0 {
                    return err("negative storage offset");
                }
                Ok(Value::Tensor(TensorRef {
                    storage,
                    offset: offset as usize,
                    shape: Self::ints(&args[2])?,
                    stride: Self::ints(&args[3])?,
                }))
            }
            Global::RebuildParameter if (2..=3).contains(&args.len()) => match &args[0] {
                Value::Tensor(_) => Ok(args[0].clone()),
                _ => err("_rebuild_parameter of a non-tensor"),
            },
            other => err(format!("disallowed REDUCE of {other:?} with {} args", args.len())),
        }
    }

    fn set_items(target: &mut Value, items: Vec<Value>) -> Result<()> {
        let Value::Dict(dict) = target else {
            return err("SETITEM(S) on a non-dict");
        };
        if items.len() % 2 != 0 {
            return err("odd SETITEMS");
        }
        let mut it = items.into_iter();
        while let (Some(k), Some(v)) = (it.next(), it.next()) {
            if let Some(slot) = dict.iter_mut().find(|(key, _)| *key == k) {
                slot.1 = v;
            } else {
                dict.push((k, v));
            }
        }
        Ok(())
    }

    fn run(&mut self) -> Result<Value> {
        for _ in 0..MAX_PICKLE_OPS {
            let op = self.u8()?;
            match op {
                0x80 => {
                    let proto = self.u8()?;
                    if proto > 5 {
                        return err(format!("pickle protocol {proto} unsupported"));
                    }
                }
                0x95 => {
                    self.take(8)?; // FRAME length: frames are read inline
                }
                b'.' => return self.pop(),
                b'(' => self.push(Value::Mark)?,
                b'}' => self.push(Value::Dict(Vec::new()))?,
                b']' => self.push(Value::List(Vec::new()))?,
                b')' => self.push(Value::Tuple(Vec::new()))?,
                b't' => {
                    let items = self.pop_mark()?;
                    self.push(Value::Tuple(items))?;
                }
                0x85 => {
                    let a = self.pop()?;
                    self.push(Value::Tuple(vec![a]))?;
                }
                0x86 => {
                    let b = self.pop()?;
                    let a = self.pop()?;
                    self.push(Value::Tuple(vec![a, b]))?;
                }
                0x87 => {
                    let c = self.pop()?;
                    let b = self.pop()?;
                    let a = self.pop()?;
                    self.push(Value::Tuple(vec![a, b, c]))?;
                }
                b'q' => {
                    let k = u32::from(self.u8()?);
                    self.memo_put(k)?;
                }
                b'r' => {
                    let k = self.u32()?;
                    self.memo_put(k)?;
                }
                0x94 => {
                    let k = self.memo.len() as u32;
                    self.memo_put(k)?;
                }
                b'h' => {
                    let k = u32::from(self.u8()?);
                    let v = self.memo.get(&k).cloned().ok_or_else(|| PthError("bad memo GET".into()))?;
                    self.push(v)?;
                }
                b'j' => {
                    let k = self.u32()?;
                    let v = self.memo.get(&k).cloned().ok_or_else(|| PthError("bad memo GET".into()))?;
                    self.push(v)?;
                }
                b'c' => {
                    let module = self.line()?;
                    let name = self.line()?;
                    let g = Self::global(module, name)?;
                    self.push(Value::Global(g))?;
                }
                0x93 => {
                    let name = self.pop()?;
                    let module = self.pop()?;
                    let (Value::Str(module), Value::Str(name)) = (module, name) else {
                        return err("STACK_GLOBAL with non-string operands");
                    };
                    let g = Self::global(&module, &name)?;
                    self.push(Value::Global(g))?;
                }
                b'J' => {
                    let v = self.u32()? as i32;
                    self.push(Value::Int(i64::from(v)))?;
                }
                b'K' => {
                    let v = self.u8()?;
                    self.push(Value::Int(i64::from(v)))?;
                }
                b'M' => {
                    let v = self.u16()?;
                    self.push(Value::Int(i64::from(v)))?;
                }
                0x8a => {
                    let n = usize::from(self.u8()?);
                    let b = self.take(n)?;
                    self.push(long_value(b)?)?;
                }
                0x88 => self.push(Value::Bool(true))?,
                0x89 => self.push(Value::Bool(false))?,
                b'N' => self.push(Value::None)?,
                b'G' => {
                    let b = self.take(8)?;
                    self.push(Value::Float(f64::from_be_bytes(b.try_into().expect("8 bytes"))))?;
                }
                b'X' => {
                    let n = self.u32()? as usize;
                    let s = self.string(n)?;
                    self.push(s)?;
                }
                0x8c => {
                    let n = usize::from(self.u8()?);
                    let s = self.string(n)?;
                    self.push(s)?;
                }
                b'U' => {
                    // SHORT_BINSTRING (protocol 1 str); treat as text.
                    let n = usize::from(self.u8()?);
                    let s = self.string(n)?;
                    self.push(s)?;
                }
                b'T' => {
                    let n = self.u32()? as usize;
                    let s = self.string(n)?;
                    self.push(s)?;
                }
                b'C' | b'B' => {
                    let n = if op == b'C' { usize::from(self.u8()?) } else { self.u32()? as usize };
                    if n > MAX_STRING {
                        return err("pickle bytes too long");
                    }
                    let b = self.take(n)?.to_vec();
                    self.push(Value::Bytes(b))?;
                }
                b's' => {
                    let v = self.pop()?;
                    let k = self.pop()?;
                    Self::set_items(self.top_mut()?, vec![k, v])?;
                }
                b'u' => {
                    let items = self.pop_mark()?;
                    Self::set_items(self.top_mut()?, items)?;
                }
                b'a' => {
                    let v = self.pop()?;
                    match self.top_mut()? {
                        Value::List(list) => list.push(v),
                        _ => return err("APPEND to a non-list"),
                    }
                }
                b'e' => {
                    let items = self.pop_mark()?;
                    match self.top_mut()? {
                        Value::List(list) => list.extend(items),
                        _ => return err("APPENDS to a non-list"),
                    }
                }
                b'R' => {
                    let args = self.pop()?;
                    let callable = self.pop()?;
                    let v = Self::reduce(callable, args)?;
                    self.push(v)?;
                }
                b'b' => {
                    // BUILD: state for module metadata (e.g. `_metadata` on a
                    // state dict); the object keeps its contents.
                    let _state = self.pop()?;
                    match self.top_mut()? {
                        Value::Dict(_) | Value::Tensor(_) | Value::List(_) => {}
                        _ => return err("BUILD on an unsupported object"),
                    }
                }
                b'Q' => {
                    let pid = self.pop()?;
                    let v = self.persistent(pid)?;
                    self.push(v)?;
                }
                other => return err(format!("pickle opcode 0x{other:02x} is not allowed")),
            }
        }
        err("pickle exceeds the opcode budget")
    }
}

fn long_value(b: &[u8]) -> Result<Value> {
    if b.is_empty() {
        return Ok(Value::Int(0));
    }
    if b.len() > 16 {
        return err("LONG1 too large");
    }
    let negative = b[b.len() - 1] & 0x80 != 0;
    if b.len() <= 8 {
        let mut buf = if negative { [0xff; 8] } else { [0; 8] };
        buf[..b.len()].copy_from_slice(b);
        return Ok(Value::Int(i64::from_le_bytes(buf)));
    }
    if negative {
        return err("negative big LONG1");
    }
    let mut buf = [0u8; 16];
    buf[..b.len()].copy_from_slice(b);
    Ok(Value::BigInt(u128::from_le_bytes(buf)))
}

// ---------------------------------------------------------------------- tests

/// Writers for synthetic checkpoints in the three containers (tests,
/// fixtures and the CLI self-test); they never touch real weights.
#[doc(hidden)]
pub mod synth {
    use super::*;

    /// Minimal pickle writer covering what `torch.save` emits.
    pub struct Pickle(pub Vec<u8>);

    impl Pickle {
        pub fn new() -> Self {
            Self(vec![0x80, 2])
        }
        pub fn op(&mut self, b: u8) -> &mut Self {
            self.0.push(b);
            self
        }
        pub fn global(&mut self, module: &str, name: &str) -> &mut Self {
            self.0.push(b'c');
            self.0.extend_from_slice(module.as_bytes());
            self.0.push(b'\n');
            self.0.extend_from_slice(name.as_bytes());
            self.0.push(b'\n');
            self
        }
        pub fn str(&mut self, s: &str) -> &mut Self {
            self.0.push(b'X');
            self.0.extend_from_slice(&(s.len() as u32).to_le_bytes());
            self.0.extend_from_slice(s.as_bytes());
            self
        }
        pub fn int(&mut self, v: i64) -> &mut Self {
            if (0..256).contains(&v) {
                self.0.extend_from_slice(&[b'K', v as u8]);
            } else if (0..65536).contains(&v) {
                self.0.push(b'M');
                self.0.extend_from_slice(&(v as u16).to_le_bytes());
            } else if i32::try_from(v).is_ok() {
                self.0.push(b'J');
                self.0.extend_from_slice(&(v as i32).to_le_bytes());
            } else {
                self.0.extend_from_slice(&[0x8a, 8]);
                self.0.extend_from_slice(&v.to_le_bytes());
            }
            self
        }
        pub fn tuple(&mut self, values: &[i64]) -> &mut Self {
            self.op(b'(');
            for &v in values {
                self.int(v);
            }
            self.op(b't')
        }
        pub fn put(&mut self, k: u8) -> &mut Self {
            self.0.extend_from_slice(&[b'q', k]);
            self
        }
        pub fn get(&mut self, k: u8) -> &mut Self {
            self.0.extend_from_slice(&[b'h', k]);
            self
        }
        /// `_rebuild_tensor_v2(storage, offset, shape, stride, False, OrderedDict())`.
        pub fn tensor(
            &mut self,
            storage_type: &str,
            key: &str,
            numel: usize,
            offset: usize,
            shape: &[i64],
            stride: &[i64],
            legacy: bool,
        ) -> &mut Self {
            self.global("torch._utils", "_rebuild_tensor_v2");
            self.op(b'(');
            self.op(b'(');
            self.str("storage");
            self.global("torch", storage_type);
            self.str(key);
            self.str("cpu");
            self.int(numel as i64);
            if legacy {
                self.op(b'N');
            }
            self.op(b't');
            self.op(b'Q');
            self.int(offset as i64);
            self.tuple(shape);
            self.tuple(stride);
            self.op(0x89);
            self.global("collections", "OrderedDict");
            self.op(b')');
            self.op(b'R');
            self.op(b't');
            self.op(b'R')
        }
    }

    /// The tensors of a checkpoint as writer specs.
    pub fn specs_of(checkpoint: &Checkpoint) -> Vec<Spec> {
        checkpoint
            .tensors
            .iter()
            .map(|(name, t)| Spec { name: name.clone(), dtype: t.dtype, shape: t.shape.clone(), data: t.data.clone() })
            .collect()
    }

    pub struct Spec {
        pub name: String,
        pub dtype: DType,
        pub shape: Vec<usize>,
        pub data: Vec<u8>,
    }

    fn storage_name(d: DType) -> &'static str {
        match d {
            DType::F32 => "FloatStorage",
            DType::F16 => "HalfStorage",
            DType::BF16 => "BFloat16Storage",
            DType::U8 => "ByteStorage",
            _ => unreachable!(),
        }
    }

    fn contiguous_stride(shape: &[usize]) -> Vec<i64> {
        let mut stride = vec![1i64; shape.len()];
        for i in (0..shape.len().saturating_sub(1)).rev() {
            stride[i] = stride[i + 1] * shape[i + 1] as i64;
        }
        stride
    }

    /// `{wrapper: OrderedDict(name -> tensor, ...), extra scalars...}` object pickle.
    pub fn state_pickle(specs: &[Spec], wrapper: Option<&str>, pro: bool, legacy: bool) -> Vec<u8> {
        let mut p = Pickle::new();
        if let Some(w) = wrapper {
            p.op(b'}').str(w);
        }
        p.global("collections", "OrderedDict").op(b')').op(b'R').put(1);
        p.op(b'(');
        for (i, s) in specs.iter().enumerate() {
            let shape: Vec<i64> = s.shape.iter().map(|&d| d as i64).collect();
            let numel = s.data.len() / s.dtype.size();
            p.str(&s.name);
            p.tensor(storage_name(s.dtype), &i.to_string(), numel, 0, &shape, &contiguous_stride(&s.shape), legacy);
        }
        p.op(b'u');
        // `_metadata` attribute through BUILD as torch emits for state dicts.
        p.op(b'}').str("_metadata").op(b'}').op(b's').op(b'b');
        if wrapper.is_some() {
            p.op(b's');
        }
        if pro {
            p.str("pro").int(1).op(b's');
        }
        p.op(b'.');
        p.0
    }

    pub fn zip_store(members: &[(String, Vec<u8>, bool)]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut central = Vec::new();
        for (name, data, deflate) in members {
            let crc = crc32_of(data);
            let (method, payload) = if *deflate { (8u16, deflate_raw(data)) } else { (0u16, data.clone()) };
            let offset = out.len() as u32;
            out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
            out.extend_from_slice(&[20, 0, 0, 0]);
            out.extend_from_slice(&method.to_le_bytes());
            out.extend_from_slice(&[0; 4]);
            out.extend_from_slice(&crc.to_le_bytes());
            out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(&(name.len() as u16).to_le_bytes());
            // Torch pads the extra field so data is 64-byte aligned.
            let pad = (64 - (out.len() + 2 + name.len() + 4) % 64) % 64;
            out.extend_from_slice(&((pad + 4) as u16).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&0xfa_u16.to_le_bytes());
            out.extend_from_slice(&(pad as u16).to_le_bytes());
            out.extend(std::iter::repeat_n(b'Z', pad));
            out.extend_from_slice(&payload);
            central.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
            central.extend_from_slice(&[20, 0, 20, 0, 0, 0]);
            central.extend_from_slice(&method.to_le_bytes());
            central.extend_from_slice(&[0; 4]);
            central.extend_from_slice(&crc.to_le_bytes());
            central.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            central.extend_from_slice(&(data.len() as u32).to_le_bytes());
            central.extend_from_slice(&(name.len() as u16).to_le_bytes());
            central.extend_from_slice(&[0; 12]);
            central.extend_from_slice(&offset.to_le_bytes());
            central.extend_from_slice(name.as_bytes());
        }
        let cd_offset = out.len() as u32;
        out.extend_from_slice(&central);
        out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
        out.extend_from_slice(&[0; 4]);
        out.extend_from_slice(&(members.len() as u16).to_le_bytes());
        out.extend_from_slice(&(members.len() as u16).to_le_bytes());
        out.extend_from_slice(&(central.len() as u32).to_le_bytes());
        out.extend_from_slice(&cd_offset.to_le_bytes());
        out.extend_from_slice(&[0, 0]);
        out
    }

    #[link(name = "z")]
    unsafe extern "C" {
        fn deflateInit2_(
            strm: *mut ZStream,
            level: c_int,
            method: c_int,
            window_bits: c_int,
            mem_level: c_int,
            strategy: c_int,
            version: *const std::ffi::c_char,
            size: c_int,
        ) -> c_int;
        fn deflate(strm: *mut ZStream, flush: c_int) -> c_int;
        fn deflateEnd(strm: *mut ZStream) -> c_int;
    }

    pub fn deflate_raw(data: &[u8]) -> Vec<u8> {
        let mut out = vec![0u8; data.len() + data.len() / 10 + 1024];
        let mut s: ZStream = unsafe { std::mem::zeroed() };
        s.next_in = data.as_ptr();
        s.avail_in = data.len() as c_uint;
        s.next_out = out.as_mut_ptr();
        s.avail_out = out.len() as c_uint;
        unsafe {
            assert_eq!(deflateInit2_(&mut s, 6, 8, -15, 8, 0, zlibVersion(), std::mem::size_of::<ZStream>() as c_int), 0);
            assert_eq!(deflate(&mut s, 4), 1);
            out.truncate(s.total_out as usize);
            deflateEnd(&mut s);
        }
        out
    }

    pub fn torch_zip(specs: &[Spec], wrapper: Option<&str>, pro: bool, deflate: bool) -> Vec<u8> {
        let mut members = vec![
            ("archive/data.pkl".to_owned(), state_pickle(specs, wrapper, pro, false), deflate),
            ("archive/byteorder".to_owned(), b"little".to_vec(), false),
        ];
        for (i, s) in specs.iter().enumerate() {
            members.push((format!("archive/data/{i}"), s.data.clone(), deflate));
        }
        members.push(("archive/version".to_owned(), b"3\n".to_vec(), false));
        zip_store(&members)
    }

    pub fn torch_legacy(specs: &[Spec], pro: bool) -> Vec<u8> {
        let mut out = Vec::new();
        // magic number (LONG1, 10 bytes)
        let mut magic = vec![0x80, 2, 0x8a, 10];
        magic.extend_from_slice(&LEGACY_MAGIC.to_le_bytes()[..10]);
        magic.push(b'.');
        out.extend_from_slice(&magic);
        let mut p = Pickle::new();
        p.int(1001).op(b'.');
        out.extend_from_slice(&p.0);
        let mut p = Pickle::new();
        p.op(b'}').op(b'(');
        p.str("protocol_version").int(1001);
        p.str("little_endian").op(0x88);
        p.str("type_sizes").op(b'}').op(b'(').str("short").int(2).str("int").int(4).str("long").int(4).op(b'u');
        p.op(b'u').op(b'.');
        out.extend_from_slice(&p.0);
        out.extend_from_slice(&state_pickle(specs, None, pro, true));
        let mut p = Pickle::new();
        p.op(b']').op(b'(');
        for i in 0..specs.len() {
            p.str(&i.to_string());
        }
        p.op(b'e').op(b'.');
        out.extend_from_slice(&p.0);
        for s in specs {
            out.extend_from_slice(&((s.data.len() / s.dtype.size()) as u64).to_le_bytes());
            out.extend_from_slice(&s.data);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::synth::*;
    use super::*;

    fn specs() -> Vec<Spec> {
        let f32s: Vec<u8> = (0..2 * 3 * 3 * 3).flat_map(|i| (i as f32 * 0.25 - 3.0).to_le_bytes()).collect();
        let bias: Vec<u8> = [1.5f32, -2.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let half: Vec<u8> = [1.0f32, -0.5, 65504.0, 6.1e-5].iter().flat_map(|&v| f32_to_f16(v).to_le_bytes()).collect();
        vec![
            Spec { name: "conv.weight".into(), dtype: DType::F32, shape: vec![2, 3, 3, 3], data: f32s },
            Spec { name: "conv.bias".into(), dtype: DType::F32, shape: vec![2], data: bias },
            Spec { name: "prelu.weight".into(), dtype: DType::F16, shape: vec![4], data: half },
            Spec { name: "mask".into(), dtype: DType::U8, shape: vec![3], data: vec![0, 7, 255] },
        ]
    }

    fn check(c: &Checkpoint, specs: &[Spec]) {
        assert_eq!(c.tensors.len(), specs.len());
        for s in specs {
            let t = c.get(&s.name).unwrap_or_else(|| panic!("missing {}", s.name));
            assert_eq!(t.dtype, s.dtype, "{}", s.name);
            assert_eq!(t.shape, s.shape, "{}", s.name);
            assert_eq!(t.data, s.data, "{}", s.name);
        }
    }

    #[test]
    fn zip_stored_and_deflated_with_wrapper() {
        let specs = specs();
        for deflate in [false, true] {
            for wrapper in [Some("params_ema"), Some("params"), None] {
                let bytes = torch_zip(&specs, wrapper, false, deflate);
                let c = load_bytes(&bytes).unwrap();
                assert_eq!(c.container, Some(Container::TorchZip));
                check(&c, &specs);
                assert_eq!(c.wrapper, wrapper.map(|w| vec![w.to_owned()]).unwrap_or_default());
                assert!(!c.cugan_pro());
            }
        }
        let w = load_bytes(&torch_zip(&specs, None, false, false)).unwrap();
        assert_eq!(w.get("conv.weight").unwrap().to_f32().unwrap()[5], 5.0 * 0.25 - 3.0);
        assert_eq!(w.get("prelu.weight").unwrap().to_f32().unwrap(), vec![1.0, -0.5, 65504.0, f16_to_f32(f32_to_f16(6.1e-5))]);
    }

    #[test]
    fn zip_pro_marker() {
        let c = load_bytes(&torch_zip(&specs(), None, true, false)).unwrap();
        assert!(c.cugan_pro());
        assert_eq!(c.scalars.get("pro"), Some(&1));
    }

    #[test]
    fn legacy_1001_with_pro() {
        let specs = specs();
        for pro in [false, true] {
            let c = load_bytes(&torch_legacy(&specs, pro)).unwrap();
            assert_eq!(c.container, Some(Container::TorchLegacy));
            check(&c, &specs);
            assert_eq!(c.cugan_pro(), pro);
        }
    }

    #[test]
    fn safetensors_roundtrip_with_metadata() {
        let specs = specs();
        let src = load_bytes(&torch_legacy(&specs, true)).unwrap();
        let meta = BTreeMap::from([("vf.cugan.pro".to_owned(), "true".to_owned())]);
        let bytes = write_safetensors(&src, &meta);
        let c = load_bytes(&bytes).unwrap();
        assert_eq!(c.container, Some(Container::Safetensors));
        check(&c, &specs);
        assert!(c.cugan_pro());
    }

    #[test]
    fn non_contiguous_view_is_gathered() {
        // A 2x3 transposed view of a 3x2 storage.
        let data: Vec<u8> = (0..6).flat_map(|i| (i as f32).to_le_bytes()).collect();
        let mut p = Pickle::new();
        p.op(b'}').str("t");
        p.tensor("FloatStorage", "0", 6, 0, &[2, 3], &[1, 2], false);
        p.op(b's').op(b'.');
        let zip = zip_store(&[
            ("m/data.pkl".into(), p.0.clone(), false),
            ("m/data/0".into(), data, false),
        ]);
        let c = load_bytes(&zip).unwrap();
        assert_eq!(c.get("t").unwrap().to_f32().unwrap(), vec![0.0, 2.0, 4.0, 1.0, 3.0, 5.0]);
    }

    #[test]
    fn hostile_pickles_are_rejected() {
        let mut p = Pickle::new();
        p.global("os", "system").str("echo pwned").op(0x85).op(b'R').op(b'.');
        let zip = zip_store(&[("a/data.pkl".into(), p.0.clone(), false)]);
        let e = load_bytes(&zip).unwrap_err().0;
        assert!(e.contains("os.system"), "{e}");

        let mut p = Pickle::new();
        p.global("builtins", "eval").op(b'.');
        assert!(Unpickler::new(&p.0, StorageMode::Zip).run().is_err());

        // NEWOBJ / INST / OBJ opcodes are not on the allow list.
        for op in [0x81u8, b'i', b'o'] {
            let mut p = Pickle::new();
            p.op(b')').op(op).op(b'.');
            assert!(Unpickler::new(&p.0, StorageMode::Zip).run().is_err());
        }

        // A view reaching past its storage.
        let mut p = Pickle::new();
        p.op(b'}').str("t");
        p.tensor("FloatStorage", "0", 4, 2, &[4], &[1], false);
        p.op(b's').op(b'.');
        let zip = zip_store(&[
            ("m/data.pkl".into(), p.0, false),
            ("m/data/0".into(), vec![0; 16], false),
        ]);
        assert!(load_bytes(&zip).unwrap_err().0.contains("exceeds"));
    }

    #[test]
    fn corrupt_zip_crc_is_detected() {
        let mut bytes = torch_zip(&specs(), None, false, false);
        let tail = bytes.len() - 200;
        // Flip one payload byte somewhere in the storages region.
        let pos = bytes[..tail].windows(4).rposition(|w| w == (0.25f32 * 5.0 - 3.0).to_le_bytes()).unwrap();
        bytes[pos] ^= 1;
        assert!(load_bytes(&bytes).unwrap_err().0.contains("CRC"));
    }

    #[test]
    fn legacy_truncation_and_trailing_bytes() {
        let mut bytes = torch_legacy(&specs(), false);
        bytes.push(0);
        assert!(load_bytes(&bytes).unwrap_err().0.contains("trailing"));
        bytes.truncate(bytes.len() - 3);
        assert!(load_bytes(&bytes).is_err());
    }

    #[test]
    fn f16_conversion_roundtrip() {
        for bits in 0..=u16::MAX {
            let v = f16_to_f32(bits);
            if v.is_nan() {
                continue;
            }
            assert_eq!(f32_to_f16(v), bits, "{bits:#x}");
        }
    }
}
