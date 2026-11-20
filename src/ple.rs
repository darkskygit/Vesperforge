//! Read-only storage and row gathering for the Flash-Next affine PLE table.

use std::{
    ffi::c_void,
    fs::File,
    io,
    mem::MaybeUninit,
    panic::{AssertUnwindSafe, catch_unwind},
    path::Path,
    sync::Arc,
};

use rayon::prelude::*;
use serde::Deserialize;

use crate::mapped_safetensors::{Entry, Header, Mapping, Tensor, invalid};

pub(crate) const SHARDS: usize = 128;
const HEADS: usize = 16;
const HEADS_PER_ORDER: usize = 8;
const PARALLEL_TOKENS: usize = 32;
const COMPONENTS: [(&str, &str, usize); 3] = [
    ("weight", "U32", 4),
    ("scales", "BF16", 2),
    ("biases", "BF16", 2),
];

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Layout {
    Q4G32Width160,
    Q4G32Width128,
    Q4G64Width128,
}

impl Layout {
    pub(crate) fn for_geometry(head_width: usize, group_size: i32, bits: i32) -> Option<Self> {
        match (head_width, group_size, bits) {
            (160, 32, 4) => Some(Self::Q4G32Width160),
            (128, 32, 4) => Some(Self::Q4G32Width128),
            (128, 64, 4) => Some(Self::Q4G64Width128),
            _ => None,
        }
    }

    fn columns(self) -> [usize; 3] {
        match self {
            Self::Q4G32Width160 => [20, 5, 5],
            Self::Q4G32Width128 => [16, 4, 4],
            Self::Q4G64Width128 => [16, 2, 2],
        }
    }
}

pub(crate) struct Tables {
    shards: Box<[[Tensor; 3]]>,
    rows: usize,
    layout: Layout,
}

pub(crate) fn prefix(layer: usize) -> String {
    format!("language_model.model.layers.{layer}.ple.ple_embedding.ngram_embedding.shards.")
}

fn key(prefix: &str, name: &str) -> Option<(usize, usize)> {
    let (shard, component) = name.strip_prefix(prefix)?.split_once('.')?;
    let index = shard.parse::<usize>().ok()?;
    if index >= SHARDS || shard.starts_with('+') || (shard.len() > 1 && shard.starts_with('0')) {
        return None;
    }
    let field = COMPONENTS
        .iter()
        .position(|&(suffix, ..)| suffix == component)?;
    Some((index, field))
}

type Candidates<'a> = Vec<(usize, usize, &'a str)>;

pub(crate) fn indexed_names<'a>(prefix: &str, names: &'a [String]) -> Candidates<'a> {
    names
        .iter()
        .filter_map(|name| {
            let (index, field) = key(prefix, name)?;
            Some((index, field, name.as_str()))
        })
        .collect()
}

pub(crate) fn is_tensor(prefix: &str, name: &str) -> bool {
    key(prefix, name).is_some()
}

pub(crate) struct Loader {
    shards: Vec<[Option<Tensor>; 3]>,
    rows: Option<usize>,
    layout: Layout,
}

// Layouts that the old MLX path supports (e.g. unquantized or F16 affine)
// keep that path. Invalid offsets for a matching layout are loader errors.
impl Loader {
    pub(crate) fn new(layout: Layout) -> Self {
        Self {
            shards: (0..SHARDS).map(|_| [None, None, None]).collect(),
            rows: None,
            layout,
        }
    }

    pub(crate) fn indexed(&mut self, path: &Path, candidates: Candidates<'_>) -> io::Result<bool> {
        if candidates.is_empty() {
            return Ok(true);
        }
        let mut file = File::open(path)?;
        let header = Header::read(&mut file)?;
        self.add(&file, &header, candidates)
    }

    pub(crate) fn single(&mut self, path: &Path, prefix: &str) -> io::Result<Option<Vec<String>>> {
        let mut file = File::open(path)?;
        let header = Header::read(&mut file)?;
        let candidates = header
            .entries
            .keys()
            .filter_map(|name| {
                let (index, field) = key(prefix, name)?;
                Some((index, field, name.as_str()))
            })
            .collect();
        if self.add(&file, &header, candidates)? {
            Ok(Some(header.entries.into_keys().collect()))
        } else {
            Ok(None)
        }
    }

    fn add(
        &mut self,
        file: &File,
        header: &Header,
        candidates: Candidates<'_>,
    ) -> io::Result<bool> {
        if candidates.is_empty() {
            return Ok(true);
        }
        let mut tensors = Vec::with_capacity(candidates.len());
        for (shard, component, name) in candidates {
            let Some(entry) = header.entries.get(name) else {
                return Err(invalid(format!("missing indexed tensor {name}")));
            };
            let entry: Entry = Entry::deserialize(entry)?;
            let (_, dtype, bytes_per_column) = COMPONENTS[component];
            let width = self.layout.columns()[component];
            let row_bytes = width * bytes_per_column;
            let [rows, columns] = entry.shape.as_slice() else {
                return Ok(false);
            };
            if entry.dtype != dtype || *columns != width {
                return Ok(false);
            }
            if *rows == 0 || *rows > i32::MAX as usize || self.rows.get_or_insert(*rows) != rows {
                return Err(invalid(format!("invalid PLE tensor row count for {name}")));
            }
            let bytes = rows
                .checked_mul(row_bytes)
                .ok_or_else(|| invalid("PLE tensor too large"))?;
            let range = header
                .range(&entry, bytes)
                .map_err(|err| invalid(format!("{name}: {err}")))?;
            tensors.push((shard, component, range));
        }
        tensors.sort_unstable_by_key(|(_, _, range)| range.start);
        if tensors
            .windows(2)
            .any(|pair| pair[0].2.end > pair[1].2.start)
        {
            return Err(invalid("overlapping PLE tensor ranges"));
        }
        let file = Arc::new(Mapping::open(file, header.file_len)?);
        for (shard, component, range) in tensors {
            self.shards[shard][component] = Some(Tensor {
                file: file.clone(),
                start: range.start,
            });
        }
        Ok(true)
    }

    pub(crate) fn finish(self) -> Option<Tables> {
        let rows = self.rows?;
        let shards = self
            .shards
            .into_iter()
            .map(|[w, s, b]| Some([w?, s?, b?]))
            .collect::<Option<Box<_>>>()?;
        Some(Tables { shards, rows, layout: self.layout })
    }
}

#[repr(C)]
pub(crate) struct Hash {
    multipliers: [i64; 3],
    sizes: [i64; HEADS],
    offsets: [i64; HEADS],
}

impl Hash {
    fn indices(
        &self,
        token: u32,
        previous: u32,
        older: u32,
        eos: u32,
    ) -> impl Iterator<Item = usize> + '_ {
        let older = if previous == eos { eos } else { older };
        let bigram = i64::from(token).wrapping_mul(self.multipliers[0])
            ^ i64::from(previous).wrapping_mul(self.multipliers[1]);
        let trigram = bigram ^ i64::from(older).wrapping_mul(self.multipliers[2]);
        self.sizes
            .iter()
            .zip(&self.offsets)
            .enumerate()
            .map(move |(head, (&size, &offset))| {
                let mixed = if head < HEADS_PER_ORDER {
                    bigram
                } else {
                    trigram
                };
                (offset + mixed.rem_euclid(size)) as usize
            })
    }
}

impl Tables {
    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    pub(crate) fn pack_rows(&self) -> PackRows {
        match self.layout {
            Layout::Q4G32Width160 => pack_rows::<80, 10>,
            Layout::Q4G32Width128 => pack_rows::<64, 8>,
            Layout::Q4G64Width128 => pack_rows::<64, 4>,
        }
    }

    fn pack<const W: usize, const G: usize>(
        &self,
        hash: &Hash,
        tokens: &[u32],
        eos: u32,
        history: &mut [u32; 2],
        weight: &mut [MaybeUninit<u8>],
        scales: &mut [MaybeUninit<u8>],
        biases: &mut [MaybeUninit<u8>],
    ) {
        let initial = *history;
        let pack_token = |idx: usize,
                          ((weight, scales), biases): (
            (&mut [MaybeUninit<u8>], &mut [MaybeUninit<u8>]),
            &mut [MaybeUninit<u8>],
        )| {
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
            let rows = hash.indices(tokens[idx], previous, older, eos);
            let output = weight
                .as_chunks_mut::<W>()
                .0
                .iter_mut()
                .zip(scales.as_chunks_mut::<G>().0)
                .zip(biases.as_chunks_mut::<G>().0);
            for (index, ((weight, scales), biases)) in rows.zip(output) {
                let shard = index / self.rows;
                let row = index % self.rows;
                let [w, s, b] = &self.shards[shard];
                // SAFETY: The remainder bounds row. Loader enforces the size
                // and order of the three components. MLX owns the outputs.
                unsafe {
                    w.copy_row(row, weight);
                    s.copy_row(row, scales);
                    b.copy_row(row, biases);
                }
            }
        };
        if tokens.len() >= PARALLEL_TOKENS {
            weight
                .par_chunks_exact_mut(HEADS * W)
                .zip(scales.par_chunks_exact_mut(HEADS * G))
                .zip(biases.par_chunks_exact_mut(HEADS * G))
                .with_min_len(8)
                .enumerate()
                .for_each(|(idx, output)| pack_token(idx, output));
        } else {
            for (idx, output) in weight
                .chunks_exact_mut(HEADS * W)
                .zip(scales.chunks_exact_mut(HEADS * G))
                .zip(biases.chunks_exact_mut(HEADS * G))
                .enumerate()
            {
                pack_token(idx, output);
            }
        }
        match tokens {
            [token] => *history = [initial[1], *token],
            [.., previous, last] => *history = [*previous, *last],
            [] => {}
        }
    }
}

/// # Safety
/// Called only by ple.hpp. It keeps tables alive and supplies checked hash
/// metadata, aligned tokens/history, and three distinct writable MLX buffers
/// sized for count * HEADS elements of the respective byte widths.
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
    // In particular, a Rayon worker startup failure must stay on the Rust
    // side of the ABI. The native caller discards all three outputs on error.
    catch_unwind(AssertUnwindSafe(|| {
        if count == 0 {
            return;
        }
        // SAFETY: The matching native call owns the buffers for this synchronous
        // call. MaybeUninit permits passing MLX's freshly allocated storage.
        unsafe {
            let tables = &*tables.cast::<Tables>();
            let history = &mut *history.cast::<[u32; 2]>();
            tables.pack::<W, G>(
                &*hash,
                std::slice::from_raw_parts(tokens, count),
                eos,
                history,
                std::slice::from_raw_parts_mut(weight.cast(), count * HEADS * W),
                std::slice::from_raw_parts_mut(scales.cast(), count * HEADS * G),
                std::slice::from_raw_parts_mut(biases.cast(), count * HEADS * G),
            );
        }
    }))
    .is_ok()
}

pub(crate) type PackRows = unsafe extern "C" fn(
    *const c_void,
    *const Hash,
    *const u32,
    usize,
    u32,
    *mut u32,
    *mut u8,
    *mut u8,
    *mut u8,
) -> bool;

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        io::Write,
        ops::Range,
        path::PathBuf,
        sync::atomic::{AtomicUsize, Ordering},
    };

    const ROWS: usize = 11;
    const LEGACY: Layout = Layout::Q4G32Width160;

    fn row_lengths(layout: Layout) -> [usize; 3] {
        let columns = layout.columns();
        std::array::from_fn(|i| columns[i] * COMPONENTS[i].2)
    }

    struct Fixture(PathBuf);

    impl Fixture {
        fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let path = std::env::temp_dir().join(format!(
                "vesperforge-ple-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed),
            ));
            std::fs::create_dir(&path).unwrap();
            Self(path)
        }

        fn write(&self, id: usize, header: serde_json::Value, data: &[u8]) -> PathBuf {
            let path = self.0.join(format!("{id}.safetensors"));
            let header = serde_json::to_vec(&header).unwrap();
            let mut file = File::create(&path).unwrap();
            file.write_all(&(header.len() as u64).to_le_bytes())
                .unwrap();
            file.write_all(&header).unwrap();
            file.write_all(data).unwrap();
            path
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            std::fs::remove_dir_all(&self.0).unwrap();
        }
    }

    fn byte(shard: usize, component: usize, row: usize, column: usize) -> u8 {
        (43 * shard + 71 * component + 31 * row + 7 * column + (row ^ column)) as u8
    }

    fn fixture_tensors(
        prefix: &str,
        shards: Range<usize>,
        components: Range<usize>,
        layout: Layout,
    ) -> (serde_json::Value, Vec<u8>) {
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for shard in shards {
            for component in components.clone() {
                let (suffix, dtype, element_bytes) = COMPONENTS[component];
                let width = layout.columns()[component];
                let bytes = width * element_bytes;
                let start = data.len();
                for row in 0..ROWS {
                    data.extend((0..bytes).map(|column| byte(shard, component, row, column)));
                }
                header.insert(
                    format!("{prefix}{shard}.{suffix}"),
                    serde_json::json!({
                        "dtype": dtype, "shape": [ROWS, width], "data_offsets": [start, data.len()],
                    }),
                );
            }
        }
        (header.into(), data)
    }

    fn hash() -> Hash {
        let sizes = std::array::from_fn(|head| 72 + head as i64 * 2);
        let offsets = std::array::from_fn(|head| sizes[..head].iter().sum());
        assert_eq!(sizes.iter().sum::<i64>() as usize / SHARDS + 1, ROWS);
        Hash {
            multipliers: [
                4_600_198_151_357_118_279,
                -8_060_449_837_294_578_607,
                i64::MIN + 19,
            ],
            sizes,
            offsets,
        }
    }

    fn reference(hash: &Hash, tokens: &[u32], eos: u32, layout: Layout) -> [Vec<u8>; 3] {
        // Equivalent to the original unsigned C++ hash, then the in-flight
        // host-pack scatter from shard-bucket order back to token/head order.
        let mut buckets = vec![Vec::new(); SHARDS];
        let mut history = [eos, eos];
        for (position, &token) in tokens.iter().enumerate() {
            let previous = history[1];
            let older = if previous == eos { eos } else { history[0] };
            let bigram = (token as u64).wrapping_mul(hash.multipliers[0] as u64)
                ^ (previous as u64).wrapping_mul(hash.multipliers[1] as u64);
            let trigram = bigram ^ (older as u64).wrapping_mul(hash.multipliers[2] as u64);
            for head in 0..HEADS {
                let mixed = (if head < 8 { bigram } else { trigram }) as i64;
                let size = hash.sizes[head];
                let remainder = mixed % size;
                let global = (hash.offsets[head] + remainder + if remainder < 0 { size } else { 0 })
                    as usize;
                buckets[global / ROWS].push((position * HEADS + head, global % ROWS));
            }
            history = [previous, token];
        }
        let row_lengths = row_lengths(layout);
        let mut output = row_lengths.map(|bytes| vec![0; tokens.len() * HEADS * bytes]);
        for (shard, rows) in buckets.iter().enumerate() {
            for &(position, row) in rows {
                for (component, bytes) in row_lengths.into_iter().enumerate() {
                    for column in 0..bytes {
                        output[component][position * bytes + column] =
                            byte(shard, component, row, column);
                    }
                }
            }
        }
        output
    }

    fn packed(tables: &Tables, tokens: &[u32], eos: u32, chunks: &[usize]) -> [Vec<u8>; 3] {
        let hash = hash();
        let [weight_bytes, scale_bytes, bias_bytes] = row_lengths(tables.layout);
        let mut output =
            row_lengths(tables.layout).map(|bytes| vec![0xa5; tokens.len() * HEADS * bytes]);
        let mut start = 0;
        let mut history = [eos, eos];
        for &count in chunks {
            let part = &tokens[start..start + count];
            let [w, s, b] = &mut output;
            // SAFETY: Complete, separate buffers for the declared positions.
            unsafe {
                assert!((tables.pack_rows())(
                    (tables as *const Tables).cast(),
                    &hash,
                    part.as_ptr(),
                    count,
                    eos,
                    history.as_mut_ptr(),
                    w[start * HEADS * weight_bytes..].as_mut_ptr(),
                    s[start * HEADS * scale_bytes..].as_mut_ptr(),
                    b[start * HEADS * bias_bytes..].as_mut_ptr(),
                ));
            }
            start += count;
            let older = start.checked_sub(2).map_or(eos, |index| tokens[index]);
            let previous = start.checked_sub(1).map_or(eos, |index| tokens[index]);
            assert_eq!(history, [older, previous]);
        }
        assert_eq!(start, tokens.len());
        output
    }

    #[test]
    fn matches_host_packer_across_shards_eos_and_prefill_boundaries() {
        for layout in [LEGACY, Layout::Q4G32Width128, Layout::Q4G64Width128] {
            check_host_packer(layout);
        }
    }

    fn check_host_packer(layout: Layout) {
        let tmp = Fixture::new();
        let prefix = prefix(1);
        let mut loader = Loader::new(layout);
        for (part, components) in [0..1, 1..3].into_iter().enumerate() {
            let (header, bytes) = fixture_tensors(&prefix, 0..SHARDS, components, layout);
            let names = header
                .as_object()
                .unwrap()
                .keys()
                .cloned()
                .collect::<Vec<_>>();
            let path = tmp.write(part, header, &bytes);
            assert!(
                loader
                    .indexed(&path, indexed_names(&prefix, &names))
                    .unwrap()
            );
        }
        let tables = loader.finish().unwrap();
        assert_eq!(tables.rows(), ROWS);
        let eos = 248_044;
        let mut tokens = (0..1093u32)
            .map(|t| (t * 39_813) % 248_320)
            .collect::<Vec<_>>();
        for index in [0, 2, 3, 4, 7, 38, 71, tokens.len() - 1] {
            tokens[index] = eos;
        }
        let expected = reference(&hash(), &tokens, eos, layout);
        assert_eq!(packed(&tables, &tokens, eos, &[tokens.len()]), expected);
        assert_eq!(
            packed(&tables, &tokens, eos, &[0, 1, 2, 4, 31, 32, 1023, 0]),
            expected
        );
        assert_eq!(
            packed(&tables, &tokens, eos, &vec![1; tokens.len()]),
            expected
        );
    }

    #[test]
    fn separates_only_canonical_embedding_components_in_single_file() {
        let tmp = Fixture::new();
        let prefix = prefix(1);
        let (mut header, bytes) = fixture_tensors(&prefix, 0..SHARDS, 0..3, LEGACY);
        let retained = [
            format!("{prefix}1.extra"),
            format!("{prefix}001.weight"),
            format!("{prefix}128.weight"),
            format!("{prefix}1.scales.extra"),
            format!("{}1.weight", super::prefix(2)),
            "language_model.model.layers.1.ple.key_proj.weight".into(),
            "language_model.model.layers.1.per_layer_model_projection.weight".into(),
        ];
        for name in &retained {
            header[name] = serde_json::Value::Null;
        }
        header["__metadata__"] = serde_json::json!({"format":"mlx"});
        let path = tmp.write(0, header, &bytes);
        let mut loader = Loader::new(LEGACY);
        let keys = loader.single(&path, &prefix).unwrap().unwrap();
        let kept = keys
            .iter()
            .filter(|key| !is_tensor(&prefix, key))
            .collect::<Vec<_>>();
        assert_eq!(kept.len(), retained.len());
        assert!(retained.iter().all(|name| kept.contains(&name)));
        assert!(loader.finish().is_some());
    }

    #[test]
    fn rejects_bad_offsets_and_truncation_and_preserves_other_layouts() {
        let tmp = Fixture::new();
        let prefix = prefix(1);
        let (header, bytes) = fixture_tensors(&prefix, 0..1, 0..3, LEGACY);
        let name = format!("{prefix}0.weight");
        let mut truncated = header.clone();
        truncated[&name]["data_offsets"] = serde_json::json!([usize::MAX - ROWS * 80, usize::MAX]);
        let path = tmp.write(0, truncated, &bytes);
        assert!(Loader::new(LEGACY).single(&path, &prefix).is_err());

        let path = tmp.write(1, header.clone(), &bytes[..bytes.len() - 1]);
        assert!(Loader::new(LEGACY).single(&path, &prefix).is_err());

        let mut overlap = header.clone();
        overlap[format!("{prefix}0.biases")]["data_offsets"] =
            overlap[format!("{prefix}0.scales")]["data_offsets"].clone();
        let path = tmp.write(2, overlap, &bytes);
        assert!(Loader::new(LEGACY).single(&path, &prefix).is_err());

        let width128 = Layout::Q4G32Width128;
        let path = tmp.write(5, header.clone(), &bytes);
        assert!(Loader::new(width128).single(&path, &prefix).unwrap().is_none());
        assert!(Layout::for_geometry(128, 64, 8).is_none());

        let mut f16 = header.clone();
        f16[format!("{prefix}0.scales")]["dtype"] = serde_json::json!("F16");
        let path = tmp.write(3, f16, &bytes);
        assert!(Loader::new(LEGACY).single(&path, &prefix).unwrap().is_none());

        let path = tmp.write(4, header, &bytes);
        let mut loader = Loader::new(LEGACY);
        assert!(loader.single(&path, &prefix).unwrap().is_some());
        assert!(loader.finish().is_none());

        let invalid_header = tmp.0.join("invalid.safetensors");
        std::fs::write(&invalid_header, u64::MAX.to_le_bytes()).unwrap();
        assert!(Loader::new(LEGACY).single(&invalid_header, &prefix).is_err());
    }
}
