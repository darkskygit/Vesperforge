//! Read-only metadata, hash geometry and streaming loader for PLE and Engram tables.

use std::{ffi::c_void, io, path::{Path, PathBuf}};

use serde::Deserialize;

use crate::{
    deepseek41_loader::PinnedShard,
    engram_stream::{
        DEFAULT_PLE_CACHE_MIB, EngramStreamBuilder, EngramStreamEngine, FilePool,
        StreamableTableBytes, TensorRange, cache_limit_bytes,
    },
    gguf::Encoding,
    mapped_safetensors::{Entry, Header, invalid},
    quant_config::{Mode, Quantization},
};

pub(crate) const SHARDS: usize = 128;
pub(crate) const HEADS: usize = 16;
const HEADS_PER_ORDER: usize = 8;
const COMPONENTS: [(&str, usize); 3] = [("weight", 4), ("scales", 2), ("biases", 2)];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Layout {
    /// MLX affine rows. `f16_scales` marks FP16 scales and biases, and BF16 otherwise.
    Affine { width: usize, group_size: usize, bits: usize, f16_scales: bool },
    Gguf { width: usize, encoding: Encoding },
}

impl Layout {
    pub(crate) fn for_geometry(head_width: usize, group_size: i32, bits: i32) -> Option<Self> {
        let (Ok(group_size), Ok(bits)) = (usize::try_from(group_size), usize::try_from(bits)) else {
            return None;
        };
        (matches!(head_width, 128 | 160)
            && matches!(group_size, 32 | 64 | 128)
            && matches!(bits, 2..=6 | 8)
            && head_width % group_size == 0
            && head_width * bits % 32 == 0)
            .then_some(Self::Affine { width: head_width, group_size, bits, f16_scales: false })
    }

    pub(crate) fn from_gguf(width: usize, encoding: Encoding) -> Option<Self> {
        if matches!(width, 128 | 160)
            && matches!(encoding, Encoding::Iq4Nl | Encoding::Q4_0 | Encoding::Q4_1 |
                                  Encoding::Q5_0 | Encoding::Q5_1 | Encoding::Q8_0 |
                                  Encoding::Bf16 | Encoding::F16)
        {
            Some(Self::Gguf { width, encoding })
        } else {
            None
        }
    }

    pub(crate) fn head_width(self) -> usize {
        match self {
            Self::Affine { width, .. } | Self::Gguf { width, .. } => width,
        }
    }

    pub(crate) fn group_size(self) -> i32 {
        match self {
            Self::Affine { group_size, .. } => group_size as i32,
            Self::Gguf { .. } => 0,
        }
    }

    pub(crate) fn bits(self) -> i32 {
        match self {
            Self::Affine { bits, .. } => bits as i32,
            Self::Gguf { .. } => 0,
        }
    }

    pub(crate) fn f16_scales(self) -> bool {
        matches!(self, Self::Affine { f16_scales: true, .. })
    }

    pub(crate) fn gguf_encoding(self) -> Option<Encoding> {
        match self {
            Self::Gguf { encoding, .. } => Some(encoding),
            Self::Affine { .. } => None,
        }
    }

    pub(crate) fn columns(self) -> [usize; 3] {
        match self {
            Self::Affine { width, group_size, bits, .. } => {
                [width * bits / 32, width / group_size, width / group_size]
            }
            Self::Gguf { width, encoding } => {
                let (block, bytes) = encoding.block();
                [width / block as usize * bytes as usize, 0, 0]
            }
        }
    }

    pub(crate) fn row_bytes(self) -> [usize; 3] {
        let cols = self.columns();
        if self.gguf_encoding().is_some() {
            return cols;
        }
        std::array::from_fn(|i| cols[i] * COMPONENTS[i].1)
    }

    pub(crate) fn total_row_bytes(self) -> usize {
        let [w, s, b] = self.row_bytes();
        w + s + b
    }
}

pub(crate) fn split_table_ranges(table: TensorRange) -> Box<[TensorRange]> {
    let rows = table.rows / SHARDS;
    (0..SHARDS)
        .map(|shard| TensorRange {
            file: table.file.clone(),
            start: table.start + shard * rows * table.row_bytes,
            row_bytes: table.row_bytes,
            rows,
        })
        .collect()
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

pub(crate) type Candidates<'a> = Vec<(usize, usize, &'a str)>;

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

pub(crate) fn is_table_tensor(name: &str) -> bool {
    name.contains(".ple.ple_embedding.ngram_embedding.shards.")
}

pub(crate) fn is_any_tensor(prefixes: &[String], name: &str) -> bool {
    prefixes.iter().any(|prefix| is_tensor(prefix, name))
}

pub(crate) fn eligible_layers(
    plan: &[u8],
    head_width: usize,
    quant: &Quantization,
) -> Vec<(usize, String, Layout)> {
    plan.iter()
        .enumerate()
        .filter(|&(_, &flags)| flags & 2 != 0)
        .filter_map(|(layer_idx, _)| {
            let prefix = prefix(layer_idx);
            let shard_quant = |shard| quant.resolve(&format!("{prefix}{shard}"));
            let spec = shard_quant(0)?;
            if spec.mode != Mode::Affine {
                return None;
            }
            let layout = Layout::for_geometry(head_width, spec.group_size, spec.bits)?;
            (1..SHARDS)
                .all(|shard| shard_quant(shard) == Some(spec))
                .then_some((layer_idx, prefix, layout))
        })
        .collect()
}

/// `open` returns the pinned descriptor of each shard path.
pub(crate) fn load_indexed(
    layers: &[(usize, String, Layout)],
    shards: &[(PathBuf, Vec<String>)],
    cache_bytes: usize,
    open: impl Fn(&Path) -> io::Result<PinnedShard>,
) -> Result<Option<(Box<EngramStreamEngine>, Vec<String>, StreamableTableBytes)>, (PathBuf, io::Error)> {
    if layers.is_empty() {
        return Ok(None);
    }
    let mut builder = EngramStreamBuilder::new(cache_bytes);
    let mut prefixes = Vec::new();
    for (layer_idx, prefix, layout) in layers {
        let mut loader = Loader::new(*layout);
        let mut compatible = true;
        for (shard, names) in shards {
            let candidates = indexed_names(prefix, names);
            match loader.indexed(candidates, || open(shard), builder.files_mut()) {
                Ok(true) => {}
                Ok(false) => {
                    compatible = false;
                    break;
                }
                Err(err) => return Err((shard.clone(), err)),
            }
        }
        if compatible && loader.finish_into(*layer_idx, &mut builder).is_some() {
            prefixes.push(prefix.clone());
        }
    }
    Ok(builder.finish().map(|engine| {
        let bytes = engine.table_bytes();
        (engine, prefixes, StreamableTableBytes::same(bytes))
    }))
}

pub(crate) fn load_single(
    layers: &[(usize, String, Layout)],
    shard: &PinnedShard,
    cache_bytes: usize,
) -> io::Result<Option<(Box<EngramStreamEngine>, Vec<String>, Vec<String>, StreamableTableBytes)>> {
    if layers.is_empty() {
        return Ok(None);
    }
    let mut builder = EngramStreamBuilder::new(cache_bytes);
    let mut prefixes = Vec::new();
    let mut all_keys = None;
    for (layer_idx, prefix, layout) in layers {
        let mut loader = Loader::new(*layout);
        if let Some(keys) = loader.single(shard, prefix, builder.files_mut())?
            && loader.finish_into(*layer_idx, &mut builder).is_some()
        {
            prefixes.push(prefix.clone());
            if all_keys.is_none() {
                all_keys = Some(keys);
            }
        }
    }
    Ok(builder.finish().map(|engine| {
        let bytes = engine.table_bytes();
        (
            engine,
            prefixes,
            all_keys.unwrap_or_default(),
            StreamableTableBytes::same(bytes),
        )
    }))
}

pub(crate) struct Loader {
    shards: Vec<[Option<TensorRange>; 3]>,
    rows: Option<usize>,
    layout: Layout,
    /// The first scales or biases dtype of the layer, across all its files.
    scales_f16: Option<bool>,
}

// Layouts that the old MLX path supports (for example unquantized rows or mixed
// BF16 and F16 groups in one layer) keep that path. Invalid offsets for a matching
// layout are loader errors.
impl Loader {
    pub(crate) fn new(layout: Layout) -> Self {
        Self {
            shards: (0..SHARDS).map(|_| [None, None, None]).collect(),
            rows: None,
            layout,
            scales_f16: None,
        }
    }

    /// Add the `candidates` of one shard. `open` runs only when there is a candidate.
    pub(crate) fn indexed(
        &mut self,
        candidates: Candidates<'_>,
        open: impl FnOnce() -> io::Result<PinnedShard>,
        files: &mut FilePool,
    ) -> io::Result<bool> {
        if candidates.is_empty() {
            return Ok(true);
        }
        let shard = open()?;
        let header = Header::read(&shard.file)?;
        self.add(&shard, &header, candidates, files)
    }

    pub(crate) fn single(
        &mut self,
        shard: &PinnedShard,
        prefix: &str,
        files: &mut FilePool,
    ) -> io::Result<Option<Vec<String>>> {
        let header = Header::read(&shard.file)?;
        let candidates = header
            .entries
            .keys()
            .filter_map(|name| {
                let (index, field) = key(prefix, name)?;
                Some((index, field, name.as_str()))
            })
            .collect();
        if self.add(shard, &header, candidates, files)? {
            Ok(Some(header.entries.into_keys().collect()))
        } else {
            Ok(None)
        }
    }

    fn add(
        &mut self,
        pinned: &PinnedShard,
        header: &Header,
        candidates: Candidates<'_>,
        files: &mut FilePool,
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
            let width = self.layout.columns()[component];
            let row_bytes = width * COMPONENTS[component].1;
            let [rows, columns] = entry.shape.as_slice() else {
                return Ok(false);
            };
            let dtype = match (component, entry.dtype.as_str()) {
                (0, "U32") => true,
                (1 | 2, "BF16") => !*self.scales_f16.get_or_insert(false),
                (1 | 2, "F16") => *self.scales_f16.get_or_insert(true),
                _ => false,
            };
            if !dtype || *columns != width {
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
            tensors.push((shard, component, range, row_bytes, *rows));
        }
        tensors.sort_unstable_by_key(|(_, _, range, _, _)| range.start);
        if tensors
            .windows(2)
            .any(|pair| pair[0].2.end > pair[1].2.start)
        {
            return Err(invalid("overlapping PLE tensor ranges"));
        }
        let file = files.open(pinned, header.file_len)?;
        for (shard, component, range, row_bytes, rows) in tensors {
            self.shards[shard][component] = Some(TensorRange {
                file: file.clone(),
                start: range.start,
                row_bytes,
                rows,
            });
        }
        Ok(true)
    }

    pub(crate) fn finish_into(
        self,
        layer_idx: usize,
        builder: &mut EngramStreamBuilder,
    ) -> Option<u64> {
        let rows = self.rows?;
        let shards = self
            .shards
            .into_iter()
            .map(|[w, s, b]| Some([w?, s?, b?]))
            .collect::<Option<Box<_>>>()?;
        let ranges: Box<[_]> = shards.into_vec().into_iter().flatten().collect();
        let table_bytes = ranges.iter().map(TensorRange::byte_len).sum();
        let mut layout = self.layout;
        if let Layout::Affine { f16_scales, .. } = &mut layout {
            *f16_scales = self.scales_f16 == Some(true);
        }
        builder.add_layer(layer_idx, layout, rows, ranges);
        Some(table_bytes)
    }

    #[cfg(test)]
    pub(crate) fn finish_standalone(
        self,
        layer_idx: usize,
        files: FilePool,
        cache_bytes: usize,
    ) -> Option<Box<EngramStreamEngine>> {
        let mut builder = EngramStreamBuilder::new(cache_bytes);
        *builder.files_mut() = files;
        self.finish_into(layer_idx, &mut builder)?;
        builder.finish()
    }
}

#[repr(C)]
pub(crate) struct Hash {
    multipliers: [i64; 3],
    sizes: [i64; HEADS],
    offsets: [i64; HEADS],
}

impl Hash {
    #[cfg(test)]
    pub(crate) fn new_for_test(
        multipliers: [i64; 3],
        sizes: [i64; HEADS],
        offsets: [i64; HEADS],
    ) -> Self {
        Self { multipliers, sizes, offsets }
    }

    pub(crate) fn indices(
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

pub(crate) fn default_cache_bytes() -> usize {
    cache_limit_bytes(DEFAULT_PLE_CACHE_MIB)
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

pub(crate) type PrefetchRows =
    unsafe extern "C" fn(*const c_void, *const Hash, *const u32, usize, u32, *const u32);

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        fs::File,
        io::Write,
        ops::Range,
        path::PathBuf,
        sync::atomic::{AtomicUsize, Ordering},
    };

    const ROWS: usize = 11;
    const LEGACY: Layout = affine(160, 32, 4, false);

    const fn affine(width: usize, group_size: usize, bits: usize, f16_scales: bool) -> Layout {
        Layout::Affine { width, group_size, bits, f16_scales }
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

    fn byte(layer: usize, shard: usize, component: usize, row: usize, column: usize) -> u8 {
        (17 * layer + 43 * shard + 71 * component + 31 * row + 7 * column + (row ^ column)) as u8
    }

    fn fixture_tensors(
        layer: usize,
        prefix: &str,
        shards: Range<usize>,
        components: Range<usize>,
        layout: Layout,
    ) -> (serde_json::Value, Vec<u8>) {
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for shard in shards {
            for component in components.clone() {
                let (suffix, element_bytes) = COMPONENTS[component];
                let dtype = match (component, layout.f16_scales()) {
                    (0, _) => "U32",
                    (_, true) => "F16",
                    (_, false) => "BF16",
                };
                let width = layout.columns()[component];
                let bytes = width * element_bytes;
                let start = data.len();
                for row in 0..ROWS {
                    data.extend(
                        (0..bytes).map(|column| byte(layer, shard, component, row, column)),
                    );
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

    fn reference(
        layer: usize,
        hash: &Hash,
        tokens: &[u32],
        eos: u32,
        layout: Layout,
    ) -> [Vec<u8>; 3] {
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
        let row_lengths = layout.row_bytes();
        let mut output = row_lengths.map(|bytes| vec![0; tokens.len() * HEADS * bytes]);
        for (shard, rows) in buckets.iter().enumerate() {
            for &(position, row) in rows {
                for (component, bytes) in row_lengths.into_iter().enumerate() {
                    for column in 0..bytes {
                        output[component][position * bytes + column] =
                            byte(layer, shard, component, row, column);
                    }
                }
            }
        }
        output
    }

    fn packed(
        engine: &EngramStreamEngine,
        binding_idx: usize,
        tokens: &[u32],
        eos: u32,
        chunks: &[usize],
        use_prefetch: bool,
    ) -> [Vec<u8>; 3] {
        let hash = hash();
        let binding = &engine.bindings()[binding_idx];
        let width = binding.head_width as usize;
        let layout = match binding.gguf_encoding {
            Some(encoding) => Layout::from_gguf(width, encoding),
            None => Layout::for_geometry(width, binding.group_size, binding.bits),
        }.unwrap();
        let [weight_bytes, scale_bytes, bias_bytes] = layout.row_bytes();
        let mut output = layout
            .row_bytes()
            .map(|bytes| vec![0xa5; tokens.len() * HEADS * bytes]);
        let mut start = 0;
        let mut history = [eos, eos];
        for &count in chunks {
            let part = &tokens[start..start + count];
            if use_prefetch && count > 0 && count <= 16 {
                // SAFETY: Valid binding pointer and aligned inputs for the slice.
                unsafe {
                    (binding.prefetch)(
                        binding.tables,
                        &hash,
                        part.as_ptr(),
                        count,
                        eos,
                        history.as_ptr(),
                    );
                }
            }
            let [w, s, b] = &mut output;
            // SAFETY: Complete, separate buffers for the declared positions.
            unsafe {
                assert!((binding.pack)(
                    binding.tables,
                    &hash,
                    part.as_ptr(),
                    count,
                    eos,
                    history.as_mut_ptr(),
                    w[start * HEADS * weight_bytes..].as_mut_ptr(),
                    if s.is_empty() {
                        std::ptr::null_mut()
                    } else {
                        s[start * HEADS * scale_bytes..].as_mut_ptr()
                    },
                    if b.is_empty() {
                        std::ptr::null_mut()
                    } else {
                        b[start * HEADS * bias_bytes..].as_mut_ptr()
                    },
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
    fn engram_iq4_nl_preserves_raw_rows_and_clock_hits() {
        let tmp = Fixture::new();
        for (id, width) in [128, 160].into_iter().enumerate() {
            let layout = Layout::from_gguf(width, Encoding::Iq4Nl).unwrap();
            let row_bytes = layout.total_row_bytes();
            // The GGUF tensor starts inside a page and some rows straddle a page.
            let start = 96;
            let mut data = vec![0; start];
            for shard in 0..SHARDS {
                for row in 0..ROWS {
                    data.extend((0..row_bytes).map(|col| byte(1, shard, 0, row, col)));
                }
            }
            let path = tmp.0.join(format!("{id}.gguf"));
            std::fs::write(&path, &data).unwrap();
            let mut builder = EngramStreamBuilder::new(1 << 20);
            let file = builder
                .files_mut()
                .open(&PinnedShard::open(&path).unwrap(), data.len())
                .unwrap();
            let ranges = split_table_ranges(TensorRange {
                file,
                start,
                row_bytes,
                rows: SHARDS * ROWS,
            });
            builder.add_layer(1, layout, ROWS, ranges);
            let engine = builder.finish().unwrap();
            assert_eq!(engine.table_bytes(), (data.len() - start) as u64);
            assert!(!engine.is_cache_allocated());

            let eos = 248044;
            let tokens: Vec<u32> = (0..48)
                .map(|i| if i % 7 == 0 { eos } else { i * 19 })
                .collect();
            let expected = reference(1, &hash(), &tokens, eos, layout);
            assert_eq!(
                packed(&engine, 0, &tokens, eos, &[tokens.len()], false),
                expected
            );
            let cold = engine.stats();
            assert!(cold.nocache_pread_calls > 0);
            assert!(cold.nocache_pread_calls < cold.cache_misses);
            assert_eq!(packed(&engine, 0, &tokens, eos, &[12, 36], true), expected);
            let warm = engine.stats();
            assert_eq!(warm.nocache_pread_calls, cold.nocache_pread_calls);
            assert_eq!(
                warm.cache_hits - cold.cache_hits,
                (tokens.len() * HEADS) as u64
            );
        }
    }

    #[test]
    fn overwriting_a_table_fails_hot_cold_and_prefetched_rows() {
        let gguf = Layout::from_gguf(128, Encoding::Iq4Nl).unwrap();
        for layout in [affine(128, 32, 4, false), gguf] {
            for case in ["hot", "cold", "prefetched"] {
                let tmp = Fixture::new();
                let [w_bytes, s_bytes, b_bytes] = layout.row_bytes();
                let components: Vec<usize> =
                    [w_bytes, s_bytes, b_bytes].into_iter().filter(|&bytes| bytes > 0).collect();
                let mut builder = EngramStreamBuilder::new(1 << 20);
                // One file for each component, and the edit only touches the last one.
                let tables: Vec<_> = components
                    .iter()
                    .enumerate()
                    .map(|(id, &row_bytes)| {
                        let path = tmp.0.join(format!("{id}.bin"));
                        let data = vec![id as u8 + 1; SHARDS * ROWS * row_bytes];
                        std::fs::write(&path, &data).unwrap();
                        let file = builder.files_mut().open(&PinnedShard::open(&path).unwrap(), data.len()).unwrap();
                        split_table_ranges(TensorRange { file, start: 0, row_bytes, rows: SHARDS * ROWS })
                    })
                    .collect();
                let ranges = (0..SHARDS).flat_map(|shard| tables.iter().map(move |t| t[shard].clone())).collect();
                builder.add_layer(1, layout, ROWS, ranges);
                let engine = builder.finish().unwrap();

                let eos = 248_044;
                let hash = hash();
                let binding = &engine.bindings()[0];
                let pack = |token: u32| {
                    let mut history = [eos, eos];
                    let mut out = [w_bytes, s_bytes, b_bytes].map(|bytes| vec![0u8; HEADS * bytes]);
                    let [w, s, b] = out.each_mut().map(|part| part.as_mut_ptr());
                    // SAFETY: The buffers hold one token for the binding's layout.
                    let ok = unsafe {
                        (binding.pack)(binding.tables, &hash, &token, 1, eos, history.as_mut_ptr(), w, s, b)
                    };
                    (ok, history)
                };
                assert_eq!(pack(11), (true, [eos, 11]));
                let token = if case == "hot" { 11 } else { 12 };
                if case == "prefetched" {
                    let history = [eos, eos];
                    // SAFETY: The binding and its inputs are valid for this call.
                    unsafe { (binding.prefetch)(binding.tables, &hash, &token, 1, eos, history.as_ptr()) };
                    engine.wait_for_prefetches();
                }
                let before = engine.stats();
                let path = tmp.0.join(format!("{}.bin", components.len() - 1));
                let len = std::fs::metadata(&path).unwrap().len();
                let file = File::options().write(true).open(&path).unwrap();
                std::os::unix::fs::FileExt::write_all_at(&file, &[0xee], len - 1).unwrap();

                assert_eq!(pack(token), (false, [eos, eos]), "{case} {layout:?}");
                let after = engine.stats();
                assert_eq!(after.nocache_pread_calls, before.nocache_pread_calls, "{case} {layout:?}");
                assert_eq!(after.prefetches_hit, 0, "{case} {layout:?}");
                assert_eq!(pack(11), (false, [eos, eos]), "{case} {layout:?}");
                assert!(engine.guard().verify_all().is_err());
            }
        }
    }

    #[test]
    fn matches_host_packer_across_shards_eos_and_prefill_boundaries() {
        for layout in [
            LEGACY,
            affine(128, 32, 4, false),
            affine(128, 64, 4, false),
            affine(128, 32, 8, false),
            affine(128, 64, 8, false),
            affine(160, 32, 2, false),
            affine(128, 128, 3, false),
            affine(160, 32, 4, true),
            affine(128, 32, 8, true),
            affine(128, 64, 8, true),
            affine(128, 32, 2, true),
            affine(160, 32, 6, true),
        ] {
            check_host_packer(layout);
        }
    }

    fn check_host_packer(layout: Layout) {
        let tmp = Fixture::new();
        let prefix = prefix(1);
        let mut files = FilePool::default();
        let geometry = Layout::for_geometry(layout.head_width(), layout.group_size(), layout.bits());
        let mut loader = Loader::new(geometry.unwrap());
        for (part, components) in [0..1, 1..3].into_iter().enumerate() {
            let (header, bytes) = fixture_tensors(1, &prefix, 0..SHARDS, components, layout);
            let names = header
                .as_object()
                .unwrap()
                .keys()
                .cloned()
                .collect::<Vec<_>>();
            let path = tmp.write(part, header, &bytes);
            assert!(
                loader
                    .indexed(indexed_names(&prefix, &names), || PinnedShard::open(&path), &mut files)
                    .unwrap()
            );
        }
        let engine = loader.finish_standalone(1, files, 4 << 20).unwrap();
        assert!(!engine.is_cache_allocated());
        assert_eq!(engine.cache_allocated_bytes(), 0);
        assert_eq!(engine.bindings()[0].shard_rows, ROWS);
        assert_eq!(engine.bindings()[0].f16_scales, layout.f16_scales(), "{layout:?}");

        let eos = 248_044;
        let mut tokens = (0..1093u32)
            .map(|t| (t * 39_813) % 248_320)
            .collect::<Vec<_>>();
        for index in [0, 2, 3, 4, 7, 38, 71, tokens.len() - 1] {
            tokens[index] = eos;
        }
        let expected = reference(1, &hash(), &tokens, eos, layout);
        assert_eq!(packed(&engine, 0, &tokens, eos, &[tokens.len()], false), expected);
        assert!(engine.is_cache_allocated());
        assert!(engine.cache_allocated_bytes() > 0 && engine.cache_allocated_bytes() <= (4 << 20));
        let stats_after_first = engine.stats();
        assert!(stats_after_first.nocache_pread_calls > 0);
        assert!(stats_after_first.coalesced_batches > 0);

        // Second pass on the exact same tokens hits the bounded hot cache with zero pread syscalls.
        assert_eq!(
            packed(&engine, 0, &tokens, eos, &[0, 1, 2, 4, 31, 32, 1023, 0], false),
            expected
        );
        let stats_after_second = engine.stats();
        assert_eq!(
            stats_after_second.nocache_pread_calls,
            stats_after_first.nocache_pread_calls
        );
        assert!(stats_after_second.cache_hits > stats_after_first.cache_hits);

        // Async prefetch path across 1-token chunks matches bit-for-bit.
        assert_eq!(
            packed(&engine, 0, &tokens, eos, &vec![1; tokens.len()], true),
            expected
        );
    }

    #[test]
    fn supports_multilayer_engram_with_per_layer_scale_dtypes_and_async_prefetch_hits() {
        let tmp = Fixture::new();
        let mut builder = EngramStreamBuilder::new(1 << 20);
        let layouts = [(1usize, affine(128, 64, 4, true)), (5usize, affine(128, 64, 4, false))];
        for (layer, layout) in layouts {
            let pfx = prefix(layer);
            let (header, bytes) = fixture_tensors(layer, &pfx, 0..SHARDS, 0..3, layout);
            let names = header
                .as_object()
                .unwrap()
                .keys()
                .cloned()
                .collect::<Vec<_>>();
            let path = tmp.write(layer, header, &bytes);
            let mut loader = Loader::new(affine(128, 64, 4, false));
            assert!(
                loader
                    .indexed(indexed_names(&pfx, &names), || PinnedShard::open(&path), builder.files_mut())
                    .unwrap()
            );
            assert!(loader.finish_into(layer, &mut builder).is_some());
        }
        let engine = builder.finish().unwrap();
        assert!(!engine.is_cache_allocated());
        let bindings = engine.bindings();
        assert_eq!(bindings.len(), 2);
        assert_eq!(bindings[0].layer_idx, 1);
        assert_eq!(bindings[1].layer_idx, 5);
        assert_eq!(bindings[0].group_size, 64);
        assert!(bindings[0].f16_scales);
        assert!(!bindings[1].f16_scales);

        let eos = 248_044;
        let tokens: Vec<u32> = (0..16u32).map(|i| (i * 199 + 7) % 248_320).collect();
        for (idx, (layer, layout)) in layouts.into_iter().enumerate() {
            let expected = reference(layer, &hash(), &tokens, eos, layout);
            let got = packed(&engine, idx, &tokens, eos, &[1, 2, 4, 9], true);
            assert_eq!(got, expected);
        }
        let stats = engine.stats();
        assert!(stats.prefetches_launched > 0);
        assert_eq!(stats.prefetches_hit, stats.prefetches_launched);
    }

    #[test]
    fn scale_dtype_latches_per_layer_across_files() {
        let tmp = Fixture::new();
        let mut shards = Vec::new();
        // Each layer splits its components over two files. Layer 2 mixes BF16 scales with F16 biases.
        for (layer, first, second) in [
            (1, affine(128, 32, 8, true), affine(128, 32, 8, true)),
            (2, affine(128, 32, 8, false), affine(128, 32, 8, true)),
            (3, affine(128, 32, 8, false), affine(128, 32, 8, false)),
        ] {
            for (part, (components, layout)) in [(0..2, first), (2..3, second)].into_iter().enumerate() {
                let (header, bytes) = fixture_tensors(layer, &prefix(layer), 0..SHARDS, components, layout);
                let names: Vec<String> = header.as_object().unwrap().keys().cloned().collect();
                shards.push((tmp.write(layer * 2 + part, header, &bytes), names));
            }
        }
        let geometry = affine(128, 32, 8, false);
        let layers: Vec<_> = [1, 2, 3].map(|layer| (layer, prefix(layer), geometry)).into();
        let (engine, prefixes, _) =
            load_indexed(&layers, &shards, 1 << 20, PinnedShard::open).unwrap().unwrap();
        assert_eq!(prefixes, [prefix(1), prefix(3)]);
        let bindings = engine.bindings();
        let flags: Vec<_> = bindings.iter().map(|b| (b.layer_idx, b.f16_scales)).collect();
        assert_eq!(flags, [(1, true), (3, false)]);
        let eos = 248_044;
        let tokens: Vec<u32> = (0..9u32).map(|i| i * 7_919 + 3).collect();
        for (idx, layer) in [1, 3].into_iter().enumerate() {
            let expected = reference(layer, &hash(), &tokens, eos, geometry);
            assert_eq!(packed(&engine, idx, &tokens, eos, &[2, 7], false), expected);
        }
    }

    #[test]
    fn editing_a_resident_layer_file_keeps_streamed_layers_valid() {
        let tmp = Fixture::new();
        let geometry = affine(128, 32, 8, false);
        let mut shards = Vec::new();
        // Layer 1 streams from one file. Layer 2 registers its first file, then its F16 biases in
        // the second file send it back to the resident path.
        for (id, layer, components, layout) in [
            (0, 1, 0..3, geometry),
            (1, 2, 0..2, geometry),
            (2, 2, 2..3, affine(128, 32, 8, true)),
        ] {
            let (header, bytes) = fixture_tensors(layer, &prefix(layer), 0..SHARDS, components, layout);
            let names: Vec<String> = header.as_object().unwrap().keys().cloned().collect();
            shards.push((tmp.write(id, header, &bytes), names));
        }
        let layers: Vec<_> = [1, 2].map(|layer| (layer, prefix(layer), geometry)).into();
        let (engine, prefixes, _) =
            load_indexed(&layers, &shards, 1 << 20, PinnedShard::open).unwrap().unwrap();
        assert_eq!(prefixes, [prefix(1)]);

        let eos = 248_044;
        let tokens: Vec<u32> = (0..9u32).map(|i| i * 7_919 + 3).collect();
        let expected = reference(1, &hash(), &tokens, eos, geometry);
        assert_eq!(packed(&engine, 0, &tokens, eos, &[4, 5], false), expected);

        let path = &shards[1].0;
        let len = std::fs::metadata(path).unwrap().len();
        let file = File::options().write(true).open(path).unwrap();
        std::os::unix::fs::FileExt::write_all_at(&file, &[0xee], len - 1).unwrap();

        assert!(engine.guard().verify_all().is_ok());
        let before = engine.stats().nocache_pread_calls;
        let cold: Vec<u32> = (0..9u32).map(|i| i * 6_007 + 11).collect();
        let cold_expected = reference(1, &hash(), &cold, eos, geometry);
        assert_eq!(packed(&engine, 0, &cold, eos, &[9], false), cold_expected);
        assert!(engine.stats().nocache_pread_calls > before);
        assert_eq!(packed(&engine, 0, &tokens, eos, &[9], false), expected);
        assert!(engine.guard().verify_all().is_ok());

        let path = &shards[0].0;
        let len = std::fs::metadata(path).unwrap().len();
        let file = File::options().write(true).open(path).unwrap();
        std::os::unix::fs::FileExt::write_all_at(&file, &[0xee], len - 1).unwrap();
        assert!(engine.guard().verify_all().is_err());
    }

    #[test]
    fn for_geometry_accepts_divisible_affine_layouts_only() {
        for width in [128, 160] {
            for group_size in [32, 64, 128] {
                for bits in [2, 3, 4, 5, 6, 8] {
                    let layout = Layout::for_geometry(width, group_size, bits);
                    assert_eq!(layout.is_some(), width % group_size as usize == 0, "{width} {group_size} {bits}");
                    if let Some(layout) = layout {
                        let groups = width / group_size as usize;
                        assert_eq!(layout.row_bytes(), [width * bits as usize / 8, groups * 2, groups * 2]);
                        assert!(!layout.f16_scales());
                    }
                }
            }
        }
        for (width, group_size, bits) in [(192, 32, 4), (128, 16, 4), (128, 256, 4), (128, 32, 1),
                                          (128, 32, 7), (128, 32, 16), (128, -32, 4), (128, 32, 0)] {
            assert!(Layout::for_geometry(width, group_size, bits).is_none(), "{width} {group_size} {bits}");
        }
    }

    #[test]
    fn separates_only_canonical_embedding_components_in_single_file() {
        let tmp = Fixture::new();
        let prefix = prefix(1);
        let (mut header, bytes) = fixture_tensors(1, &prefix, 0..SHARDS, 0..3, LEGACY);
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
        let mut files = FilePool::default();
        let mut loader = Loader::new(LEGACY);
        let keys = loader.single(&PinnedShard::open(&path).unwrap(), &prefix, &mut files).unwrap().unwrap();
        let kept = keys
            .iter()
            .filter(|key| !is_tensor(&prefix, key))
            .collect::<Vec<_>>();
        assert_eq!(kept.len(), retained.len());
        assert!(retained.iter().all(|name| kept.contains(&name)));
        assert!(loader.finish_standalone(1, files, 0).is_some());
    }

    #[test]
    fn rejects_bad_offsets_and_truncation_and_preserves_other_layouts() {
        let tmp = Fixture::new();
        let prefix = prefix(1);
        let (header, bytes) = fixture_tensors(1, &prefix, 0..1, 0..3, LEGACY);
        let name = format!("{prefix}0.weight");
        let mut truncated = header.clone();
        truncated[&name]["data_offsets"] = serde_json::json!([usize::MAX - ROWS * 80, usize::MAX]);
        let path = tmp.write(0, truncated, &bytes);
        let mut files = FilePool::default();
        assert!(Loader::new(LEGACY).single(&PinnedShard::open(&path).unwrap(), &prefix, &mut files).is_err());

        let path = tmp.write(1, header.clone(), &bytes[..bytes.len() - 1]);
        assert!(Loader::new(LEGACY).single(&PinnedShard::open(&path).unwrap(), &prefix, &mut files).is_err());

        let mut overlap = header.clone();
        overlap[format!("{prefix}0.biases")]["data_offsets"] =
            overlap[format!("{prefix}0.scales")]["data_offsets"].clone();
        let path = tmp.write(2, overlap, &bytes);
        assert!(Loader::new(LEGACY).single(&PinnedShard::open(&path).unwrap(), &prefix, &mut files).is_err());

        let width128 = affine(128, 32, 4, false);
        let path = tmp.write(5, header.clone(), &bytes);
        assert!(
            Loader::new(width128)
                .single(&PinnedShard::open(&path).unwrap(), &prefix, &mut files)
                .unwrap()
                .is_none()
        );

        // F16 scales with BF16 biases in one layer, or another group dtype, keep the resident path.
        let pairs = [("F16", "BF16"), ("BF16", "F16"), ("F32", "F32"), ("F16", "U16")];
        for (id, (scales, biases)) in pairs.into_iter().enumerate() {
            let mut mixed = header.clone();
            mixed[format!("{prefix}0.scales")]["dtype"] = serde_json::json!(scales);
            mixed[format!("{prefix}0.biases")]["dtype"] = serde_json::json!(biases);
            let path = tmp.write(10 + id, mixed, &bytes);
            assert!(
                Loader::new(LEGACY)
                    .single(&PinnedShard::open(&path).unwrap(), &prefix, &mut files)
                    .unwrap()
                    .is_none(),
                "{scales} {biases}"
            );
        }

        let path = tmp.write(4, header, &bytes);
        let mut loader = Loader::new(LEGACY);
        assert!(loader.single(&PinnedShard::open(&path).unwrap(), &prefix, &mut files).unwrap().is_some());
        assert!(loader.finish_standalone(1, files, 0).is_none());

        let invalid_header = tmp.0.join("invalid.safetensors");
        std::fs::write(&invalid_header, u64::MAX.to_le_bytes()).unwrap();
        let mut files = FilePool::default();
        assert!(
            Loader::new(LEGACY)
                .single(&PinnedShard::open(&invalid_header).unwrap(), &prefix, &mut files)
                .is_err()
        );
    }

    #[test]
    fn eligible_layers_and_tensor_matching_cover_all_families_and_boundaries() {
        use crate::quant_config::{QuantSpec, Quantization};

        let q4_quant = |shard_override: Option<(&str, QuantSpec)>| -> Quantization {
            let mut overrides = std::collections::BTreeMap::new();
            let ple_spec = QuantSpec::affine(32, 4);
            overrides.insert(format!("{}0", prefix(1)), Some(ple_spec));
            if let Some((key, spec)) = shard_override {
                overrides.insert(key.into(), Some(spec));
            }
            Quantization {
                defaults: Some(QuantSpec::affine(64, 4)),
                overrides,
                ..Quantization::default()
            }
        };

        let ple_plan = [1u8, 3u8, 1u8, 0u8];
        let dense_plan = [1u8, 1u8, 1u8, 0u8];
        // Note: shards 1..127 fall back to defaults (64, 4), so only shard 0 having (32, 4)
        // must fail the all-128-shards consistency check.
        assert!(eligible_layers(&ple_plan, 128, &q4_quant(None)).is_empty());

        // Uniform affine across all 128 shards passes for both Qwen4 (128) and Flash-Next (160).
        let uniform_g32 = Quantization {
            defaults: Some(QuantSpec::affine(32, 4)),
            ..Quantization::default()
        };
        let uniform_g64 = Quantization {
            defaults: Some(QuantSpec::affine(64, 4)),
            ..Quantization::default()
        };
        assert_eq!(
            eligible_layers(&ple_plan, 128, &uniform_g32),
            vec![(1, prefix(1), affine(128, 32, 4, false))]
        );
        assert_eq!(
            eligible_layers(&ple_plan, 128, &uniform_g64),
            vec![(1, prefix(1), affine(128, 64, 4, false))]
        );
        assert_eq!(
            eligible_layers(&ple_plan, 160, &uniform_g32),
            vec![(1, prefix(1), affine(160, 32, 4, false))]
        );
        let uniform_q8_g64 = Quantization {
            defaults: Some(QuantSpec::affine(64, 8)),
            ..Quantization::default()
        };
        assert_eq!(
            eligible_layers(&ple_plan, 128, &uniform_q8_g64),
            vec![(1, prefix(1), affine(128, 64, 8, false))]
        );
        // Flash-Next width 160 does not stream g64, Dense27B has no PLE layers, Mxfp4 is non-affine.
        assert!(eligible_layers(&ple_plan, 160, &uniform_g64).is_empty());
        assert!(eligible_layers(&dense_plan, 128, &uniform_g32).is_empty());
        let mxfp4 = Quantization {
            defaults: Some(QuantSpec { group_size: 32, bits: 4, mode: Mode::Mxfp4 }),
            ..Quantization::default()
        };
        assert!(eligible_layers(&ple_plan, 128, &mxfp4).is_empty());

        // Heterogeneous shard 127 override disqualifies the layer.
        let mut hetero = uniform_g32.clone();
        hetero.overrides.insert(format!("{}127", prefix(1)), Some(QuantSpec::affine(64, 4)));
        assert!(eligible_layers(&ple_plan, 128, &hetero).is_empty());

        let prefixes = vec![prefix(1)];
        let cases = [
            (format!("{}0.weight", prefix(1)), true),
            (format!("{}127.scales", prefix(1)), true),
            (format!("{}42.biases", prefix(1)), true),
            (format!("{}001.weight", prefix(1)), false),
            (format!("{}+1.weight", prefix(1)), false),
            (format!("{}128.weight", prefix(1)), false),
            (format!("{}0.scales.extra", prefix(1)), false),
            (format!("{}0.extra", prefix(1)), false),
            (format!("{}0.weight", prefix(2)), false),
            ("language_model.model.layers.1.ple.key_proj.weight".into(), false),
            ("language_model.lm_head.weight".into(), false),
            ("model.language_model.embed_tokens.weight".into(), false),
        ];
        for (name, expected) in cases {
            assert_eq!(is_any_tensor(&prefixes, &name), expected, "name={name}");
        }
    }
}
