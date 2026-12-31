//! Checkpoint-backed F_NOCACHE streaming rows for the GLM token lookup.

use std::{io, path::{Path, PathBuf}};

use serde::Deserialize;

use crate::{
    deepseek41_loader::PinnedShard,
    engram_stream::{
        DEFAULT_GLM_CACHE_MIB, EmbedEncoding, FilePool, GlmStreamEmbed, StreamEmbed,
        StreamableTableBytes, TensorRange, cache_limit_bytes,
    },
    mapped_safetensors::{Entry, Header, invalid},
    quant_config::{Mode, QuantSpec, Quantization},
};

pub(crate) const PREFIX: &str = "model.language_model.embed_tokens";
pub(crate) const NAMES: [&str; 3] = [
    "model.language_model.embed_tokens.weight",
    "model.language_model.embed_tokens.scales",
    "model.language_model.embed_tokens.biases",
];
/// The table as an mlx-vlm checkpoint stores it.
pub(crate) const VLM_PREFIX: &str = "language_model.model.embed_tokens";
pub(crate) const VLM_NAMES: [&str; 3] = [
    "language_model.model.embed_tokens.weight",
    "language_model.model.embed_tokens.scales",
    "language_model.model.embed_tokens.biases",
];
const FAMILIES: [(&str, [&str; 3]); 2] = [(PREFIX, NAMES), (VLM_PREFIX, VLM_NAMES)];

const ROWS: usize = 154_880;
const LAYOUT: [(&str, usize, usize); 3] = [("U32", 1024, 4), ("BF16", 64, 2), ("BF16", 64, 2)];

pub(crate) fn is_tensor(name: &str) -> bool {
    NAMES.contains(&name) || VLM_NAMES.contains(&name)
}

/// Whether the table stored under `prefix` is affine 8-bit in groups of 64. The
/// quantization entry resolves under the stored name.
fn is_eligible_at(quant: &Quantization, prefix: &str) -> bool {
    quant.resolve(prefix) == Some(QuantSpec::affine(64, 8))
}

/// The one name family (canonical or mlx-vlm) of the table among `shards`. A checkpoint that
/// stores parts of it under both is an error.
fn family(shards: &[(PathBuf, Vec<String>)]) -> Result<Option<usize>, (PathBuf, io::Error)> {
    let mut found = None;
    for (shard, names) in shards {
        for (index, (_, family)) in FAMILIES.iter().enumerate() {
            if names.iter().any(|name| family.contains(&name.as_str())) {
                if found.is_some_and(|other| other != index) {
                    return Err((shard.clone(), invalid("GLM embedding table stored under two prefixes")));
                }
                found = Some(index);
            }
        }
    }
    Ok(found)
}

/// `open` returns the pinned descriptor of each shard path.
pub(crate) fn load_indexed(
    quant: &Quantization,
    shards: &[(PathBuf, Vec<String>)],
    open: impl Fn(&Path) -> io::Result<PinnedShard>,
) -> Result<Option<(Box<GlmStreamEmbed>, StreamableTableBytes)>, (PathBuf, io::Error)> {
    let Some(index) = family(shards)? else {
        return Ok(None);
    };
    let (prefix, names) = FAMILIES[index];
    if !is_eligible_at(quant, prefix) {
        return Ok(None);
    }
    let mut loader = Loader { names, ..Loader::default() };
    for (shard, names) in shards {
        match loader.add(names, || open(shard)) {
            Ok(true) => {}
            Ok(false) => return Ok(None),
            Err(err) => return Err((shard.clone(), err)),
        }
    }
    Ok(loader.finish().map(|table| {
        let bytes = table.table_bytes();
        (table, StreamableTableBytes::same(bytes))
    }))
}

pub(crate) fn default_cache_bytes() -> usize {
    cache_limit_bytes(DEFAULT_GLM_CACHE_MIB)
}

pub(crate) struct Loader {
    files: FilePool,
    components: [Option<TensorRange>; 3],
    /// The stored names of the weight, scales and biases.
    names: [&'static str; 3],
}

impl Default for Loader {
    fn default() -> Self {
        Self {
            files: FilePool::default(),
            components: [None, None, None],
            names: NAMES,
        }
    }
}

impl Loader {
    /// Add the components among `names`. `open` runs only when the shard holds one.
    pub(crate) fn add(
        &mut self,
        names: &[String],
        open: impl FnOnce() -> io::Result<PinnedShard>,
    ) -> io::Result<bool> {
        let components = self
            .names
            .iter()
            .enumerate()
            .filter(|(_, name)| names.iter().any(|candidate| candidate == **name));
        let components: Vec<_> = components.collect();
        if components.is_empty() {
            return Ok(true);
        }
        let shard = open()?;
        let header = Header::read(&shard.file)?;
        let mut ranges = Vec::with_capacity(components.len());
        for (i, &name) in components {
            let entry = header
                .entries
                .get(name)
                .ok_or_else(|| invalid(format!("missing indexed tensor {name}")))?;
            let entry = Entry::deserialize(entry)?;
            let (dtype, width, item_size) = LAYOUT[i];
            let row_bytes = width * item_size;
            if entry.dtype != dtype || entry.shape != [ROWS, width] {
                return Ok(false);
            }
            ranges.push((
                i,
                row_bytes,
                header
                    .range(&entry, ROWS * row_bytes)
                    .map_err(|err| invalid(format!("{name}: {err}")))?,
            ));
        }
        ranges.sort_unstable_by_key(|(_, _, range)| range.start);
        if ranges
            .windows(2)
            .any(|pair| pair[0].2.end > pair[1].2.start)
        {
            return Err(invalid("overlapping GLM embedding tensor ranges"));
        }
        let file = self.files.open(&shard, header.file_len)?;
        for (i, row_bytes, range) in ranges {
            self.components[i] = Some(TensorRange {
                file: file.clone(),
                start: range.start,
                row_bytes,
                rows: ROWS,
            });
        }
        Ok(true)
    }

    pub(crate) fn finish(self) -> Option<Box<GlmStreamEmbed>> {
        self.finish_with_cache(default_cache_bytes())
    }

    pub(crate) fn finish_with_cache(self, cache_bytes: usize) -> Option<Box<GlmStreamEmbed>> {
        let [weight, scales, biases] = self.components;
        Some(GlmStreamEmbed::new(
            self.files,
            [weight?, scales?, biases?],
            cache_bytes,
        ))
    }
}

pub(crate) fn dense_bf16(
    shard: &PinnedShard, offset: u64, vocab: usize, hidden: usize, cache_bytes: usize,
) -> io::Result<Box<StreamEmbed>> {
    let mut files = FilePool::default();
    let file = files.open(shard, shard.identity.size as usize)?;
    let weight = TensorRange { file, start: offset as usize, row_bytes: hidden * 2, rows: vocab };
    Ok(StreamEmbed::new_general(files, EmbedEncoding::Dense { f16: false },
        vocab, hidden, weight, None, None, cache_bytes))
}

pub(crate) struct LoadedTextEmbed {
    pub(crate) table: Box<StreamEmbed>,
    pub(crate) bytes: StreamableTableBytes,
    pub(crate) matched_names: Vec<String>,
}

struct TextEmbedLayout {
    names: [String; 3],
    affine: Option<(usize, usize)>,
    vocab: usize,
    hidden: usize,
}

impl TextEmbedLayout {
    fn resolve(prefix: &str, vocab: usize, hidden: usize, tied: bool, quant: &Quantization) -> Option<Self> {
        if tied || vocab == 0 || hidden == 0 {
            return None;
        }
        let affine = match quant.resolve(prefix) {
            None => None,
            Some(QuantSpec { group_size, bits, mode: Mode::Affine })
                if matches!(bits, 4 | 6 | 8) && matches!(group_size, 32 | 64 | 128) =>
            {
                let (gs, b) = (group_size as usize, bits as usize);
                Some((hidden % gs == 0 && (hidden * b) % 32 == 0).then_some((gs, b))?)
            }
            Some(_) => return None,
        };
        Some(Self {
            names: [format!("{prefix}.weight"), format!("{prefix}.scales"), format!("{prefix}.biases")],
            affine, vocab, hidden,
        })
    }

    fn component(&self, i: usize, dtype: &str, shape: &[usize]) -> Option<(usize, bool)> {
        let (width, item_size, is_f16) = match (self.affine, i, dtype) {
            (Some((_, b)), 0, "U32") => (self.hidden * b / 32, 4, false),
            (None, 0, "BF16") => (self.hidden, 2, false),
            (None, 0, "F16") => (self.hidden, 2, true),
            (Some((gs, _)), 1 | 2, "BF16") => (self.hidden / gs, 2, false),
            (Some((gs, _)), 1 | 2, "F16") => (self.hidden / gs, 2, true),
            _ => return None,
        };
        (shape == [self.vocab, width]).then_some((width * item_size, is_f16))
    }

    fn parse_header(
        &self, shard: &PinnedShard, header: &Header, indices: &[usize],
        files: &mut FilePool, comps: &mut [Option<TensorRange>; 3], f16: &mut [Option<bool>; 3],
    ) -> io::Result<bool> {
        let mut ranges = Vec::with_capacity(indices.len());
        for &i in indices {
            let name = &self.names[i];
            let entry = Entry::deserialize(
                header.entries.get(name).ok_or_else(|| invalid(format!("missing indexed tensor {name}")))?,
            )?;
            let Some((row_bytes, is_f16)) = self.component(i, &entry.dtype, &entry.shape) else {
                return Ok(false);
            };
            let range = header.range(&entry, self.vocab * row_bytes)
                .map_err(|err| invalid(format!("{name}: {err}")))?;
            ranges.push((i, row_bytes, is_f16, range));
        }
        ranges.sort_unstable_by_key(|r| r.3.start);
        if ranges.windows(2).any(|p| p[0].3.end > p[1].3.start) {
            return Err(invalid("overlapping embedding tensor ranges"));
        }
        for (name, val) in &header.entries {
            if indices.iter().any(|&i| self.names[i] == *name) {
                continue;
            }
            let other = header.byte_range(&Entry::deserialize(val)?)?;
            if other.start < other.end
                && ranges.iter().any(|r| other.start < r.3.end && r.3.start < other.end)
            {
                return Err(invalid("embedding tensor overlaps another shard tensor"));
            }
        }
        let file = files.open(shard, header.file_len)?;
        for (i, row_bytes, is_f16, range) in ranges {
            f16[i] = Some(is_f16);
            comps[i] = Some(TensorRange { file: file.clone(), start: range.start, row_bytes, rows: self.vocab });
        }
        Ok(true)
    }

    fn finish(self, files: FilePool, comps: [Option<TensorRange>; 3], f16: [Option<bool>; 3], cache_bytes: usize) -> Option<LoadedTextEmbed> {
        let [weight, scales, biases] = comps;
        let (encoding, scales, biases, matched_names) = match self.affine {
            None => (EmbedEncoding::Dense { f16: f16[0]? }, None, None, vec![self.names[0].clone()]),
            Some((group_size, bits)) => {
                let f16_scales = f16[1]?;
                if f16[2]? != f16_scales {
                    return None;
                }
                (EmbedEncoding::Affine { group_size, bits, f16_scales }, Some(scales?), Some(biases?), self.names.to_vec())
            }
        };
        let table = StreamEmbed::new_general(files, encoding, self.vocab, self.hidden, weight?, scales, biases, cache_bytes);
        let bytes = StreamableTableBytes::same(table.table_bytes());
        Some(LoadedTextEmbed { table, bytes, matched_names })
    }
}

pub(crate) fn deepseek_embed_layout(
    manifest: &crate::deepseek41_loader::DeepSeek41Manifest,
) -> Option<(Quantization, u64)> {
    let tensors = manifest.tensors();
    let weight = tensors.get("embed.weight")?;
    let prefix = weight.name.strip_suffix(".weight")?;
    let quant = Quantization { defaults: manifest.quantization("embed"), ..Quantization::default() };
    let layout = TextEmbedLayout::resolve(prefix, manifest.config.vocab_size,
        manifest.config.geometry().ok()?.hidden_size as usize, false, &quant)?;
    let (mut bytes, mut scale_f16) = (0, false);
    for (i, suffix) in ["weight", "scales", "biases"].into_iter().enumerate() {
        let tensor = tensors.get(&format!("embed.{suffix}"));
        if i > 0 && layout.affine.is_none() {
            if tensor.is_some() { return None; }
            continue;
        }
        let tensor = tensor?;
        let (_, f16) = layout.component(i, &tensor.dtype, &tensor.shape)?;
        if tensor.name != layout.names[i] || (i == 2 && f16 != scale_f16) { return None; }
        scale_f16 = f16;
        bytes += tensor.bytes();
    }
    Some((quant, bytes))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn load_text_embed_indexed(
    prefix: &str, vocab: usize, hidden: usize, tied: bool, quant: &Quantization,
    shards: &[(PathBuf, Vec<String>)], cache_bytes: usize, open: impl Fn(&Path) -> io::Result<PinnedShard>,
) -> Result<Option<LoadedTextEmbed>, (PathBuf, io::Error)> {
    let Some(layout) = TextEmbedLayout::resolve(prefix, vocab, hidden, tied, quant) else {
        return Ok(None);
    };
    if layout.affine.is_none()
        && shards.iter().any(|(_, ns)| ns.iter().any(|n| n == &layout.names[1] || n == &layout.names[2]))
    {
        return Ok(None);
    }
    let want = if layout.affine.is_some() { 3 } else { 1 };
    let (mut files, mut comps, mut f16) = (FilePool::default(), [None, None, None], [None, None, None]);
    for (shard_path, names) in shards {
        let indices: Vec<usize> = (0..want).filter(|&i| names.iter().any(|n| n == &layout.names[i])).collect();
        if indices.is_empty() {
            continue;
        }
        let shard = open(shard_path).map_err(|err| (shard_path.clone(), err))?;
        let header = Header::read(&shard.file).map_err(|err| (shard_path.clone(), err))?;
        match layout.parse_header(&shard, &header, &indices, &mut files, &mut comps, &mut f16) {
            Ok(true) => {}
            Ok(false) => return Ok(None),
            Err(err) => return Err((shard_path.clone(), err)),
        }
    }
    Ok(layout.finish(files, comps, f16, cache_bytes))
}

pub(crate) fn load_text_embed_single(
    prefix: &str, vocab: usize, hidden: usize, tied: bool, quant: &Quantization,
    shard: &PinnedShard, cache_bytes: usize,
) -> io::Result<Option<LoadedTextEmbed>> {
    let Some(layout) = TextEmbedLayout::resolve(prefix, vocab, hidden, tied, quant) else {
        return Ok(None);
    };
    let header = Header::read(&shard.file)?;
    if layout.affine.is_none()
        && (header.entries.contains_key(&layout.names[1]) || header.entries.contains_key(&layout.names[2]))
    {
        return Ok(None);
    }
    let want = if layout.affine.is_some() { 3 } else { 1 };
    let indices: Vec<usize> = (0..want).filter(|&i| header.entries.contains_key(&layout.names[i])).collect();
    if indices.len() != want {
        return Ok(None);
    }
    let (mut files, mut comps, mut f16) = (FilePool::default(), [None, None, None], [None, None, None]);
    if !layout.parse_header(shard, &header, &indices, &mut files, &mut comps, &mut f16)? {
        return Ok(None);
    }
    Ok(layout.finish(files, comps, f16, cache_bytes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        fs::File,
        io::{Seek, SeekFrom, Write},
        mem::MaybeUninit,
        path::PathBuf,
        sync::atomic::{AtomicUsize, Ordering},
    };

    struct FileFixture(PathBuf);

    impl FileFixture {
        fn named(name: &str, component: usize, dtype: &str) -> Self {
            Self::build(name, component, dtype, false)
        }

        fn new(component: usize, dtype: &str, truncated: bool) -> Self {
            Self::build(NAMES[component], component, dtype, truncated)
        }

        fn build(name: &str, component: usize, dtype: &str, truncated: bool) -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let path = std::env::temp_dir().join(format!(
                "vesperforge-glm-embed-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed),
            ));
            let mut file = File::options()
                .write(true)
                .create_new(true)
                .open(&path)
                .unwrap();
            let (_, width, item_size) = LAYOUT[component];
            let row_bytes = width * item_size;
            let bytes = ROWS * row_bytes;
            let header = serde_json::to_vec(&serde_json::json!({
                (name): { "dtype": dtype, "shape": [ROWS, width], "data_offsets": [0, bytes] }
            }))
            .unwrap();
            file.write_all(&(header.len() as u64).to_le_bytes())
                .unwrap();
            file.write_all(&header).unwrap();
            let start = file.stream_position().unwrap();
            file.set_len(start + bytes as u64 - u64::from(truncated))
                .unwrap();
            if !truncated {
                file.write_all(&[0x80 + component as u8]).unwrap();
                file.seek(SeekFrom::Start(start + (ROWS - 1) as u64 * row_bytes as u64))
                    .unwrap();
                file.write_all(&[0xe0 + component as u8]).unwrap();
            }
            Self(path)
        }
    }

    impl Drop for FileFixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    #[test]
    fn streams_indexed_components_across_shards_with_hot_cache() {
        let mut loader = Loader::default();
        // The files outlive the table, since an unlink before any fingerprint fails reads.
        let files: Vec<_> =
            LAYOUT.iter().enumerate().map(|(i, (dtype, _, _))| FileFixture::new(i, dtype, false)).collect();
        for (i, file) in files.iter().enumerate() {
            assert!(loader.add(&[NAMES[i].into()], || PinnedShard::open(&file.0)).unwrap());
        }
        let table = loader.finish_with_cache(1 << 20).unwrap();
        assert!(!table.is_cache_allocated());
        assert_eq!(table.cache_allocated_bytes(), 0);
        let tokens = [0u32, (ROWS - 1) as u32, 0u32];
        let mut w = vec![MaybeUninit::uninit(); tokens.len() * 4096];
        let mut s = vec![MaybeUninit::uninit(); tokens.len() * 128];
        let mut b = vec![MaybeUninit::uninit(); tokens.len() * 128];
        table.lookup(&tokens, &mut w, Some(&mut s), Some(&mut b)).unwrap();
        assert!(table.is_cache_allocated());
        assert!(table.cache_allocated_bytes() > 0 && table.cache_allocated_bytes() <= (1 << 20));
        // SAFETY: lookup initialized every byte of w, s, and b.
        unsafe {
            assert_eq!(w[0].assume_init(), 0x80);
            assert_eq!(w[4096].assume_init(), 0xe0);
            assert_eq!(w[2 * 4096].assume_init(), 0x80);
            assert_eq!(s[0].assume_init(), 0x81);
            assert_eq!(s[128].assume_init(), 0xe1);
            assert_eq!(b[0].assume_init(), 0x82);
            assert_eq!(b[128].assume_init(), 0xe2);
        }
        let first = table.stats();
        assert!(first.nocache_pread_calls > 0);
        // Repeat lookup hits the hot cache without a read.
        table.lookup(&tokens, &mut w, Some(&mut s), Some(&mut b)).unwrap();
        let second = table.stats();
        assert_eq!(second.nocache_pread_calls, first.nocache_pread_calls);
        assert!(second.cache_hits >= first.cache_hits + 3);
    }

    #[test]
    fn overwriting_any_component_fails_hot_and_cold_tokens() {
        for (component, (_, width, item_size)) in LAYOUT.into_iter().enumerate() {
            for token in [0u32, 5] {
                let files: Vec<_> = LAYOUT
                    .iter()
                    .enumerate()
                    .map(|(i, (dtype, _, _))| FileFixture::new(i, dtype, false))
                    .collect();
                let mut loader = Loader::default();
                for (file, name) in files.iter().zip(NAMES) {
                    assert!(loader.add(&[name.into()], || PinnedShard::open(&file.0)).unwrap());
                }
                let table = loader.finish_with_cache(1 << 20).unwrap();
                let mut w = vec![MaybeUninit::uninit(); 4096];
                let mut s = vec![MaybeUninit::uninit(); 128];
                let mut b = vec![MaybeUninit::uninit(); 128];
                table.lookup(&[0], &mut w, Some(&mut s), Some(&mut b)).unwrap();
                let before = table.stats();

                let mut file = File::options().write(true).open(&files[component].0).unwrap();
                file.seek(SeekFrom::End(-((width * item_size) as i64))).unwrap();
                file.write_all(&[0x33]).unwrap();
                let err = table.lookup(&[token], &mut w, Some(&mut s), Some(&mut b)).unwrap_err();
                assert_eq!(err.kind(), io::ErrorKind::InvalidData, "component {component} token {token}");
                assert_eq!(table.stats(), before);
                assert!(table.guard().verify_all().is_err());
            }
        }
    }

    #[test]
    fn mlx_vlm_table_streams_under_its_stored_names_and_mixed_prefixes_fail() {
        let files: Vec<_> = LAYOUT
            .iter()
            .enumerate()
            .map(|(i, (dtype, _, _))| FileFixture::named(VLM_NAMES[i], i, dtype))
            .collect();
        let shards: Vec<_> = files
            .iter()
            .enumerate()
            .map(|(i, f)| (f.0.clone(), vec![VLM_NAMES[i].to_owned()]))
            .collect();
        // The 8-bit entry resolves under the stored prefix, not the canonical one.
        let mut quant = Quantization { defaults: Some(QuantSpec::affine(64, 4)), ..Quantization::default() };
        assert!(load_indexed(&quant, &shards, PinnedShard::open).unwrap().is_none());
        quant.overrides.insert(VLM_PREFIX.into(), Some(QuantSpec::affine(64, 8)));
        let (table, bytes) = load_indexed(&quant, &shards, PinnedShard::open).unwrap().unwrap();
        assert_eq!(bytes.disk, (ROWS * (4096 + 128 + 128)) as u64);
        assert_eq!(bytes, StreamableTableBytes::same(table.table_bytes()));
        let canonical = FileFixture::new(1, "BF16", false);
        let mut mixed = shards.clone();
        mixed[1] = (canonical.0.clone(), vec![NAMES[1].to_owned()]);
        assert!(load_indexed(&quant, &mixed, PinnedShard::open).is_err());
    }

    #[test]
    fn incompatible_or_incomplete_layout_falls_back_and_bad_ranges_fail() {
        let mut loader = Loader::default();
        let f16 = FileFixture::new(1, "F16", false);
        assert!(!loader.add(&[NAMES[1].into()], || PinnedShard::open(&f16.0)).unwrap());
        let truncated = FileFixture::new(2, "BF16", true);
        assert!(loader.add(&[NAMES[2].into()], || PinnedShard::open(&truncated.0)).is_err());
        let valid = FileFixture::new(0, "U32", false);
        assert!(loader.add(&[NAMES[0].into()], || PinnedShard::open(&valid.0)).unwrap());
        assert!(loader.finish().is_none());
    }

    #[test]
    fn eligibility_and_tensor_matching_cover_glm_boundaries_and_errors() {
        use crate::quant_config::Mode;

        let q_affine64_q8 = Quantization {
            defaults: Some(QuantSpec::affine(64, 8)),
            ..Quantization::default()
        };
        let q_affine64_q4 = Quantization {
            defaults: Some(QuantSpec::affine(64, 4)),
            ..Quantization::default()
        };
        let q_mxfp8 = Quantization {
            defaults: Some(QuantSpec { group_size: 32, bits: 8, mode: Mode::Mxfp8 }),
            ..Quantization::default()
        };
        assert!(is_eligible_at(&q_affine64_q8, PREFIX));
        assert!(!is_eligible_at(&q_affine64_q4, PREFIX));
        assert!(!is_eligible_at(&q_mxfp8, PREFIX));

        for (name, expected) in [
            ("model.language_model.embed_tokens.weight", true),
            ("model.language_model.embed_tokens.scales", true),
            ("model.language_model.embed_tokens.biases", true),
            ("model.language_model.embed_tokens_extra.weight", false),
            ("model.language_model.embed_tokens.weight.extra", false),
            ("language_model.model.embed_tokens.weight", true),
            ("language_model.model.embed_tokens.scales", true),
            ("language_model.model.embed_tokens_extra.weight", false),
            ("lm_head.weight", false),
        ] {
            assert_eq!(is_tensor(name), expected, "name={name}");
        }

        let files: Vec<_> = LAYOUT
            .iter()
            .enumerate()
            .map(|(i, (dtype, _, _))| FileFixture::new(i, dtype, false))
            .collect();
        let shards: Vec<_> = files
            .iter()
            .enumerate()
            .map(|(i, f)| (f.0.clone(), vec![NAMES[i].to_owned()]))
            .collect();
        assert!(load_indexed(&q_affine64_q4, &shards, PinnedShard::open).unwrap().is_none());
        let (table, bytes) = load_indexed(&q_affine64_q8, &shards, PinnedShard::open).unwrap().unwrap();
        assert_eq!(bytes, StreamableTableBytes::same(table.table_bytes()));
        assert_eq!(bytes.disk, (ROWS * (4096 + 128 + 128)) as u64);
        // Incomplete (2 of 3 components) falls back cleanly.
        assert!(load_indexed(&q_affine64_q8, &shards[..2], PinnedShard::open).unwrap().is_none());
        // Truncated shard returns Err.
        let bad = FileFixture::new(2, "BF16", true);
        let bad_shards = vec![
            shards[0].clone(),
            shards[1].clone(),
            (bad.0.clone(), vec![NAMES[2].to_owned()]),
        ];
        assert!(load_indexed(&q_affine64_q8, &bad_shards, PinnedShard::open).is_err());
    }

    #[test]
    fn general_text_embed_loaders_cover_dense_affine_layouts_and_boundaries() {
        const PFX: &str = "language_model.model.embed_tokens";
        const VOCAB: usize = 32;
        const HIDDEN: usize = 128;

        struct StFile(PathBuf);
        impl Drop for StFile {
            fn drop(&mut self) { let _ = std::fs::remove_file(&self.0); }
        }
        fn write_st(tag: &str, tensors: &[(&str, &str, &[usize], &[u8])], truncate: u64, overlap: bool) -> StFile {
            static SEQ: AtomicUsize = AtomicUsize::new(0);
            let path = std::env::temp_dir().join(format!(
                "vf-gen-embed-{tag}-{}-{}", std::process::id(), SEQ.fetch_add(1, Ordering::Relaxed),
            ));
            let mut hdr = serde_json::Map::new();
            let mut cursor = 0usize;
            for (idx, &(name, dtype, shape, data)) in tensors.iter().enumerate() {
                let start = if overlap && idx == 1 { cursor.saturating_sub(4) } else { cursor };
                hdr.insert(name.into(), serde_json::json!({
                    "dtype": dtype, "shape": shape, "data_offsets": [start, start + data.len()]
                }));
                cursor = cursor.max(start + data.len());
            }
            let hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(hdr)).unwrap();
            let mut f = File::options().write(true).create_new(true).open(&path).unwrap();
            f.write_all(&(hdr_bytes.len() as u64).to_le_bytes()).unwrap();
            f.write_all(&hdr_bytes).unwrap();
            for &(_, _, _, data) in tensors {
                f.write_all(data).unwrap();
            }
            if truncate > 0 {
                let len = f.metadata().unwrap().len();
                f.set_len(len - truncate).unwrap();
            }
            StFile(path)
        }
        let make_rows = |rows: usize, row_bytes: usize, tag: u8| -> Vec<u8> {
            (0..rows * row_bytes).map(|i| tag.wrapping_add((i / row_bytes) as u8).wrapping_mul(7).wrapping_add((i % row_bytes) as u8)).collect()
        };

        // 1. Dense BF16 & F16 (single-shard + indexed), duplicate/single/shuffled/OOB, lm_head untouched.
        for (dtype, f16) in [("BF16", false), ("F16", true)] {
            let w_data = make_rows(VOCAB, HIDDEN * 2, if f16 { 0x40 } else { 0x10 });
            let lm_data = make_rows(VOCAB, HIDDEN * 2, 0x99);
            let f = write_st(dtype, &[
                (&format!("{PFX}.weight"), dtype, &[VOCAB, HIDDEN], &w_data),
                ("language_model.lm_head.weight", dtype, &[VOCAB, HIDDEN], &lm_data),
            ], 0, false);
            let quant = Quantization::default();
            // Tied embeddings must return Ok(None).
            assert!(load_text_embed_single(PFX, VOCAB, HIDDEN, true, &quant, &PinnedShard::open(&f.0).unwrap(), 1 << 20).unwrap().is_none());
            // Single-shard & indexed both load with exact matched_names (no lm_head).
            let single = load_text_embed_single(PFX, VOCAB, HIDDEN, false, &quant, &PinnedShard::open(&f.0).unwrap(), 1 << 20).unwrap().unwrap();
            assert_eq!(single.table.encoding(), EmbedEncoding::Dense { f16 });
            assert_eq!(single.matched_names, vec![format!("{PFX}.weight")]);
            assert_eq!(single.bytes.resident, w_data.len() as u64);
            let shards = vec![(f.0.clone(), vec![format!("{PFX}.weight"), "language_model.lm_head.weight".into()])];
            let indexed = load_text_embed_indexed(PFX, VOCAB, HIDDEN, false, &quant, &shards, 1 << 20, PinnedShard::open).unwrap().unwrap();
            for tokens in [&[5u32][..], &[31, 0, 15, 31, 0][..]] {
                let mut out = vec![MaybeUninit::uninit(); tokens.len() * HIDDEN * 2];
                indexed.table.lookup(tokens, &mut out, None, None).unwrap();
                for (pos, &tok) in tokens.iter().enumerate() {
                    let row = &w_data[tok as usize * HIDDEN * 2..(tok as usize + 1) * HIDDEN * 2];
                    let got: Vec<u8> = out[pos * HIDDEN * 2..(pos + 1) * HIDDEN * 2].iter().map(|b| unsafe { b.assume_init() }).collect();
                    assert_eq!(got, row);
                }
            }
            // OOB token fails.
            let mut oob = vec![MaybeUninit::uninit(); HIDDEN * 2];
            assert_eq!(single.table.lookup(&[VOCAB as u32], &mut oob, None, None).unwrap_err().kind(), io::ErrorKind::InvalidInput);
        }

        // 2. Affine Q4 g64 (BF16 & F16 scales) and Affine Q8 g64.
        for (bits, scale_dtype, f16_scales) in [(4usize, "BF16", false), (4, "F16", true), (8, "BF16", false)] {
            let packed_cols = HIDDEN * bits / 32;
            let groups = HIDDEN / 64;
            let w_data = make_rows(VOCAB, packed_cols * 4, 0x21);
            let s_data = make_rows(VOCAB, groups * 2, 0x53);
            let b_data = make_rows(VOCAB, groups * 2, 0x75);
            let f = write_st(&format!("q{bits}-{scale_dtype}"), &[
                (&format!("{PFX}.weight"), "U32", &[VOCAB, packed_cols], &w_data),
                (&format!("{PFX}.scales"), scale_dtype, &[VOCAB, groups], &s_data),
                (&format!("{PFX}.biases"), scale_dtype, &[VOCAB, groups], &b_data),
            ], 0, false);
            let quant = Quantization { defaults: Some(QuantSpec::affine(64, bits as i32)), ..Quantization::default() };
            let loaded = load_text_embed_single(PFX, VOCAB, HIDDEN, false, &quant, &PinnedShard::open(&f.0).unwrap(), 1 << 20).unwrap().unwrap();
            assert_eq!(loaded.table.encoding(), EmbedEncoding::Affine { group_size: 64, bits, f16_scales });
            assert_eq!(loaded.matched_names.len(), 3);
            let toks = [VOCAB as u32 - 1, 2, 0, 2];
            let mut w = vec![MaybeUninit::uninit(); toks.len() * packed_cols * 4];
            let mut s = vec![MaybeUninit::uninit(); toks.len() * groups * 2];
            let mut b = vec![MaybeUninit::uninit(); toks.len() * groups * 2];
            loaded.table.lookup(&toks, &mut w, Some(&mut s), Some(&mut b)).unwrap();
            for (pos, &tok) in toks.iter().enumerate() {
                let got_w: Vec<u8> = w[pos * packed_cols * 4..(pos + 1) * packed_cols * 4].iter().map(|x| unsafe { x.assume_init() }).collect();
                let got_s: Vec<u8> = s[pos * groups * 2..(pos + 1) * groups * 2].iter().map(|x| unsafe { x.assume_init() }).collect();
                let got_b: Vec<u8> = b[pos * groups * 2..(pos + 1) * groups * 2].iter().map(|x| unsafe { x.assume_init() }).collect();
                assert_eq!(got_w, &w_data[tok as usize * packed_cols * 4..(tok as usize + 1) * packed_cols * 4]);
                assert_eq!(got_s, &s_data[tok as usize * groups * 2..(tok as usize + 1) * groups * 2]);
                assert_eq!(got_b, &b_data[tok as usize * groups * 2..(tok as usize + 1) * groups * 2]);
            }
            // Missing scales falls back to Ok(None).
            let miss = write_st("miss-scales", &[
                (&format!("{PFX}.weight"), "U32", &[VOCAB, packed_cols], &w_data),
                (&format!("{PFX}.biases"), scale_dtype, &[VOCAB, groups], &b_data),
            ], 0, false);
            assert!(load_text_embed_single(PFX, VOCAB, HIDDEN, false, &quant, &PinnedShard::open(&miss.0).unwrap(), 1 << 20).unwrap().is_none());
            // MXFP4 falls back to Ok(None).
            let q_mxfp4 = Quantization { defaults: Some(QuantSpec { group_size: 32, bits: 4, mode: Mode::Mxfp4 }), ..Quantization::default() };
            assert!(load_text_embed_single(PFX, VOCAB, HIDDEN, false, &q_mxfp4, &PinnedShard::open(&f.0).unwrap(), 1 << 20).unwrap().is_none());
        }

        // 3. Truncated and overlapping ranges return Err.
        let w_data = make_rows(VOCAB, HIDDEN * 2, 0x11);
        let trunc = write_st("trunc", &[(&format!("{PFX}.weight"), "BF16", &[VOCAB, HIDDEN], &w_data)], 1, false);
        assert!(load_text_embed_single(PFX, VOCAB, HIDDEN, false, &Quantization::default(), &PinnedShard::open(&trunc.0).unwrap(), 1 << 20).is_err());
        let q4 = Quantization { defaults: Some(QuantSpec::affine(64, 4)), ..Quantization::default() };
        let ov_w = make_rows(VOCAB, (HIDDEN * 4 / 32) * 4, 0x11);
        let ov_s = make_rows(VOCAB, (HIDDEN / 64) * 2, 0x22);
        let ov_b = make_rows(VOCAB, (HIDDEN / 64) * 2, 0x33);
        let ov = write_st("overlap", &[
            (&format!("{PFX}.weight"), "U32", &[VOCAB, HIDDEN * 4 / 32], &ov_w),
            (&format!("{PFX}.scales"), "BF16", &[VOCAB, HIDDEN / 64], &ov_s),
            (&format!("{PFX}.biases"), "BF16", &[VOCAB, HIDDEN / 64], &ov_b),
        ], 0, true);
        assert!(load_text_embed_single(PFX, VOCAB, HIDDEN, false, &q4, &PinnedShard::open(&ov.0).unwrap(), 1 << 20).is_err());

        // Cross-tensor alias overlap (e.g. lm_head.weight overlapping embed_tokens.weight) returns Err.
        let alias = write_st("alias-overlap", &[
            (&format!("{PFX}.weight"), "BF16", &[VOCAB, HIDDEN], &w_data),
            ("language_model.lm_head.weight", "BF16", &[VOCAB, HIDDEN], &w_data),
        ], 0, true);
        assert!(load_text_embed_single(PFX, VOCAB, HIDDEN, false, &Quantization::default(), &PinnedShard::open(&alias.0).unwrap(), 1 << 20).is_err());
    }
}
