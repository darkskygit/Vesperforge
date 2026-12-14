//! Checkpoint-backed F_NOCACHE streaming rows for the GLM token lookup.

use std::{io, path::{Path, PathBuf}};

use serde::Deserialize;

use crate::{
    deepseek41_loader::PinnedShard,
    engram_stream::{
        DEFAULT_GLM_CACHE_MIB, FilePool, GlmStreamEmbed, StreamableTableBytes, TensorRange,
        cache_limit_bytes,
    },
    mapped_safetensors::{Entry, Header, invalid},
    quant_config::{QuantSpec, Quantization},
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
        table.lookup(&tokens, &mut w, &mut s, &mut b).unwrap();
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
        table.lookup(&tokens, &mut w, &mut s, &mut b).unwrap();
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
                table.lookup(&[0], &mut w, &mut s, &mut b).unwrap();
                let before = table.stats();

                let mut file = File::options().write(true).open(&files[component].0).unwrap();
                file.seek(SeekFrom::End(-((width * item_size) as i64))).unwrap();
                file.write_all(&[0x33]).unwrap();
                let err = table.lookup(&[token], &mut w, &mut s, &mut b).unwrap_err();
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
}
