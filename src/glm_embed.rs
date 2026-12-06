//! Checkpoint-backed F_NOCACHE streaming rows for the GLM token lookup.

use std::{fs::File, io, path::Path};

use serde::Deserialize;

use crate::{
    engram_stream::{
        DEFAULT_GLM_CACHE_MIB, FilePool, GlmStreamEmbed, TensorRange, cache_limit_bytes,
    },
    mapped_safetensors::{Entry, Header, invalid},
};

pub(crate) const PREFIX: &str = "model.language_model.embed_tokens";
pub(crate) const NAMES: [&str; 3] = [
    "model.language_model.embed_tokens.weight",
    "model.language_model.embed_tokens.scales",
    "model.language_model.embed_tokens.biases",
];

const ROWS: usize = 154_880;
const LAYOUT: [(&str, usize, usize); 3] = [("U32", 1024, 4), ("BF16", 64, 2), ("BF16", 64, 2)];

pub(crate) fn default_cache_bytes() -> usize {
    cache_limit_bytes(DEFAULT_GLM_CACHE_MIB)
}

pub(crate) struct Loader {
    files: FilePool,
    components: [Option<TensorRange>; 3],
}

impl Default for Loader {
    fn default() -> Self {
        Self {
            files: FilePool::default(),
            components: [None, None, None],
        }
    }
}

impl Loader {
    pub(crate) fn add(&mut self, path: &Path, names: &[String]) -> io::Result<bool> {
        let components = NAMES
            .iter()
            .enumerate()
            .filter(|(_, name)| names.iter().any(|candidate| candidate == **name));
        let components: Vec<_> = components.collect();
        if components.is_empty() {
            return Ok(true);
        }
        let mut file = File::open(path)?;
        let header = Header::read(&mut file)?;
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
        let file = self.files.open(file, header.file_len)?;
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
        io::{Seek, SeekFrom, Write},
        mem::MaybeUninit,
        path::PathBuf,
        sync::atomic::{AtomicUsize, Ordering},
    };

    struct FileFixture(PathBuf);

    impl FileFixture {
        fn new(component: usize, dtype: &str, truncated: bool) -> Self {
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
                (NAMES[component]): { "dtype": dtype, "shape": [ROWS, width], "data_offsets": [0, bytes] }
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
        for (i, (dtype, _, _)) in LAYOUT.iter().enumerate() {
            let file = FileFixture::new(i, dtype, false);
            assert!(loader.add(&file.0, &[NAMES[i].into()]).unwrap());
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
        // Repeat lookup hits the hot cache with zero syscalls.
        table.lookup(&tokens, &mut w, &mut s, &mut b).unwrap();
        let second = table.stats();
        assert_eq!(second.nocache_pread_calls, first.nocache_pread_calls);
        assert!(second.cache_hits >= first.cache_hits + 3);
    }

    #[test]
    fn incompatible_or_incomplete_layout_falls_back_and_bad_ranges_fail() {
        let mut loader = Loader::default();
        let f16 = FileFixture::new(1, "F16", false);
        assert!(!loader.add(&f16.0, &[NAMES[1].into()]).unwrap());
        let truncated = FileFixture::new(2, "BF16", true);
        assert!(loader.add(&truncated.0, &[NAMES[2].into()]).is_err());
        let valid = FileFixture::new(0, "U32", false);
        assert!(loader.add(&valid.0, &[NAMES[0].into()]).unwrap());
        assert!(loader.finish().is_none());
    }
}
