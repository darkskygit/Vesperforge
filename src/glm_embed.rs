//! Checkpoint-backed packed rows for the GLM token lookup.

use std::{fs::File, io, path::Path, sync::Arc};

use serde::Deserialize;

use crate::mapped_safetensors::{Entry, Header, Mapping, Tensor, invalid};

pub(crate) const PREFIX: &str = "model.language_model.embed_tokens";
pub(crate) const NAMES: [&str; 3] = [
    "model.language_model.embed_tokens.weight",
    "model.language_model.embed_tokens.scales",
    "model.language_model.embed_tokens.biases",
];

const ROWS: usize = 154_880;
const LAYOUT: [(&str, usize, usize); 3] = [("U32", 1024, 4), ("BF16", 64, 2), ("BF16", 64, 2)];

pub(crate) fn mmap_enabled(mtp: bool) -> bool {
    if let Some(value) = std::env::var_os("VESPERFORGE_GLM_MMAP_EMBED") {
        return value != "0";
    }
    if !mtp {
        return true;
    }

    let mut bytes = 0_u64;
    let mut length = std::mem::size_of_val(&bytes);
    // SAFETY: hw.memsize writes at most length bytes into the provided u64.
    let status = unsafe {
        libc::sysctlbyname(
            c"hw.memsize".as_ptr(),
            (&mut bytes as *mut u64).cast(),
            &mut length,
            std::ptr::null_mut(),
            0,
        )
    };
    status != 0 || length != std::mem::size_of_val(&bytes) || bytes < 192 * (1 << 30)
}

pub(crate) struct Table([Tensor; 3]);

impl Table {
    pub(crate) fn pointers(&self) -> [*const u8; 3] {
        self.0.each_ref().map(Tensor::as_ptr)
    }
}

#[derive(Default)]
pub(crate) struct Loader([Option<Tensor>; 3]);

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
            if entry.dtype != dtype || entry.shape != [ROWS, width] {
                return Ok(false);
            }
            ranges.push((
                i,
                header
                    .range(&entry, ROWS * width * item_size)
                    .map_err(|err| invalid(format!("{name}: {err}")))?,
            ));
        }
        ranges.sort_unstable_by_key(|(_, range)| range.start);
        if ranges
            .windows(2)
            .any(|pair| pair[0].1.end > pair[1].1.start)
        {
            return Err(invalid("overlapping GLM embedding tensor ranges"));
        }
        let file = Arc::new(Mapping::open(&file, header.file_len)?);
        for (i, range) in ranges {
            self.0[i] = Some(Tensor {
                file: file.clone(),
                start: range.start,
            });
        }
        Ok(true)
    }

    pub(crate) fn finish(self) -> Option<Table> {
        let [weight, scales, biases] = self.0;
        Some(Table([weight?, scales?, biases?]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        io::{Seek, SeekFrom, Write},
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
            })).unwrap();
            file.write_all(&(header.len() as u64).to_le_bytes())
                .unwrap();
            file.write_all(&header).unwrap();
            let start = file.stream_position().unwrap();
            file.set_len(start + bytes as u64 - u64::from(truncated))
                .unwrap();
            if !truncated {
                file.write_all(&[0x80 + component as u8]).unwrap();
                file.seek(SeekFrom::Start(start + (bytes - row_bytes) as u64))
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
    fn maps_indexed_components_across_shards() {
        let mut loader = Loader::default();
        for (i, (dtype, _, _)) in LAYOUT.iter().enumerate() {
            let file = FileFixture::new(i, dtype, false);
            assert!(loader.add(&file.0, &[NAMES[i].into()]).unwrap());
        }
        let table = loader.finish().unwrap();
        for (i, base) in table.pointers().into_iter().enumerate() {
            let (_, width, size) = LAYOUT[i];
            // SAFETY: table owns the mapping and the fixture has ROWS elements.
            unsafe {
                assert_eq!(*base, 0x80 + i as u8);
                assert_eq!(*base.add((ROWS - 1) * width * size), 0xe0 + i as u8);
            }
        }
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
