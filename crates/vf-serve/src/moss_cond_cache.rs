//! Bounded LRU cache for MOSS prompt conditioning handles on the image worker thread.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

pub const DEFAULT_MAX_ENTRIES: usize = 4;
pub const DEFAULT_MAX_BYTES: usize = 64 * 1024 * 1024;

/// File metadata snapshot used to invalidate cached conditioning when assets change.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FileFingerprint {
    pub path: PathBuf,
    pub size: u64,
    pub mtime_ns: u128,
}

impl FileFingerprint {
    pub fn from_path(path: &Path) -> io::Result<Self> {
        let meta = fs::metadata(path)?;
        if !meta.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("Expected a regular file at {}", path.display()),
            ));
        }
        let modified = meta.modified()?;
        let mtime_ns = match modified.duration_since(UNIX_EPOCH) {
            Ok(duration) => duration.as_nanos(),
            Err(_) => 0,
        };
        Ok(Self {
            path: path.to_path_buf(),
            size: meta.len(),
            mtime_ns,
        })
    }
}

/// Exact cache key covering weight files, tokenizer, token IDs, guidance and precision.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct MossCondKey {
    pub encoder_path: PathBuf,
    pub encoder_size: u64,
    pub encoder_mtime_ns: u128,
    pub tokenizer_path: PathBuf,
    pub tokenizer_size: u64,
    pub tokenizer_mtime_ns: u128,
    pub pos_tokens: Vec<u32>,
    pub neg_tokens: Vec<u32>,
    pub guidance_bits: u32,
    pub precision_tag: u8,
}

impl MossCondKey {
    pub fn from_fingerprints(
        encoder: &FileFingerprint,
        tokenizer: &FileFingerprint,
        pos_tokens: Vec<u32>,
        neg_tokens: Vec<u32>,
        guidance: f32,
        precision_tag: u8,
    ) -> Self {
        let guidance_bits = if guidance == 0.0 {
            0.0_f32.to_bits()
        } else {
            guidance.to_bits()
        };
        Self {
            encoder_path: encoder.path.clone(),
            encoder_size: encoder.size,
            encoder_mtime_ns: encoder.mtime_ns,
            tokenizer_path: tokenizer.path.clone(),
            tokenizer_size: tokenizer.size,
            tokenizer_mtime_ns: tokenizer.mtime_ns,
            pos_tokens,
            neg_tokens,
            guidance_bits,
            precision_tag,
        }
    }

    pub fn from_paths(
        encoder_path: &Path,
        tokenizer_path: &Path,
        pos_tokens: Vec<u32>,
        neg_tokens: Vec<u32>,
        guidance: f32,
        precision_tag: u8,
    ) -> io::Result<Self> {
        let encoder = FileFingerprint::from_path(encoder_path)?;
        let tokenizer = FileFingerprint::from_path(tokenizer_path)?;
        Ok(Self::from_fingerprints(
            &encoder,
            &tokenizer,
            pos_tokens,
            neg_tokens,
            guidance,
            precision_tag,
        ))
    }
}

/// Telemetry snapshot for cache hit rate and resident memory.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MossCondCacheStats {
    pub entries: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub bytes_resident: usize,
}

struct CacheEntry<V> {
    key: MossCondKey,
    value: V,
    approx_bytes: usize,
}

/// Bounded LRU cache keyed by `MossCondKey` and capped by entry count and resident bytes.
pub struct MossCondCache<V> {
    entries: Vec<CacheEntry<V>>,
    max_entries: usize,
    max_bytes: usize,
    bytes_resident: usize,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl<V> Default for MossCondCache<V> {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_ENTRIES, DEFAULT_MAX_BYTES)
    }
}

impl<V> MossCondCache<V> {
    pub fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            entries: Vec::with_capacity(max_entries.min(16)),
            max_entries,
            max_bytes,
            bytes_resident: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    pub fn max_entries(&self) -> usize {
        self.max_entries
    }

    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn hits(&self) -> u64 {
        self.hits
    }

    pub fn misses(&self) -> u64 {
        self.misses
    }

    pub fn evictions(&self) -> u64 {
        self.evictions
    }

    pub fn bytes_resident(&self) -> usize {
        self.bytes_resident
    }

    pub fn stats(&self) -> MossCondCacheStats {
        MossCondCacheStats {
            entries: self.entries.len(),
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            bytes_resident: self.bytes_resident,
        }
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.bytes_resident = 0;
    }

    /// Evict oldest LRU entries until `bytes_resident <= target_bytes`.
    pub fn trim_to_bytes(&mut self, target_bytes: usize) -> usize {
        let mut freed = 0usize;
        while self.bytes_resident > target_bytes && !self.entries.is_empty() {
            let removed = self.entries.remove(0);
            self.bytes_resident = self.bytes_resident.saturating_sub(removed.approx_bytes);
            freed = freed.saturating_add(removed.approx_bytes);
            self.evictions += 1;
        }
        freed
    }

    /// Update the maximum byte cap and evict LRU entries exceeding it.
    pub fn set_max_bytes_and_trim(&mut self, max_bytes: usize) -> usize {
        self.max_bytes = max_bytes;
        self.trim_to_bytes(max_bytes)
    }

    pub fn insert(&mut self, key: MossCondKey, value: V, approx_bytes: usize) -> bool {
        if let Some(pos) = self.entries.iter().position(|entry| entry.key == key) {
            let old = self.entries.remove(pos);
            self.bytes_resident = self.bytes_resident.saturating_sub(old.approx_bytes);
        }
        if self.max_entries == 0 || approx_bytes > self.max_bytes {
            return false;
        }
        while !self.entries.is_empty()
            && (self.entries.len() >= self.max_entries
                || self.bytes_resident.saturating_add(approx_bytes) > self.max_bytes)
        {
            let removed = self.entries.remove(0);
            self.bytes_resident = self.bytes_resident.saturating_sub(removed.approx_bytes);
            self.evictions += 1;
        }
        self.entries.push(CacheEntry {
            key,
            value,
            approx_bytes,
        });
        self.bytes_resident += approx_bytes;
        true
    }

    pub fn get(&mut self, key: &MossCondKey) -> Option<V>
    where
        V: Clone,
    {
        if let Some(pos) = self.entries.iter().position(|entry| &entry.key == key) {
            self.entries[pos..].rotate_left(1);
            self.hits += 1;
            return self.entries.last().map(|entry| entry.value.clone());
        }
        self.misses += 1;
        None
    }

    pub fn get_or_try_insert_with<E, F>(&mut self, key: MossCondKey, encode: F) -> Result<V, E>
    where
        V: Clone,
        F: FnOnce() -> Result<(V, usize), E>,
    {
        if let Some(value) = self.get(&key) {
            return Ok(value);
        }
        let (value, approx_bytes) = encode()?;
        self.insert(key, value.clone(), approx_bytes);
        Ok(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::OpenOptions;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::time::Duration;

    static NEXT_ID: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let root = std::env::temp_dir();
            loop {
                let id = NEXT_ID.fetch_add(1, Relaxed);
                let path = root.join(format!(
                    "vf-moss-cache-{tag}-{}-{id}",
                    std::process::id()
                ));
                match fs::create_dir(&path) {
                    Ok(()) => return Self(path),
                    Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
                    Err(err) => panic!("failed to create temp dir: {err}"),
                }
            }
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct MockCond {
        id: usize,
    }

    fn make_key(
        enc: &Path,
        tok: &Path,
        pos: &[u32],
        neg: &[u32],
        guidance: f32,
        precision: u8,
    ) -> MossCondKey {
        MossCondKey::from_paths(enc, tok, pos.to_vec(), neg.to_vec(), guidance, precision).unwrap()
    }

    #[test]
    fn reuses_four_consecutive_identical_jobs_with_single_encode() {
        let tmp = TempDir::new("reuse");
        let enc = tmp.path().join("encoder.safetensors");
        let tok = tmp.path().join("tokenizer.json");
        fs::write(&enc, b"encoder-v1").unwrap();
        fs::write(&tok, b"{}").unwrap();

        let mut cache: MossCondCache<Arc<MockCond>> = MossCondCache::default();
        assert_eq!(cache.max_entries(), 4);
        assert_eq!(cache.max_bytes(), 64 * 1024 * 1024);

        let mut encode_calls = 0usize;
        let mut results = Vec::new();
        for _ in 0..4 {
            let key = make_key(&enc, &tok, &[10, 20, 30], &[1], 3.0, 0);
            let value = cache
                .get_or_try_insert_with(key, || -> Result<(Arc<MockCond>, usize), &'static str> {
                    encode_calls += 1;
                    Ok((Arc::new(MockCond { id: encode_calls }), 4 * 1024 * 1024))
                })
                .unwrap();
            results.push(value);
        }

        assert_eq!(encode_calls, 1);
        assert_eq!(cache.hits(), 3);
        assert_eq!(cache.misses(), 1);
        assert_eq!(cache.evictions(), 0);
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.bytes_resident(), 4 * 1024 * 1024);
        assert!(results.iter().all(|item| Arc::ptr_eq(item, &results[0])));
    }

    #[test]
    fn invalidates_on_file_size_mtime_and_sampling_params() {
        let tmp = TempDir::new("invalidate");
        let enc = tmp.path().join("encoder.safetensors");
        let tok = tmp.path().join("tokenizer.json");
        fs::write(&enc, b"encoder-1").unwrap();
        fs::write(&tok, b"tok-1").unwrap();

        let mut cache: MossCondCache<usize> = MossCondCache::default();
        let mut calls = 0usize;
        let mut fetch = |k: MossCondKey| -> usize {
            cache
                .get_or_try_insert_with(k, || -> Result<(usize, usize), ()> {
                    calls += 1;
                    Ok((calls, 1024))
                })
                .unwrap()
        };

        let k0 = make_key(&enc, &tok, &[1, 2], &[0], 3.0, 0);
        assert_eq!(fetch(k0), 1);

        // Changing encoder file length triggers a miss.
        fs::write(&enc, b"encoder-1-longer").unwrap();
        let k_size = make_key(&enc, &tok, &[1, 2], &[0], 3.0, 0);
        assert_eq!(fetch(k_size.clone()), 2);

        // Updating encoder mtime with identical length also triggers a miss.
        let new_time = UNIX_EPOCH + Duration::from_secs(1_700_000_999);
        OpenOptions::new()
            .write(true)
            .open(&enc)
            .unwrap()
            .set_modified(new_time)
            .unwrap();
        let k_mtime = make_key(&enc, &tok, &[1, 2], &[0], 3.0, 0);
        assert_ne!(k_size.encoder_mtime_ns, k_mtime.encoder_mtime_ns);
        assert_eq!(fetch(k_mtime), 3);

        // Changing guidance, negative tokens, or precision tag triggers a miss.
        assert_eq!(fetch(make_key(&enc, &tok, &[1, 2], &[0], 4.5, 0)), 4);
        assert_eq!(fetch(make_key(&enc, &tok, &[1, 2], &[9], 4.5, 0)), 5);
        assert_eq!(fetch(make_key(&enc, &tok, &[1, 2], &[9], 4.5, 1)), 6);
        assert_eq!(calls, 6);
    }

    #[test]
    fn evicts_lru_by_entry_count_and_byte_budget() {
        let tmp = TempDir::new("evict");
        let enc = tmp.path().join("encoder.safetensors");
        let tok = tmp.path().join("tokenizer.json");
        fs::write(&enc, b"enc").unwrap();
        fs::write(&tok, b"tok").unwrap();

        let mut cache: MossCondCache<u32> = MossCondCache::new(4, 100);
        for idx in 1..=4u32 {
            let k = make_key(&enc, &tok, &[idx], &[], 3.0, 0);
            assert!(cache.insert(k, idx, 20));
        }
        assert_eq!(cache.len(), 4);
        assert_eq!(cache.bytes_resident(), 80);

        // Promote key 1 to MRU so key 2 becomes LRU.
        let k1 = make_key(&enc, &tok, &[1], &[], 3.0, 0);
        assert_eq!(cache.get(&k1), Some(1));

        // Fifth entry evicts key 2, keeping key 1 resident.
        let k5 = make_key(&enc, &tok, &[5], &[], 3.0, 0);
        assert!(cache.insert(k5, 5, 20));
        assert_eq!(cache.evictions(), 1);
        assert_eq!(cache.len(), 4);
        assert_eq!(cache.bytes_resident(), 80);
        let k2 = make_key(&enc, &tok, &[2], &[], 3.0, 0);
        assert_eq!(cache.get(&k2), None);
        assert_eq!(cache.get(&k1), Some(1));

        // Large entry fitting max_bytes evicts enough LRU items to satisfy byte cap.
        let k6 = make_key(&enc, &tok, &[6], &[], 3.0, 0);
        assert!(cache.insert(k6, 6, 70));
        assert!(cache.bytes_resident() <= 100);
        assert_eq!(cache.bytes_resident(), 90);
        assert_eq!(cache.len(), 2);

        // Oversized entry exceeding max_bytes passes through without caching or evicting.
        let before = cache.stats();
        let k_big = make_key(&enc, &tok, &[7], &[], 3.0, 0);
        let out = cache
            .get_or_try_insert_with(k_big.clone(), || -> Result<(u32, usize), ()> {
                Ok((77, 101))
            })
            .unwrap();
        assert_eq!(out, 77);
        assert_eq!(cache.len(), before.entries);
        assert_eq!(cache.bytes_resident(), before.bytes_resident);
        assert_eq!(cache.evictions(), before.evictions);
        assert_eq!(cache.get(&k_big), None);
    }

    #[test]
    fn failed_encode_leaves_existing_entries_intact() {
        let tmp = TempDir::new("error");
        let enc = tmp.path().join("encoder.safetensors");
        let tok = tmp.path().join("tokenizer.json");
        fs::write(&enc, b"enc").unwrap();
        fs::write(&tok, b"tok").unwrap();

        let mut cache: MossCondCache<u32> = MossCondCache::new(2, 1024);
        let k1 = make_key(&enc, &tok, &[1], &[], 3.0, 0);
        assert!(cache.insert(k1.clone(), 11, 256));

        let k2 = make_key(&enc, &tok, &[2], &[], 3.0, 0);
        let err = cache
            .get_or_try_insert_with(k2.clone(), || -> Result<(u32, usize), &'static str> {
                Err("encode failed")
            })
            .unwrap_err();
        assert_eq!(err, "encode failed");
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.bytes_resident(), 256);
        assert_eq!(cache.evictions(), 0);
        assert_eq!(cache.get(&k1), Some(11));
        assert_eq!(cache.get(&k2), None);
    }
}
