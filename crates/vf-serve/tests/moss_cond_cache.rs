//! Integration tests for bounded MOSS conditioning LRU cache.

use std::fs::{self, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, UNIX_EPOCH};

use vesperforge::moss::MossConditioning;
use vf_serve::moss_cond_cache::{
    DEFAULT_MAX_BYTES, DEFAULT_MAX_ENTRIES, FileFingerprint, MossCondCache, MossCondKey,
};

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let root = std::env::temp_dir();
        loop {
            let id = NEXT_ID.fetch_add(1, Relaxed);
            let path = root.join(format!(
                "vf-moss-cache-it-{tag}-{}-{id}",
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
struct MockConditioning {
    id: usize,
}

#[test]
fn four_identical_jobs_hit_cache_three_times() {
    let tmp = TempDir::new("reuse");
    let enc = tmp.path().join("qwen3.5_9b_bf16.safetensors");
    let tok = tmp.path().join("tokenizer.json");
    fs::write(&enc, b"weights-v1").unwrap();
    fs::write(&tok, b"{}").unwrap();

    let mut cache: MossCondCache<Arc<MockConditioning>> = MossCondCache::default();
    assert_eq!(cache.max_entries(), DEFAULT_MAX_ENTRIES);
    assert_eq!(cache.max_bytes(), DEFAULT_MAX_BYTES);

    let mut encode_calls = 0usize;
    let mut handles = Vec::new();
    for _ in 0..4 {
        let key =
            MossCondKey::from_paths(&enc, &tok, vec![1, 2, 3], vec![0], 3.0, 0).unwrap();
        let cond = cache
            .get_or_try_insert_with(
                key,
                || -> Result<(Arc<MockConditioning>, usize), &'static str> {
                    encode_calls += 1;
                    Ok((
                        Arc::new(MockConditioning { id: encode_calls }),
                        8 * 1024 * 1024,
                    ))
                },
            )
            .unwrap();
        handles.push(cond);
    }

    assert_eq!(encode_calls, 1);
    assert_eq!(cache.hits(), 3);
    assert_eq!(cache.misses(), 1);
    assert_eq!(cache.evictions(), 0);
    assert_eq!(cache.bytes_resident(), 8 * 1024 * 1024);
    assert!(handles.iter().all(|h| Arc::ptr_eq(h, &handles[0])));
}

#[test]
fn invalidates_on_weight_or_tokenizer_fingerprint_and_params() {
    let tmp = TempDir::new("invalidate");
    let enc = tmp.path().join("encoder.safetensors");
    let tok = tmp.path().join("tokenizer.json");
    fs::write(&enc, b"v1").unwrap();
    fs::write(&tok, b"t1").unwrap();

    let mut cache: MossCondCache<usize> = MossCondCache::default();
    let mut encode_calls = 0usize;
    let mut run = |key: MossCondKey| -> usize {
        cache
            .get_or_try_insert_with(key, || -> Result<(usize, usize), ()> {
                encode_calls += 1;
                Ok((encode_calls, 512))
            })
            .unwrap()
    };

    let enc_fp1 = FileFingerprint::from_path(&enc).unwrap();
    let tok_fp1 = FileFingerprint::from_path(&tok).unwrap();
    assert_eq!(
        run(MossCondKey::from_fingerprints(
            &enc_fp1,
            &tok_fp1,
            vec![7, 8],
            vec![1],
            3.0,
            0,
        )),
        1
    );

    fs::write(&enc, b"v1-extended").unwrap();
    assert_eq!(
        run(MossCondKey::from_paths(&enc, &tok, vec![7, 8], vec![1], 3.0, 0).unwrap()),
        2
    );

    let updated = UNIX_EPOCH + Duration::from_secs(1_700_123_456);
    OpenOptions::new()
        .write(true)
        .open(&tok)
        .unwrap()
        .set_modified(updated)
        .unwrap();
    assert_eq!(
        run(MossCondKey::from_paths(&enc, &tok, vec![7, 8], vec![1], 3.0, 0).unwrap()),
        3
    );

    assert_eq!(
        run(MossCondKey::from_paths(&enc, &tok, vec![7, 8], vec![1], 5.0, 0).unwrap()),
        4
    );
    assert_eq!(
        run(MossCondKey::from_paths(&enc, &tok, vec![7, 8], vec![2], 5.0, 0).unwrap()),
        5
    );
    assert_eq!(
        run(MossCondKey::from_paths(&enc, &tok, vec![7, 8], vec![2], 5.0, 2).unwrap()),
        6
    );
    assert_eq!(encode_calls, 6);
}

#[test]
fn enforces_lru_eviction_byte_cap_and_error_isolation() {
    let tmp = TempDir::new("lru");
    let enc = tmp.path().join("encoder.safetensors");
    let tok = tmp.path().join("tokenizer.json");
    fs::write(&enc, b"enc").unwrap();
    fs::write(&tok, b"tok").unwrap();

    let mut cache: MossCondCache<u32> = MossCondCache::new(4, 128);
    for i in 1..=4u32 {
        let key = MossCondKey::from_paths(&enc, &tok, vec![i], vec![], 3.0, 0).unwrap();
        assert!(cache.insert(key, i, 32));
    }
    assert_eq!(cache.bytes_resident(), 128);

    let k1 = MossCondKey::from_paths(&enc, &tok, vec![1], vec![], 3.0, 0).unwrap();
    assert_eq!(cache.get(&k1), Some(1));

    let k5 = MossCondKey::from_paths(&enc, &tok, vec![5], vec![], 3.0, 0).unwrap();
    assert!(cache.insert(k5, 5, 32));
    assert_eq!(cache.evictions(), 1);
    assert_eq!(cache.bytes_resident(), 128);

    let k2 = MossCondKey::from_paths(&enc, &tok, vec![2], vec![], 3.0, 0).unwrap();
    assert_eq!(cache.get(&k2), None);
    assert_eq!(cache.get(&k1), Some(1));

    let k_big = MossCondKey::from_paths(&enc, &tok, vec![99], vec![], 3.0, 0).unwrap();
    let passed = cache
        .get_or_try_insert_with(k_big.clone(), || -> Result<(u32, usize), ()> {
            Ok((99, 256))
        })
        .unwrap();
    assert_eq!(passed, 99);
    assert_eq!(cache.len(), 4);
    assert_eq!(cache.bytes_resident(), 128);
    assert_eq!(cache.get(&k_big), None);

    let k_err = MossCondKey::from_paths(&enc, &tok, vec![100], vec![], 3.0, 0).unwrap();
    assert!(
        cache
            .get_or_try_insert_with(k_err.clone(), || -> Result<(u32, usize), &'static str> {
                Err("oom")
            })
            .is_err()
    );
    assert_eq!(cache.len(), 4);
    assert_eq!(cache.bytes_resident(), 128);
    assert_eq!(cache.get(&k1), Some(1));
}

#[test]
fn caches_and_evicts_real_moss_conditioning_handles() {
    let tmp = TempDir::new("real-handle");
    let enc = tmp.path().join("qwen3.5_9b_bf16.safetensors");
    let tok = tmp.path().join("tokenizer.json");
    fs::write(&enc, b"enc").unwrap();
    fs::write(&tok, b"tok").unwrap();

    let mut cache: MossCondCache<Rc<MossConditioning>> = MossCondCache::new(2, 1024 * 1024);
    let pos_data = vec![0.25f32; 4 * 16];
    let neg_data = vec![-0.125f32; 4 * 16];
    let mut encode_calls = 0usize;

    let key_a = MossCondKey::from_paths(&enc, &tok, vec![10, 11], vec![0], 3.0, 0).unwrap();
    let first = cache
        .get_or_try_insert_with(key_a.clone(), || -> Result<(Rc<MossConditioning>, usize), String> {
            encode_calls += 1;
            let handle = MossConditioning::from_synthetic_f32(&pos_data, 4, 16, Some((&neg_data, 4, 16)))
                .map_err(|e| e.to_string())?;
            Ok((Rc::new(handle), 64 * 1024))
        })
        .unwrap();
    let second = cache
        .get_or_try_insert_with(key_a, || -> Result<(Rc<MossConditioning>, usize), String> {
            encode_calls += 1;
            unreachable!("second identical request must hit cache");
        })
        .unwrap();

    assert_eq!(encode_calls, 1);
    assert!(Rc::ptr_eq(&first, &second));
    assert_eq!(cache.hits(), 1);
    assert_eq!(cache.misses(), 1);

    for token in [20u32, 30u32] {
        let key = MossCondKey::from_paths(&enc, &tok, vec![token], vec![0], 3.0, 0).unwrap();
        let _ = cache
            .get_or_try_insert_with(key, || -> Result<(Rc<MossConditioning>, usize), String> {
                let handle = MossConditioning::from_synthetic_f32(&pos_data, 4, 16, None)
                    .map_err(|e| e.to_string())?;
                Ok((Rc::new(handle), 64 * 1024))
            })
            .unwrap();
    }
    assert_eq!(cache.len(), 2);
    assert_eq!(cache.evictions(), 1);
}
