//! Session snapshot records survive a store restart and are found by token prefix.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use vesperforge::context_store::ContextStore;
use vesperforge::session_cache::{CacheScope, Domain, SessionCache};
use vesperforge::text::{SNAPSHOT_BLOCK, SnapshotRecord};

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let seq = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("session-cache-test-{}-{seq}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn tokens(seed: u32, count: usize) -> Vec<u32> {
    (0..count as u32).map(|i| i.wrapping_mul(2_654_435_761).wrapping_add(seed) % 248_000).collect()
}

fn block_bytes(end: usize) -> Vec<u8> {
    (0..20_000).map(|i| (i as usize * 31 + end) as u8).collect()
}

fn anchor_bytes(end: usize) -> Vec<u8> {
    (0..50_000).map(|i| (i as usize * 7 + end / SNAPSHOT_BLOCK) as u8).collect()
}

/// Store the snapshot at `end` and return the block ends the store asked for.
fn store(scope: &CacheScope, domain: &Domain, tokens: &[u32], end: usize) -> (bool, Vec<u64>) {
    let mut asked = Vec::new();
    let tip = scope.store(domain, tokens, end, |ends, sink| {
        asked = ends.to_vec();
        ends.iter().all(|&stop| {
            let stop = stop as usize;
            sink(SnapshotRecord::Block { end: stop, bytes: &block_bytes(stop), cells: 0 })
        }) && sink(SnapshotRecord::Anchor { end, bytes: &anchor_bytes(end) })
    });
    (tip.is_some(), asked)
}

fn reopen(cache: Arc<SessionCache>, dir: &Path) -> Arc<SessionCache> {
    Arc::into_inner(cache).unwrap().finish().unwrap();
    Arc::new(SessionCache::open(dir).unwrap())
}

#[test]
fn snapshots_persist_across_restart_and_match_by_prefix() {
    let dir = TempDir::new();
    let domain = Domain::new([7; 32], b"plan".to_vec());
    let prompt = tokens(1, 1000);

    let cache = Arc::new(SessionCache::open(dir.path()).unwrap());
    let (stored, asked) = store(&CacheScope::durable(cache.clone()), &domain, &prompt, 768);
    assert!(stored);
    assert_eq!(asked, [256, 512, 768]);
    let cache = reopen(cache, dir.path());
    let scope = CacheScope::durable(cache.clone());

    // A longer prompt with the same prefix restores the deepest stored boundary.
    let mut longer = prompt[..900].to_vec();
    longer.extend(tokens(2, 500));
    let restored = scope.find(&domain, &longer, &[256, 512, 768, 1024, 1280]).unwrap();
    assert_eq!(restored.end, 768);
    assert_eq!(restored.anchor(), anchor_bytes(768));
    assert_eq!(restored.block_count(), 3);
    for index in 0..restored.block_count() {
        let block = restored.read_block(index).unwrap();
        assert_eq!((*block).as_ref(), block_bytes((index + 1) * SNAPSHOT_BLOCK));
    }
    drop(restored);

    // Another identity, a changed prefix token or a boundary without an anchor misses.
    assert!(scope.find(&Domain::new([7; 32], b"other".to_vec()), &longer, &[768]).is_none());
    assert!(scope.find(&Domain::new([8; 32], b"plan".to_vec()), &longer, &[768]).is_none());
    let mut changed = longer.clone();
    changed[300] ^= 1;
    assert!(scope.find(&domain, &changed, &[256, 512, 768]).is_none());
    assert!(scope.find(&domain, &longer, &[512]).is_none());

    // A deeper snapshot of the same prefix writes only its new block.
    let (stored, asked) = store(&scope, &domain, &longer, 1280);
    assert!(stored);
    assert_eq!(asked, [1024, 1280]);
    drop(scope);
    let cache = reopen(cache, dir.path());
    let scope = CacheScope::durable(cache.clone());
    assert_eq!(scope.find(&domain, &longer, &[768, 1024, 1280]).unwrap().end, 1280);
    assert_eq!(scope.find(&domain, &prompt, &[256, 512, 768]).unwrap().end, 768);
    drop(scope);

    // Without its segments the store reports a miss, so the caller prefills from zero.
    Arc::into_inner(cache).unwrap().finish().unwrap();
    for entry in std::fs::read_dir(dir.path()).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|ext| ext == "seg") {
            std::fs::remove_file(path).unwrap();
        }
    }
    let cache = Arc::new(SessionCache::open(dir.path()).unwrap());
    assert!(CacheScope::durable(cache).find(&domain, &longer, &[768, 1280]).is_none());
}

#[test]
fn chunked_block_streaming_persists_snapshots_larger_than_ring_capacity() {
    let dir = TempDir::new();
    let domain = Domain::new([9; 32], b"chunked".to_vec());
    let prompt = tokens(3, 1200);
    // 128 KiB ring; each block is 48 KiB (4 x 48 KiB = 192 KiB > ring capacity).
    let raw = ContextStore::open(dir.path()).unwrap();
    let cache = Arc::new(SessionCache::with_ring_capacity(raw, 128 * 1024).unwrap());
    let scope = CacheScope::durable(cache.clone());
    let big_block = |end: usize| -> Vec<u8> { (0..48_000).map(|i| (i * 17 + end) as u8).collect() };
    let small_anchor = |end: usize| -> Vec<u8> { (0..12_000).map(|i| (i * 7 + end / SNAPSHOT_BLOCK) as u8).collect() };

    // Stream blocks chunk by chunk (256, 512, 768) before writing the final anchor at 1024.
    for at in [256, 512, 768] {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !scope.store_blocks(&domain, &prompt, at, |ends, sink| {
            ends.iter().all(|&stop| {
                sink(SnapshotRecord::Block { end: stop as usize, bytes: &big_block(stop as usize), cells: 0 })
            })
        }) {
            assert!(Instant::now() < deadline, "ring did not drain before block {at}");
            std::thread::sleep(Duration::from_millis(2));
        }
    }
    let deadline = Instant::now() + Duration::from_secs(5);
    let (tip, final_asked) = loop {
        let mut asked = Vec::new();
        let res = scope.store(&domain, &prompt, 1024, |ends, sink| {
            asked = ends.to_vec();
            ends.iter().all(|&stop| {
                sink(SnapshotRecord::Block { end: stop as usize, bytes: &big_block(stop as usize), cells: 0 })
            }) && sink(SnapshotRecord::Anchor { end: 1024, bytes: &small_anchor(1024) })
        });
        if res.is_some() {
            break (res, asked);
        }
        assert!(Instant::now() < deadline, "ring did not drain before final anchor");
        std::thread::sleep(Duration::from_millis(2));
    };
    assert!(tip.is_some());
    assert_eq!(final_asked, [1024], "only the final chunk's block should remain missing");
    drop(scope);
    let cache = reopen(cache, dir.path());
    let restored = CacheScope::durable(cache).find(&domain, &prompt, &[256, 512, 768, 1024]).unwrap();
    assert_eq!(restored.end, 1024);
    assert_eq!(restored.anchor(), small_anchor(1024));
    assert_eq!(restored.block_count(), 4);
    for idx in 0..restored.block_count() {
        let block = restored.read_block(idx).unwrap();
        assert_eq!((*block).as_ref(), big_block((idx + 1) * SNAPSHOT_BLOCK));
    }
}

fn write_safetensors_shard(path: &Path, tensors: &[(&str, &str, &[usize], &[u8])]) {
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    for &(name, dtype, shape, data) in tensors {
        header.insert(
            name.to_owned(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [offset, offset + data.len()],
            }),
        );
        offset += data.len();
    }
    let mut json = serde_json::Value::Object(header).to_string().into_bytes();
    while json.len() % 8 != 0 {
        json.push(b' ');
    }
    let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(&json);
    for &(_, _, _, data) in tensors {
        bytes.extend_from_slice(data);
    }
    std::fs::write(path, bytes).unwrap();
}

#[test]
fn source_weights_fingerprint_rejects_local_weight_edits_in_small_and_large_shards() {
    use vesperforge::session_cache::weights_fingerprint_in_cache;

    let ckpt = TempDir::new();
    let store_dir = TempDir::new();
    let digest_cache = TempDir::new();
    let fp = |path: &Path| weights_fingerprint_in_cache(path, Some(digest_cache.path())).unwrap();
    let mut small_bytes = vec![0x11u8; 256 * 1024];
    // Large shard > 8 MiB with an interior tensor starting away from sample boundaries.
    let mut pad_a = vec![0x22u8; 4 * 1024 * 1024 + 123];
    let mut interior = vec![0x33u8; 1024];
    let pad_b = vec![0x44u8; 5 * 1024 * 1024];

    let write_all = |small: &[u8], pad_a: &[u8], interior: &[u8]| {
        std::fs::write(
            ckpt.path().join("config.json"),
            serde_json::json!({"model_type": "synthetic"}).to_string(),
        )
        .unwrap();
        let small_path = ckpt.path().join("model-00001-of-00002.safetensors");
        let large_path = ckpt.path().join("model-00002-of-00002.safetensors");
        write_safetensors_shard(
            &small_path,
            &[("model.layers.0.weight", "U8", &[small.len()], small)],
        );
        write_safetensors_shard(
            &large_path,
            &[
                ("model.layers.1.pad_a", "U8", &[pad_a.len()], pad_a),
                ("model.layers.1.interior", "U8", &[interior.len()], interior),
                ("model.layers.1.pad_b", "U8", &[pad_b.len()], &pad_b),
            ],
        );
        std::fs::write(
            ckpt.path().join("model.safetensors.index.json"),
            serde_json::json!({
                "weight_map": {
                    "model.layers.0.weight": "model-00001-of-00002.safetensors",
                    "model.layers.1.pad_a": "model-00002-of-00002.safetensors",
                    "model.layers.1.interior": "model-00002-of-00002.safetensors",
                    "model.layers.1.pad_b": "model-00002-of-00002.safetensors",
                }
            })
            .to_string(),
        )
        .unwrap();
    };

    write_all(&small_bytes, &pad_a, &interior);
    let baseline = fp(ckpt.path());
    let domain = Domain::new(baseline, b"plan".to_vec());
    let prompt = tokens(5, 600);
    let cache = Arc::new(SessionCache::open(store_dir.path()).unwrap());
    assert!(store(&CacheScope::durable(cache.clone()), &domain, &prompt, 256).0);
    let cache = reopen(cache, store_dir.path());
    let scope = CacheScope::durable(cache.clone());
    assert!(scope.find(&domain, &prompt, &[256]).is_some());

    // Local 1-byte edit in small shard (<= 8 MiB) must invalidate the fingerprint and miss.
    small_bytes[131_077] ^= 0x01;
    write_all(&small_bytes, &pad_a, &interior);
    let small_edited = fp(ckpt.path());
    assert_ne!(small_edited, baseline);
    assert!(scope.find(&Domain::new(small_edited, b"plan".to_vec()), &prompt, &[256]).is_none());

    // Restore small shard, then flip bytes in the interior tensor of the > 8 MiB shard.
    small_bytes[131_077] ^= 0x01;
    interior[0] ^= 0x01;
    write_all(&small_bytes, &pad_a, &interior);
    let large_edited = fp(ckpt.path());
    assert_ne!(large_edited, baseline);
    assert!(scope.find(&Domain::new(large_edited, b"plan".to_vec()), &prompt, &[256]).is_none());

    // Same for pad_a start (ensures first byte changes are detected even in large shards).
    interior[0] ^= 0x01;
    pad_a[0] ^= 0x01;
    write_all(&small_bytes, &pad_a, &interior);
    assert_ne!(fp(ckpt.path()), baseline);
}

#[test]
fn effective_weight_precision_switch_rejects_cross_precision_kv_restore() {
    use vesperforge::quant_config::Quantization;
    use vesperforge::quant_convert::{Target, cached};
    use vesperforge::session_cache::{effective_weights_fingerprint, weights_fingerprint_in_cache};

    let ckpt = TempDir::new();
    let quant_cache = TempDir::new();
    let store_dir = TempDir::new();

    let (n, k) = (128usize, 128usize);
    let codes: Vec<u8> = (0..n * k).map(|i| ((i * 19 + 3) as u8) & 0x7e).collect();
    let scales: Vec<u8> = [0.01f32].iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(
        ckpt.path().join("config.json"),
        serde_json::json!({
            "model_type": "synthetic",
            "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]}
        })
        .to_string(),
    )
    .unwrap();
    write_safetensors_shard(
        &ckpt.path().join("model-00001-of-00001.safetensors"),
        &[
            ("model.layers.0.self_attn.q_proj.weight", "F8_E4M3", &[n, k], &codes),
            ("model.layers.0.self_attn.q_proj.weight_scale_inv", "F32", &[1, 1], &scales),
        ],
    );
    std::fs::write(
        ckpt.path().join("model.safetensors.index.json"),
        serde_json::json!({
            "weight_map": {
                "model.layers.0.self_attn.q_proj.weight": "model-00001-of-00001.safetensors",
                "model.layers.0.self_attn.q_proj.weight_scale_inv": "model-00001-of-00001.safetensors",
            }
        })
        .to_string(),
    )
    .unwrap();

    let raw_cfg: serde_json::Value =
        serde_json::from_slice(&std::fs::read(ckpt.path().join("config.json")).unwrap()).unwrap();
    let source_quant = Quantization::from_config(&raw_cfg).unwrap();
    let source_weights = weights_fingerprint_in_cache(ckpt.path(), Some(quant_cache.path())).unwrap();
    let accepts = |name: &str| name.starts_with("language_model.");
    let gib = 1u64 << 30;

    let domain_for_target = |target: Target| -> Domain {
        let converted = cached(ckpt.path(), &source_quant, &accepts, target, 64 * gib, quant_cache.path())
            .unwrap();
        let cfg: serde_json::Value =
            serde_json::from_slice(&std::fs::read(converted.join("config.json")).unwrap()).unwrap();
        let converted_quant = Quantization::from_config(&cfg).unwrap();
        let index: serde_json::Value = serde_json::from_slice(
            &std::fs::read(converted.join("model.safetensors.index.json")).unwrap(),
        )
        .unwrap();
        let names: Vec<String> = index["weight_map"]
            .as_object()
            .unwrap()
            .keys()
            .cloned()
            .collect();
        let layouts = converted_quant
            .packed_layouts(names.iter().map(String::as_str))
            .unwrap();
        let effective_target = index["metadata"]["conversion_target"].as_str();
        let effective = effective_weights_fingerprint(
            effective_target,
            source_quant.native_defaults(),
            &source_quant.source,
            &layouts,
        );
        Domain::with_effective_weights(source_weights, effective, b"plan".to_vec())
    };

    let bf16_domain = domain_for_target(Target::Bf16);
    let q8_domain = domain_for_target(Target::Q8);

    let prompt = tokens(11, 600);
    let cache = Arc::new(SessionCache::open(store_dir.path()).unwrap());
    assert!(store(&CacheScope::durable(cache.clone()), &bf16_domain, &prompt, 256).0);
    let cache = reopen(cache, store_dir.path());
    let scope = CacheScope::durable(cache.clone());

    assert!(scope.find(&bf16_domain, &prompt, &[256]).is_some());
    assert!(
        scope.find(&q8_domain, &prompt, &[256]).is_none(),
        "switching conversion precision on the same checkpoint must not restore stale KV snapshots"
    );
    drop(scope);
    Arc::into_inner(cache).unwrap().finish().unwrap();
}

#[test]
fn large_safetensors_interior_one_byte_edit_invalidates_fingerprint_and_quant_cache() {
    use std::io::{Seek, SeekFrom, Write};
    use vesperforge::quant_config::Quantization;
    use vesperforge::quant_convert::{Target, cached};
    use vesperforge::session_cache::weights_fingerprint_in_cache;

    let ckpt = TempDir::new();
    let store_dir = TempDir::new();
    let quant_cache = TempDir::new();
    let (rows, cols) = (256usize, 40_960usize);
    let codes = vec![0x38u8; rows * cols];
    let scales: Vec<u8> = vec![0.01f32; (rows / 128) * (cols / 128)]
        .into_iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    std::fs::write(
        ckpt.path().join("config.json"),
        serde_json::json!({
            "model_type": "synthetic",
            "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]}
        })
        .to_string(),
    )
    .unwrap();
    let shard_path = ckpt.path().join("model-00001-of-00001.safetensors");
    write_safetensors_shard(
        &shard_path,
        &[
            ("model.layers.0.self_attn.q_proj.weight", "F8_E4M3", &[rows, cols], &codes),
            (
                "model.layers.0.self_attn.q_proj.weight_scale_inv",
                "F32",
                &[rows / 128, cols / 128],
                &scales,
            ),
        ],
    );
    std::fs::write(
        ckpt.path().join("model.safetensors.index.json"),
        serde_json::json!({
            "weight_map": {
                "model.layers.0.self_attn.q_proj.weight": "model-00001-of-00001.safetensors",
                "model.layers.0.self_attn.q_proj.weight_scale_inv": "model-00001-of-00001.safetensors",
            }
        })
        .to_string(),
    )
    .unwrap();

    let raw_cfg: serde_json::Value =
        serde_json::from_slice(&std::fs::read(ckpt.path().join("config.json")).unwrap()).unwrap();
    let quant = Quantization::from_config(&raw_cfg).unwrap();
    let accepts = |name: &str| name.starts_with("language_model.");
    let gib = 1u64 << 30;

    let baseline_fp = weights_fingerprint_in_cache(ckpt.path(), Some(quant_cache.path())).unwrap();
    let baseline_conv =
        cached(ckpt.path(), &quant, &accepts, Target::Bf16, 64 * gib, quant_cache.path()).unwrap();

    let domain = Domain::new(baseline_fp, b"plan".to_vec());
    let prompt = tokens(13, 600);
    let cache = Arc::new(SessionCache::open(store_dir.path()).unwrap());
    assert!(store(&CacheScope::durable(cache.clone()), &domain, &prompt, 256).0);
    let cache = reopen(cache, store_dir.path());
    let scope = CacheScope::durable(cache.clone());
    assert!(scope.find(&domain, &prompt, &[256]).is_some());

    // Edit 1 byte near 5 MiB inside the 10 MiB tensor body (far from headers and shard edges).
    let raw = std::fs::read(&shard_path).unwrap();
    let header_len = u64::from_le_bytes(raw[..8].try_into().unwrap());
    let edit_offset = 8 + header_len + 5 * 1024 * 1024 + 37;
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&shard_path)
        .unwrap();
    file.seek(SeekFrom::Start(edit_offset)).unwrap();
    file.write_all(&[0x38 ^ 0x01]).unwrap();
    file.flush().unwrap();
    drop(file);

    let edited_fp = weights_fingerprint_in_cache(ckpt.path(), Some(quant_cache.path())).unwrap();
    assert_ne!(edited_fp, baseline_fp);
    assert!(scope.find(&Domain::new(edited_fp, b"plan".to_vec()), &prompt, &[256]).is_none());

    let edited_conv =
        cached(ckpt.path(), &quant, &accepts, Target::Bf16, 64 * gib, quant_cache.path()).unwrap();
    assert_ne!(edited_conv, baseline_conv);

    drop(scope);
    Arc::into_inner(cache).unwrap().finish().unwrap();
}

#[test]
fn large_gguf_interior_one_byte_edit_invalidates_weights_fingerprint() {
    use std::io::{Seek, SeekFrom, Write};
    use vesperforge::session_cache::weights_fingerprint_in_cache;

    let ckpt = TempDir::new();
    let store_dir = TempDir::new();
    let digest_cache = TempDir::new();
    let gguf_path = ckpt.path().join("synthetic.gguf");
    let mut bytes = vec![0x55u8; 10 * 1024 * 1024];
    bytes[..4].copy_from_slice(b"GGUF");
    std::fs::write(&gguf_path, &bytes).unwrap();

    let baseline = weights_fingerprint_in_cache(&gguf_path, Some(digest_cache.path())).unwrap();
    let domain = Domain::new(baseline, b"gguf".to_vec());
    let prompt = tokens(17, 600);
    let cache = Arc::new(SessionCache::open(store_dir.path()).unwrap());
    assert!(store(&CacheScope::durable(cache.clone()), &domain, &prompt, 256).0);
    let cache = reopen(cache, store_dir.path());
    let scope = CacheScope::durable(cache.clone());
    assert!(scope.find(&domain, &prompt, &[256]).is_some());

    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&gguf_path)
        .unwrap();
    file.seek(SeekFrom::Start(5 * 1024 * 1024 + 17)).unwrap();
    file.write_all(&[0x55 ^ 0x01]).unwrap();
    file.flush().unwrap();
    drop(file);

    let edited = weights_fingerprint_in_cache(&gguf_path, Some(digest_cache.path())).unwrap();
    assert_ne!(edited, baseline);
    assert!(scope.find(&Domain::new(edited, b"gguf".to_vec()), &prompt, &[256]).is_none());

    drop(scope);
    Arc::into_inner(cache).unwrap().finish().unwrap();
}

#[test]
fn mtime_rollback_after_interior_edit_still_invalidates_cached_fingerprint() {
    use std::io::{Seek, SeekFrom, Write};
    use std::os::unix::fs::MetadataExt;
    use vesperforge::session_cache::weights_fingerprint_in_cache;

    let ckpt = TempDir::new();
    let store_dir = TempDir::new();
    let digest_cache = TempDir::new();
    let data = vec![0x2au8; 10 * 1024 * 1024];
    std::fs::write(
        ckpt.path().join("config.json"),
        serde_json::json!({"model_type": "synthetic"}).to_string(),
    )
    .unwrap();
    let shard_path = ckpt.path().join("model.safetensors");
    write_safetensors_shard(
        &shard_path,
        &[("model.layers.0.weight", "U8", &[data.len()], &data)],
    );

    let baseline = weights_fingerprint_in_cache(ckpt.path(), Some(digest_cache.path())).unwrap();
    let domain = Domain::new(baseline, b"ctime".to_vec());
    let prompt = tokens(23, 600);
    let cache = Arc::new(SessionCache::open(store_dir.path()).unwrap());
    assert!(store(&CacheScope::durable(cache.clone()), &domain, &prompt, 256).0);
    let cache = reopen(cache, store_dir.path());
    let scope = CacheScope::durable(cache.clone());
    assert!(scope.find(&domain, &prompt, &[256]).is_some());

    let before = std::fs::metadata(&shard_path).unwrap();
    let old_mtime = before.modified().unwrap();
    let old_mtime_pair = (before.mtime(), before.mtime_nsec());
    let old_ctime_pair = (before.ctime(), before.ctime_nsec());

    let raw = std::fs::read(&shard_path).unwrap();
    let header_len = u64::from_le_bytes(raw[..8].try_into().unwrap());
    let edit_offset = 8 + header_len + 5 * 1024 * 1024 + 41;
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&shard_path)
        .unwrap();
    file.seek(SeekFrom::Start(edit_offset)).unwrap();
    file.write_all(&[0x2a ^ 0x01]).unwrap();
    file.flush().unwrap();
    file.set_modified(old_mtime).unwrap();
    drop(file);

    let after = std::fs::metadata(&shard_path).unwrap();
    assert_eq!((after.mtime(), after.mtime_nsec()), old_mtime_pair);
    assert_ne!((after.ctime(), after.ctime_nsec()), old_ctime_pair);

    let edited = weights_fingerprint_in_cache(ckpt.path(), Some(digest_cache.path())).unwrap();
    assert_ne!(edited, baseline);
    assert!(scope.find(&Domain::new(edited, b"ctime".to_vec()), &prompt, &[256]).is_none());

    drop(scope);
    Arc::into_inner(cache).unwrap().finish().unwrap();
}
