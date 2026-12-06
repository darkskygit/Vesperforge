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
            sink(SnapshotRecord::Block { end: stop, bytes: &block_bytes(stop) })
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
    let blocks = restored.blocks();
    assert_eq!(blocks.len(), 3);
    for (index, block) in blocks.iter().enumerate() {
        assert_eq!(*block, block_bytes((index + 1) * SNAPSHOT_BLOCK));
    }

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
                sink(SnapshotRecord::Block { end: stop as usize, bytes: &big_block(stop as usize) })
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
                sink(SnapshotRecord::Block { end: stop as usize, bytes: &big_block(stop as usize) })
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
    assert_eq!(restored.blocks().len(), 4);
    for (idx, block) in restored.blocks().iter().enumerate() {
        assert_eq!(*block, big_block((idx + 1) * SNAPSHOT_BLOCK));
    }
}
