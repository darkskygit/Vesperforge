use std::fs::{self, File, OpenOptions};
use std::io;
use std::num::NonZeroU64;
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use vesperforge::context_store::gc::Watermarks;
use vesperforge::context_store::residency::{
    ActiveContext, DeviceBufferCloner, Prefix, activate, select_prefix,
};
use vesperforge::context_store::ring::{CaptureTicket, Enqueue, WriteBehindRing};
use vesperforge::context_store::segment::{PAGE_BYTES, SEGMENT_BYTES};
use vesperforge::context_store::{
    AcquireRoute, BlockKey, BlockLease, CELL_BYTES, CellReadRequest, ContextStore,
    EphemeralColdPolicy, EphemeralStore, KeyDomain, PayloadKind, RecordId, ResidencyTier,
};
use vesperforge::moss_lora::Sha256;

const MIB: usize = 1024 * 1024;
static NEXT: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        let root = std::env::temp_dir();
        loop {
            let path = root.join(format!(
                "context-store-test-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Relaxed)
            ));
            match fs::create_dir(&path) {
                Ok(()) => return Self(path),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(error) => panic!("{error}"),
            }
        }
    }

    fn segments(&self) -> Vec<PathBuf> {
        let mut segments: Vec<_> = fs::read_dir(&self.0)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.extension().is_some_and(|extension| extension == "seg"))
            .collect();
        segments.sort();
        segments
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

fn record(tag: u8) -> RecordId {
    RecordId {
        key: BlockKey([tag; 32]),
        kind: PayloadKind::Anchor,
        end: 1_048_576 + u64::from(tag),
    }
}

fn enqueue(mut attempt: impl FnMut(&CaptureTicket) -> Enqueue) -> CaptureTicket {
    let ticket = CaptureTicket::default();
    loop {
        match attempt(&ticket) {
            Enqueue::Queued => return ticket,
            Enqueue::SkippedBusy => std::thread::yield_now(),
            error => panic!("unexpected enqueue result: {error:?}"),
        }
    }
}

fn capture(store: &ContextStore, records: &[(RecordId, &[u8])]) {
    let ring = WriteBehindRing::with_capacity(
        store.clone(),
        records
            .iter()
            .map(|(_, bytes)| bytes.len().next_multiple_of(PAGE_BYTES) as u64)
            .sum(),
    )
    .unwrap();
    let tickets: Vec<_> = records
        .iter()
        .map(|(id, bytes)| enqueue(|ticket| ring.try_enqueue(*id, bytes, ticket)))
        .collect();
    ring.finish().unwrap();
    assert!(tickets.iter().all(CaptureTicket::durable));
}

fn resident_pages(path: &Path, offset: u64, bytes: usize) -> usize {
    let file = File::open(path).unwrap();
    // SAFETY: mmap is only a probe, and no mapped byte is read or written.
    unsafe {
        let ptr = libc::mmap(
            std::ptr::null_mut(),
            bytes,
            libc::PROT_READ,
            libc::MAP_SHARED,
            file.as_raw_fd(),
            offset as libc::off_t,
        );
        assert_ne!(ptr, libc::MAP_FAILED);
        let mut pages = vec![0; bytes / PAGE_BYTES];
        let result = libc::mincore(ptr, bytes, pages.as_mut_ptr());
        let error = io::Error::last_os_error();
        assert_eq!(libc::munmap(ptr, bytes), 0);
        assert_eq!(result, 0, "{error}");
        pages.into_iter().filter(|value| value & 1 != 0).count()
    }
}

#[test]
fn nocache_64_mib_write_read_leaves_zero_ubc_pages() {
    let dir = TempDir::new();
    let store = ContextStore::open(&dir.0).unwrap();
    // Touch each page and give each one distinct contents.
    let mut input = vec![0x6b; 64 * MIB];
    for (index, page) in input.chunks_exact_mut(PAGE_BYTES).enumerate() {
        page[..8].copy_from_slice(&(index as u64).to_le_bytes());
    }
    let ring = WriteBehindRing::new(store.clone()).unwrap();
    assert_eq!(ring.capacity_bytes(), 512 * MIB as u64);
    let ticket = enqueue(|ticket| ring.try_enqueue(record(1), &input, ticket));
    ring.finish().unwrap();
    assert!(ticket.durable());
    let path = dir.segments().pop().unwrap();
    assert_eq!(fs::metadata(&path).unwrap().len(), SEGMENT_BYTES);
    let restored = store.restore(record(1).key).unwrap().unwrap();
    assert_eq!(restored.as_ref().as_ref(), input);
    // Include the written header, directory, payload and commit pages.
    let resident = resident_pages(&path, 0, input.len() + 3 * PAGE_BYTES);
    let io = store.io_counters();
    let gib_per_sec =
        |bytes: u64, nanos: u64| bytes as f64 * 1e9 / (1_u64 << 30) as f64 / nanos as f64;
    println!(
        "64 MiB | pwritev {:.3} GiB/s ({} B, {:.3} ms) | preadv {:.3} GiB/s ({} B, {:.3} ms) | mincore {resident} pages ({:.1} MiB)",
        gib_per_sec(io.written_bytes, io.write_nanos),
        io.written_bytes,
        io.write_nanos as f64 / 1e6,
        gib_per_sec(io.read_bytes, io.read_nanos),
        io.read_bytes,
        io.read_nanos as f64 / 1e6,
        (resident * PAGE_BYTES) as f64 / MIB as f64,
    );
    assert_eq!(resident, 0);

    // Positive control: one ordinary buffered read must be visible to mincore.
    File::open(&path)
        .unwrap()
        .read_exact_at(&mut [0; PAGE_BYTES], (2 * PAGE_BYTES) as u64)
        .unwrap();
    assert!(resident_pages(&path, (2 * PAGE_BYTES) as u64, PAGE_BYTES) > 0);
}

#[test]
fn recovery_preserves_previous_record_after_torn_commit_or_payload_bit_flip() {
    for torn_commit in [true, false] {
        let dir = TempDir::new();
        let store = ContextStore::open(&dir.0).unwrap();
        capture(&store, &[(record(1), b"first"), (record(2), b"second")]);
        drop(store);
        let path = dir.segments().pop().unwrap();
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        if torn_commit {
            file.set_len((6 * PAGE_BYTES + 8) as u64).unwrap();
        } else {
            file.write_all_at(&[b's' ^ 1], (5 * PAGE_BYTES) as u64)
                .unwrap();
        }
        file.sync_all().unwrap();
        drop(file);

        let store = ContextStore::open(&dir.0).unwrap();
        assert_eq!(
            store
                .restore(record(1).key)
                .unwrap()
                .unwrap()
                .as_ref()
                .as_ref(),
            b"first"
        );
        assert!(store.lease(record(2).key).is_none());
        assert_eq!(fs::metadata(&path).unwrap().len(), (4 * PAGE_BYTES) as u64);
        capture(&store, &[(record(2), b"rebuilt")]);
        assert_eq!(
            store
                .restore(record(2).key)
                .unwrap()
                .unwrap()
                .as_ref()
                .as_ref(),
            b"rebuilt"
        );
    }
}

#[test]
fn ephemeral_ciphertext_is_session_local_and_unlinked_at_disconnect() {
    let dir = TempDir::new();
    let store = ContextStore::open(&dir.0).unwrap();
    let left = store.ephemeral(EphemeralColdPolicy::Encrypted).unwrap();
    let right = store.ephemeral(EphemeralColdPolicy::Encrypted).unwrap();
    let memory_only = store.ephemeral(EphemeralColdPolicy::MemoryOnly).unwrap();
    let ring = WriteBehindRing::with_capacity(store.clone(), (4 * PAGE_BYTES) as u64).unwrap();
    let marker = b"context payload marker 753c09f72240bcf0";
    let id = record(7);
    let ticket = enqueue(|ticket| ring.try_enqueue_ephemeral(&left, id, marker, ticket));
    assert!(matches!(
        ring.try_enqueue_ephemeral(&memory_only, id, marker, &CaptureTicket::default()),
        Enqueue::SkippedMemoryOnly
    ));
    ring.finish().unwrap();
    assert!(ticket.durable());
    assert!(store.restore(id.key).unwrap().is_none());
    assert!(right.restore(id.key).unwrap().is_none());
    assert_eq!(
        left.restore(id.key).unwrap().unwrap().as_ref().as_ref(),
        marker
    );

    let files = dir.segments();
    assert_eq!(files.len(), 1);
    assert!(
        files[0]
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .starts_with("ephemeral-")
    );
    let mut encrypted_pages = vec![0; 4 * PAGE_BYTES];
    File::open(&files[0])
        .unwrap()
        .read_exact_at(&mut encrypted_pages, 0)
        .unwrap();
    for pattern in [
        b"VFCTXSEG".as_slice(),
        b"VFCTXENT",
        b"VFCTXEND",
        &id.key.0,
        marker,
    ] {
        assert!(
            !encrypted_pages
                .windows(pattern.len())
                .any(|window| window == pattern)
        );
    }

    left.disconnect().unwrap();
    assert!(left.restore(id.key).unwrap().is_none());
    assert!(dir.segments().is_empty());
    let ring = WriteBehindRing::with_capacity(store.clone(), PAGE_BYTES as u64).unwrap();
    assert!(matches!(
        ring.try_enqueue_ephemeral(&left, id, marker, &CaptureTicket::default()),
        Enqueue::Closed
    ));
    ring.finish().unwrap();
    assert!(dir.segments().is_empty());
}

#[test]
fn gc_compacts_recent_records_and_leaves_leased_segments_alone() {
    let dir = TempDir::new();
    let store = ContextStore::open(&dir.0).unwrap();
    capture(&store, &[(record(1), b"keep"), (record(2), b"expire")]);
    drop(store);
    let store = ContextStore::open(&dir.0).unwrap();
    store.advance_generation();
    let lease = store.lease(record(1).key).unwrap();
    capture(&store, &[(record(3), b"destination")]);
    let watermarks = Watermarks {
        high_bytes: SEGMENT_BYTES,
        low_bytes: SEGMENT_BYTES,
        keep_generations: 1,
    };
    let deferred = store.collect(watermarks).unwrap();
    assert_eq!(deferred.leased_segments, 1);
    assert_eq!(deferred.after_bytes, 2 * SEGMENT_BYTES);
    assert_eq!(lease.read().unwrap().as_ref(), b"keep");
    drop(lease);

    let collected = store.collect(watermarks).unwrap();
    assert_eq!(collected.blocks_compacted, 1);
    assert_eq!(collected.segments_removed, 1);
    assert_eq!(collected.after_bytes, SEGMENT_BYTES);
    drop(store);
    let store = ContextStore::open(&dir.0).unwrap();
    assert!(store.lease(record(2).key).is_none());
    assert_eq!(
        store.lease(record(1).key).unwrap().read().unwrap().as_ref(),
        b"keep"
    );
}

fn paged_bytes(tag: u8, count: usize) -> Vec<u8> {
    let mut bytes = vec![tag; PAGE_BYTES + count * CELL_BYTES];
    for (index, cell) in bytes[PAGE_BYTES..].chunks_exact_mut(CELL_BYTES).enumerate() {
        cell[..8].copy_from_slice(&(index as u64).to_le_bytes());
    }
    bytes
}

fn capture_paged(
    store: &ContextStore,
    ephemeral: Option<&EphemeralStore>,
    records: &[(usize, Vec<u8>)],
) {
    let ring = WriteBehindRing::with_capacity(store.clone(), 16 * MIB as u64).unwrap();
    let tickets: Vec<_> = records
        .iter()
        .enumerate()
        .map(|(i, (count, bytes))| {
            let id = record(i as u8 + 1);
            enqueue(|ticket| match ephemeral {
                Some(scope) => ring.try_enqueue_ephemeral_paged(scope, id, bytes, *count, ticket),
                None => ring.try_enqueue_paged(id, bytes, *count, ticket),
            })
        })
        .collect();
    ring.finish().unwrap();
    assert!(tickets.iter().all(CaptureTicket::durable));
}

#[test]
fn paged_records_round_trip_and_read_only_requested_bytes() {
    for encrypted in [false, true] {
        let dir = TempDir::new();
        let mut store = ContextStore::open(&dir.0).unwrap();
        let ephemeral = encrypted.then(|| store.ephemeral(EphemeralColdPolicy::Encrypted).unwrap());
        let records = [
            (0, b"ordinary".to_vec()),
            (80, paged_bytes(2, 80)),
            (96, paged_bytes(3, 96)),
        ];
        capture_paged(&store, ephemeral.as_ref(), &records);
        let inputs = records.map(|(_, bytes)| bytes);
        let payload_bytes = inputs
            .iter()
            .map(|bytes| bytes.len().next_multiple_of(PAGE_BYTES))
            .sum::<usize>();
        assert_eq!(
            store.io_counters().written_bytes,
            (payload_bytes + 7 * PAGE_BYTES) as u64
        );

        if !encrypted {
            drop(store);
            store = ContextStore::open(&dir.0).unwrap();
            // Header, three directory and commit pairs, empty slot and last hot region.
            assert_eq!(store.io_counters().read_bytes, (9 * PAGE_BYTES) as u64);
        }
        let lease = |tag| {
            let key = record(tag).key;
            match &ephemeral {
                Some(scope) => scope.lease(key).unwrap(),
                None => store.lease(key).unwrap(),
            }
        };
        let leases = [lease(1), lease(2), lease(3)];
        let before = store.io_counters().read_bytes;
        for ((lease, bytes), count) in leases.iter().zip(&inputs).zip([0, 80, 96]) {
            assert_eq!(lease.cell_count().unwrap(), count);
            let hot = &bytes[..bytes.len() - count * CELL_BYTES];
            assert_eq!(lease.read_hot().unwrap().as_ref(), hot);
        }
        assert_eq!(
            store.io_counters().read_bytes - before,
            (3 * PAGE_BYTES) as u64
        );

        let order = [(2, 95), (1, 11), (2, 0), (1, 79), (1, 1), (2, 95)];
        let requests = order.map(|(block, index)| CellReadRequest {
            lease: &leases[block],
            index,
        });
        let before = store.io_counters().read_bytes;
        for ((block, index), result) in order
            .into_iter()
            .zip(BlockLease::read_cells_batch(&requests))
        {
            let start = PAGE_BYTES + index * CELL_BYTES;
            assert_eq!(
                result.unwrap().as_ref(),
                &inputs[block][start..start + CELL_BYTES]
            );
        }
        assert_eq!(
            store.io_counters().read_bytes - before,
            (order.len() * CELL_BYTES) as u64
        );
        let before = store.io_counters().read_bytes;
        let invalid = [
            CellReadRequest {
                lease: &leases[0],
                index: 0,
            },
            CellReadRequest {
                lease: &leases[1],
                index: 80,
            },
        ];
        for result in BlockLease::read_cells_batch(&invalid) {
            assert_eq!(result.unwrap_err().kind(), io::ErrorKind::InvalidInput);
        }
        assert_eq!(store.io_counters().read_bytes, before);
        for (lease, bytes) in leases.iter().zip(&inputs) {
            assert_eq!(lease.read().unwrap().as_ref(), bytes.as_slice());
        }
        if let Some(scope) = ephemeral {
            scope.disconnect().unwrap();
            assert!(dir.segments().is_empty());
            assert_eq!(
                leases[1].read_hot().unwrap_err().kind(),
                io::ErrorKind::BrokenPipe
            );
            assert_eq!(
                BlockLease::read_cells_batch(&requests)[0]
                    .as_ref()
                    .unwrap_err()
                    .kind(),
                io::ErrorKind::BrokenPipe
            );
        }
    }
}

#[test]
fn paged_cell_corruption_is_isolated_after_reopen_and_during_encrypted_reads() {
    for encrypted in [false, true] {
        let dir = TempDir::new();
        let mut store = ContextStore::open(&dir.0).unwrap();
        let ephemeral = encrypted.then(|| store.ephemeral(EphemeralColdPolicy::Encrypted).unwrap());
        let records = [(80, paged_bytes(1, 80)), (96, paged_bytes(2, 96))];
        capture_paged(&store, ephemeral.as_ref(), &records);
        let inputs = records.map(|(_, bytes)| bytes);

        let path = dir.segments().pop().unwrap();
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .unwrap();
        let first = (3 * PAGE_BYTES) as u64;
        let second = first + (inputs[0].len() + 2 * PAGE_BYTES) as u64;
        let offset = |base, index| base + index as u64 * CELL_BYTES as u64;
        let swap = |a, b| {
            let (mut left, mut right) = (vec![0; CELL_BYTES], vec![0; CELL_BYTES]);
            file.read_exact_at(&mut left, a).unwrap();
            file.read_exact_at(&mut right, b).unwrap();
            file.write_all_at(&right, a).unwrap();
            file.write_all_at(&left, b).unwrap();
        };
        swap(first, offset(first, 1));
        swap(offset(first, 2), second);
        let mut byte = [0];
        let flipped = offset(second, 95);
        file.read_exact_at(&mut byte, flipped).unwrap();
        byte[0] ^= 1;
        file.write_all_at(&byte, flipped).unwrap();
        file.sync_all().unwrap();
        drop(file);
        if !encrypted {
            drop(store);
            store = ContextStore::open(&dir.0).unwrap();
        }
        let leases = [1, 2].map(|tag| match &ephemeral {
            Some(scope) => scope.lease(record(tag).key).unwrap(),
            None => store.lease(record(tag).key).unwrap(),
        });
        let order = [
            (0, 0, false),
            (0, 1, false),
            (0, 2, false),
            (1, 0, false),
            (1, 95, false),
            (1, 1, true),
        ];
        let requests = order.map(|(block, index, _)| CellReadRequest {
            lease: &leases[block],
            index,
        });
        for ((block, index, valid), result) in order
            .into_iter()
            .zip(BlockLease::read_cells_batch(&requests))
        {
            if valid {
                let start = PAGE_BYTES + index * CELL_BYTES;
                assert_eq!(
                    result.unwrap().as_ref(),
                    &inputs[block][start..start + CELL_BYTES]
                );
            } else {
                let error = result.unwrap_err();
                assert_eq!(error.kind(), io::ErrorKind::InvalidData);
                assert_eq!(error.to_string(), "context cell checksum mismatch");
            }
        }
        for (lease, bytes) in leases.iter().zip(&inputs) {
            assert_eq!(lease.read_hot().unwrap().as_ref(), &bytes[..PAGE_BYTES]);
            assert_eq!(lease.read().unwrap_err().kind(), io::ErrorKind::InvalidData);
        }
    }
}

#[test]
fn paged_gc_preserves_layout_and_respects_cloned_leases() {
    let dir = TempDir::new();
    let store = ContextStore::open(&dir.0).unwrap();
    let bytes = paged_bytes(1, 80);
    let ring = WriteBehindRing::with_capacity(store.clone(), 8 * MIB as u64).unwrap();
    let ticket = enqueue(|ticket| ring.try_enqueue_paged(record(1), &bytes, 80, ticket));
    let stale = enqueue(|ticket| ring.try_enqueue(record(2), b"expire", ticket));
    ring.finish().unwrap();
    assert!(ticket.durable() && stale.durable());
    let source = dir.segments().pop().unwrap();
    drop(store);

    let store = ContextStore::open(&dir.0).unwrap();
    store.advance_generation();
    let lease = store.lease(record(1).key).unwrap();
    let clone = lease.clone();
    drop(lease);
    capture(&store, &[(record(3), b"destination")]);
    let marks = Watermarks {
        high_bytes: SEGMENT_BYTES,
        low_bytes: SEGMENT_BYTES,
        keep_generations: 1,
    };
    assert_eq!(store.collect(marks).unwrap().leased_segments, 1);
    assert!(source.exists());
    assert_eq!(clone.read_hot().unwrap().as_ref(), &bytes[..PAGE_BYTES]);
    drop(clone);
    let collected = store.collect(marks).unwrap();
    assert_eq!(collected.segments_removed, 1);
    assert_eq!(collected.blocks_compacted, 1);
    assert!(!source.exists());
    assert!(store.lease(record(2).key).is_none());
    let lease = store.lease(record(1).key).unwrap();
    assert_eq!(lease.cell_count().unwrap(), 80);
    assert_eq!(lease.read().unwrap().as_ref(), bytes.as_slice());
}

#[test]
fn paged_layout_and_segment_version_are_validated() {
    for (offset, bytes) in [
        (0, *b"BADCTSEG"),
        (8, 1_u64.to_le_bytes()),
        (PAGE_BYTES + 96, u64::MAX.to_le_bytes()),
        (PAGE_BYTES + 96, 1_u64.to_le_bytes()),
    ] {
        let dir = TempDir::new();
        let store = ContextStore::open(&dir.0).unwrap();
        let ring = WriteBehindRing::with_capacity(store.clone(), (5 * PAGE_BYTES) as u64).unwrap();
        let ticket = CaptureTicket::default();
        for (length, count) in [
            (CELL_BYTES, 1),
            (CELL_BYTES + 1, 1),
            (PAGE_BYTES, usize::MAX),
        ] {
            assert!(matches!(
                ring.try_enqueue_paged(record(1), &vec![0; length], count, &ticket),
                Enqueue::InvalidSize
            ));
        }
        ring.finish().unwrap();
        capture(&store, &[(record(1), b"ordinary")]);
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(dir.segments().pop().unwrap())
            .unwrap();
        file.write_all_at(&bytes, offset as u64).unwrap();
        if offset == 8 {
            let mut header = [0; 32];
            file.read_exact_at(&mut header, 0).unwrap();
            let mut hasher = Sha256::new();
            hasher.update(&header);
            file.write_all_at(&hasher.finalize(), 32).unwrap();
        }
        file.sync_all().unwrap();
        drop(file);
        drop(store);
        let store = ContextStore::open(&dir.0).unwrap();
        assert!(store.lease(record(1).key).is_none());
        capture(&store, &[(record(1), b"rebuilt")]);
        assert_eq!(
            store.lease(record(1).key).unwrap().read().unwrap().as_ref(),
            b"rebuilt"
        );
    }
}

#[test]
fn chain_identity_separates_attention_and_recurrent_state_beyond_one_million() {
    let weights = [7; 32];
    let domain = KeyDomain {
        weights,
        precision_plan: b"q4",
        dialect: b"normalized",
    };
    let parent = Some(BlockKey([4; 32]));
    let end = 1_048_832;
    let tokens = [19; 256];
    let attention = domain.attention(parent, end, &tokens, &[[2; 32]]).unwrap();
    let anchor = domain.anchor(Some(attention.key), end, &[], &[]).unwrap();
    assert_ne!(attention.key, anchor.key);
    assert_ne!(
        attention.key,
        domain
            .attention(parent, end + 256, &tokens, &[[2; 32]])
            .unwrap()
            .key
    );
    assert_ne!(
        attention.key,
        domain
            .attention(parent, end, &tokens, &[[3; 32]])
            .unwrap()
            .key
    );
    assert_ne!(
        attention.key,
        KeyDomain {
            precision_plan: b"q8",
            ..domain
        }
        .attention(parent, end, &tokens, &[[2; 32]])
        .unwrap()
        .key
    );
    assert!(
        domain
            .anchor(Some(attention.key), end + 3, &[1, 2], &[])
            .is_err()
    );
}

struct Device;
struct Buffers {
    attention: Box<u64>,
    recurrent: Box<u64>,
}

impl DeviceBufferCloner for Device {
    type Buffers = Buffers;

    fn clone_on_device(&mut self, source: &Buffers) -> io::Result<Buffers> {
        Ok(Buffers {
            attention: source.attention.clone(),
            recurrent: source.recurrent.clone(),
        })
    }

    fn allocation_addresses(&self, buffers: &Buffers) -> Vec<usize> {
        vec![
            &*buffers.attention as *const u64 as usize,
            &*buffers.recurrent as *const u64 as usize,
        ]
    }

    fn rewind_to(&mut self, buffers: &mut Buffers, anchor: Prefix) -> io::Result<()> {
        *buffers.attention = anchor.end;
        *buffers.recurrent = anchor.end;
        Ok(())
    }
}

fn prefix(tag: u8, end: u64) -> Prefix {
    Prefix {
        key: BlockKey([tag; 32]),
        end,
    }
}

#[test]
fn move_rewind_copy_restore_preserve_ownership_and_anchor_position() {
    let mut device = Device;
    let anchor = prefix(1, 1_048_576);
    let earlier = prefix(2, anchor.end + 20);
    let tip = prefix(3, anchor.end + 40);
    let park = || {
        ActiveContext {
            tip,
            buffers: Buffers {
                attention: Box::new(tip.end),
                recurrent: Box::new(tip.end),
            },
        }
        .park([earlier], [anchor], NonZeroU64::MIN)
        .unwrap()
    };

    let mut warm = [park(), park()];
    let hit = select_prefix(tip, &warm, Some(tip)).unwrap();
    assert_eq!(hit.source_tier(), ResidencyTier::Warm);
    let (route, moved) = activate(hit, &mut warm, &mut device, |_| unreachable!()).unwrap();
    assert_eq!(route, AcquireRoute::Move);
    assert_eq!(moved.tip, tip);
    assert_eq!(warm[0].tier(), None);

    let hit = select_prefix(earlier, &warm, Some(earlier)).unwrap();
    assert_eq!(hit.replay_tokens(), 20);
    let (route, rewound) = activate(hit, &mut warm, &mut device, |_| unreachable!()).unwrap();
    assert_eq!(route, AcquireRoute::Rewind);
    assert_eq!(rewound.tip, anchor);
    assert_eq!(*rewound.buffers.attention, anchor.end);
    assert_eq!(*rewound.buffers.recurrent, anchor.end);

    let mut warm = [park()];
    warm[0].reserve_fork().unwrap();
    assert!(warm[0].is_fork_source());
    let hit = select_prefix(tip, &warm, Some(tip)).unwrap();
    let (route, first) = activate(hit, &mut warm, &mut device, |_| unreachable!()).unwrap();
    let (second_route, second) = activate(hit, &mut warm, &mut device, |_| unreachable!()).unwrap();
    assert_eq!(route, AcquireRoute::Copy);
    assert_eq!(second_route, AcquireRoute::Copy);
    assert_ne!(
        &*first.buffers.attention as *const u64,
        &*second.buffers.attention as *const u64
    );
    assert_eq!(warm[0].tier(), Some(ResidencyTier::Warm));

    let hit = select_prefix::<Buffers>(earlier, &[], Some(anchor)).unwrap();
    assert_eq!(hit.source_tier(), ResidencyTier::Cold);
    let (route, restored) = activate(hit, &mut [], &mut device, |base| {
        Ok(Buffers {
            attention: Box::new(base.end),
            recurrent: Box::new(base.end),
        })
    })
    .unwrap();
    assert_eq!(route, AcquireRoute::Restore);
    assert_eq!(restored.tip, anchor);
}
