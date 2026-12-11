//! Persistent-cache collection based on segment generations, read leases and
//! high/low watermarks. Ephemeral segments belong to their connection.

use super::segment::{ContextStore, SEGMENT_BYTES, WriteRecord};
use std::io;
use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;

#[derive(Clone, Copy, Debug)]
pub struct Watermarks {
    pub high_bytes: u64,
    pub low_bytes: u64,
    /// Retain blocks touched within this many generations, including current.
    pub keep_generations: u64,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Collection {
    pub before_bytes: u64,
    pub after_bytes: u64,
    pub segments_removed: u64,
    pub blocks_compacted: u64,
    pub leased_segments: u64,
}

impl ContextStore {
    pub fn advance_generation(&self) -> u64 {
        let mut set = self.set.lock().unwrap();
        set.generation = set.generation.saturating_add(1);
        set.generation
    }

    /// Evict stale segments above the high watermark and stop at the low
    /// watermark. Compact retained records only when the destination has room
    /// in an existing segment, so each successful pass returns capacity.
    ///
    /// Run away from the inference owner. Device captures skip while it runs.
    pub fn collect(&self, watermarks: Watermarks) -> io::Result<Collection> {
        let _maintenance = self.maintenance.write().unwrap();
        self.collect_locked(watermarks)
    }

    /// Collect under the maintenance lock. This reads and writes disk, so it
    /// holds the writer lock and then the segment index. The write-behind
    /// writer waits and finds its active segment as published.
    pub(super) fn collect_locked(&self, watermarks: Watermarks) -> io::Result<Collection> {
        if watermarks.low_bytes > watermarks.high_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "inverted cache watermarks",
            ));
        }
        let _writer = self.io_writer.lock().unwrap();
        let mut set = self.set.lock().unwrap();
        let before_bytes = set.segments.len() as u64 * SEGMENT_BYTES;
        let mut report = Collection {
            before_bytes,
            after_bytes: before_bytes,
            ..Collection::default()
        };
        if before_bytes <= watermarks.high_bytes {
            return Ok(report);
        }

        let mut records = std::collections::BTreeMap::<_, Vec<_>>::new();
        for (key, entry) in &set.index {
            records.entry(entry.segment_id()).or_default().push(*key);
        }
        let ids: Vec<_> = set.segments.keys().copied().collect();
        for id in ids {
            if report.after_bytes <= watermarks.low_bytes {
                break;
            }
            let keys = records.remove(&id).unwrap_or_default();
            if set.segments[&id].has_leases() {
                report.leased_segments += 1;
                continue;
            }
            let retained: Vec<_> = keys
                .iter()
                .filter_map(|key| {
                    let entry = &set.index[key];
                    (set.generation - entry.last_use.load(Relaxed) < watermarks.keep_generations)
                        .then_some(Arc::clone(entry))
                })
                .collect();
            if retained.is_empty() {
                set.remove_segment(id)?;
            } else {
                let Some((destination, cursor)) = set.active else {
                    continue;
                };
                if destination == id || retained.len() == keys.len() {
                    continue;
                }
                let required: u64 = retained.iter().map(|entry| entry.extent()).sum();
                if cursor + required > SEGMENT_BYTES {
                    continue;
                }
                // Old entries remain readable until their replacements or a
                // confirmed cache miss are accounted for. Keep scratch bounded
                // to a single record even when a segment is almost full.
                for entry in retained {
                    let payload = match entry.read() {
                        Ok(payload) => payload,
                        Err(error)
                            if matches!(
                                error.kind(),
                                io::ErrorKind::InvalidData | io::ErrorKind::UnexpectedEof
                            ) =>
                        {
                            continue;
                        }
                        Err(error) => return Err(error),
                    };
                    let record = WriteRecord {
                        id: entry.id(),
                        length: payload.as_ref().len(),
                        cell_count: entry.cell_count(),
                        pages: payload.padded_bytes(),
                    };
                    set.append(&[record])?;
                    // Preserve the access generation and update the candidate
                    // list because the destination may be visited later.
                    set.index[&entry.id().key]
                        .last_use
                        .store(entry.last_use.load(Relaxed), Relaxed);
                    records.entry(destination).or_default().push(entry.id().key);
                    report.blocks_compacted += 1;
                }
                set.remove_segment(id)?;
            }
            report.segments_removed += 1;
            report.after_bytes -= SEGMENT_BYTES;
        }
        Ok(report)
    }
}
