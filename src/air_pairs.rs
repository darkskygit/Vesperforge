//! Paired prefill for offline Ling-3.2-air file batches.

use super::{
    CohortOrder, CohortPrefill, Plan, PrecisionMode, PrefillChunks, TextError, TextModel,
    TextPrefill, TextSession,
};
use std::{env, ffi::OsStr};

type Start = ([u64; 4], usize);

/// Keep one successful first half until the very next offline prefill tick.
pub struct AirPairs {
    pending: Option<Start>,
    calls: [usize; 2],
}

fn pairs_enabled(setting: Option<&OsStr>) -> bool {
    setting != Some(OsStr::new("0"))
}

impl TextModel {
    /// VESPERFORGE_BAILING_AIR_PAIRS=0 restores the standard 1024-row segments.
    pub fn air_pairs(&self) -> Option<AirPairs> {
        (self.air_fp8_bf16
            && self.streams == 4
            && self.mtp
            && pairs_enabled(env::var_os("VESPERFORGE_BAILING_AIR_PAIRS").as_deref())
            && self.prefill_schedule() == PrefillChunks::Full(4096)
            && [
                "VESPERFORGE_CANDIDATE_PLAN",
                "VESPERFORGE_COHORT_LRF",
                "VESPERFORGE_FLASH_COHORT_ROWS",
                "VESPERFORGE_FLASH_COHORT_SEG",
                "VESPERFORGE_FLASH_PREFILL_CHUNK",
                "VESPERFORGE_QWEN_COHORT_ROWS",
                "VESPERFORGE_DECODE_SLICE_MAX",
            ]
            .iter()
            .all(|name| env::var_os(name).is_none()))
        .then_some(AirPairs {
            pending: None,
            calls: [0; 2],
        })
    }
}

impl AirPairs {
    /// Counts of completed first and second calls, excluding stock layouts.
    pub fn calls(&self) -> [usize; 2] {
        self.calls
    }

    /// A tick without four eligible admissions breaks the pair.
    pub fn cancel(&mut self) {
        self.pending = None;
    }

    /// Run one tick in the caller's current rotation. Never retry a failed call.
    pub fn prefill(
        &mut self,
        model: &TextModel,
        sessions: &mut [&mut TextSession<'_>],
        admissions: [u64; 4],
    ) -> Result<Vec<CohortPrefill>, TextError> {
        let previous = self.pending.take();
        if !model.air_fp8_bf16
            || model.streams != 4
            || sessions.len() != 4
            || sessions.iter().any(|s| {
                s.precision_mode != PrecisionMode::Auto
                    || s.plan != Plan::C_BAILING_PREFILL
                    || !s.mtp
            })
        {
            return model.prefill_cohort(sessions);
        }
        model.validate_prefill_cohort(sessions)?;
        let pending = std::array::from_fn(|i| sessions[i].pending_prefill.as_ref().unwrap());
        let order = CohortOrder::LongestRemaining;
        let Some((lanes, next)) = propose(pending, admissions, previous) else {
            return model.prefill_cohort_lanes(sessions, order);
        };
        let outcomes = model.run_cohort(sessions, order, Some(lanes))?;
        self.record(lanes, next, &outcomes);
        Ok(outcomes)
    }

    fn record(&mut self, lanes: [usize; 2], next: Option<Start>, outcomes: &[CohortPrefill]) {
        if outcomes.len() == 4
            && outcomes.iter().enumerate().all(|(i, out)| {
                out.seed.is_none()
                    && if lanes.contains(&i) {
                        out.chunks == [2048]
                    } else {
                        out.chunks.is_empty()
                    }
            })
        {
            self.calls[usize::from(next.is_none())] += 1;
            self.pending = next;
        }
    }
}

fn propose(
    pending: [&TextPrefill; 4],
    admissions: [u64; 4],
    previous: Option<Start>,
) -> Option<([usize; 2], Option<Start>)> {
    if pending
        .iter()
        .any(|p| p.stop.is_some() || p.schedule != PrefillChunks::Full(4096))
    {
        return None;
    }
    let mut rank = [0, 1, 2, 3];
    rank.sort_unstable_by_key(|&i| admissions[i]);
    let ids = rank.map(|i| admissions[i]);
    if ids.windows(2).any(|w| w[0] == w[1]) {
        return None;
    }
    let progress = rank.map(|i| pending[i].cursor);
    let base = progress[3];
    // At a common cursor two standard ticks advance every lane by 2048.
    // The shortest prompt alone determines whether both ticks avoid the tail.
    let min = pending.iter().map(|p| p.tokens.len()).min()?;
    if base == 0 || !base.is_multiple_of(2048) || min.saturating_sub(base) <= 4096 {
        return None;
    }
    // Older lanes can also be two ordinary ticks ahead of two replacements.
    // Only an observed success for this exact cohort permits the second half.
    match previous {
        None if progress == [base; 4] => Some(([rank[0], rank[1]], Some((ids, base)))),
        Some(start)
            if start == (ids, base) && progress == [base + 2048, base + 2048, base, base] =>
        {
            Some(([rank[2], rank[3]], None))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_explicit_zero_disables_pairs() {
        assert!(pairs_enabled(None));
        for value in ["", "1", "00", "false", " 0"] {
            assert!(pairs_enabled(Some(OsStr::new(value))));
        }
        assert!(!pairs_enabled(Some(OsStr::new("0"))));
    }

    fn lane(cursor: usize) -> TextPrefill {
        TextPrefill {
            tokens: vec![0; 8192],
            positions: vec![],
            next_position: 0,
            schedule: PrefillChunks::Full(4096),
            cursor,
            stop: None,
            vision_spans: Vec::new(),
            multimodal: false,
        }
    }

    #[test]
    fn rotations_cover_each_admission_once_and_reject_replacements() {
        let ids = [7, 9, 4, 8];
        for rotation in 0..4 {
            let mut lanes = [2048; 4].map(lane);
            let order = [0, 1, 2, 3].map(|i| (i + rotation) % 4);
            let (first, next) =
                propose(order.map(|i| &lanes[i]), order.map(|i| ids[i]), None).unwrap();
            assert_eq!(first.map(|i| ids[order[i]]), [4, 7]);
            for i in first {
                lanes[order[i]].cursor += 2048;
            }
            for shift in 0..4 {
                let order = [0, 1, 2, 3].map(|i| (i + shift) % 4);
                let p = order.map(|i| &lanes[i]);
                let ids = order.map(|i| ids[i]);
                let (last, after) = propose(p, ids, next).unwrap();
                assert_eq!(last.map(|i| ids[i]), [8, 9]);
                assert!(after.is_none());
                assert!(propose(p, ids, None).is_none());
                for i in 0..4 {
                    let mut changed = ids;
                    changed[i] = 10;
                    assert!(propose(p, changed, next).is_none());
                }
            }
        }
    }

    #[test]
    fn preserve_warmup_tail_stops_and_restarted_lanes() {
        let ids = [0, 1, 2, 3];
        for base in [0, 1024, 4096] {
            assert!(propose([base; 4].map(lane).each_ref(), ids, None).is_none());
        }
        let mut lanes = [2048; 4].map(lane);
        lanes[0].tokens.truncate(7168);
        let (_, next) = propose(lanes.each_ref(), ids, None).unwrap();
        lanes[0].tokens.truncate(7167);
        assert_eq!(propose(lanes.each_ref(), ids, None), Some(([0, 1], next)));
        for i in 0..4 {
            let mut lanes = [4096, 4096, 2048, 2048].map(lane);
            lanes[i].stop = Some(5120);
            assert!(propose(lanes.each_ref(), ids, next).is_none());
            lanes[i].stop = None;
            lanes[i].cursor = 0;
            assert!(propose(lanes.each_ref(), ids, next).is_none());
        }
    }

    #[test]
    fn unequal_prompts_pair_until_the_shortest_reaches_its_tail() {
        let ids = [0, 1, 2, 3];
        let page = 48 * 4096;
        let mut lanes = [page + 1, page + 3071, page - 255, page + 1025].map(|len| {
            let mut p = lane(2048);
            p.tokens.resize(len, 0);
            p
        });
        for step in 1..=93 {
            let base = step * 2048;
            let start = Some((ids, base));
            assert_eq!(propose(lanes.each_ref(), ids, None), Some(([0, 1], start)));
            lanes[0].cursor += 2048;
            lanes[1].cursor += 2048;
            assert!(propose(lanes.each_ref(), ids, None).is_none());
            assert_eq!(propose(lanes.each_ref(), ids, start), Some(([2, 3], None)));
            lanes[2].cursor += 2048;
            lanes[3].cursor += 2048;
        }
        assert_eq!(lanes[2].cursor, page - 4096);
        assert!(propose(lanes.each_ref(), ids, None).is_none());
    }

    #[test]
    fn a_replacement_or_page_offset_cannot_resume_a_pair() {
        let ids = [0, 1, 2, 3];
        let mut lanes = [2048; 4].map(lane);
        for lane in &mut lanes {
            lane.tokens.resize(16384, 0);
        }
        let (_, start) = propose(lanes.each_ref(), ids, None).unwrap();
        for i in 0..4 {
            let mut changed = ids;
            changed[i] = 4;
            lanes[i].cursor = 0;
            assert!(propose(lanes.each_ref(), changed, None).is_none());
            lanes[i].cursor = 6144;
            assert!(propose(lanes.each_ref(), ids, None).is_none());
            lanes[i].cursor = 2048;
        }
        lanes[0].cursor = 4096;
        lanes[1].cursor = 4096;
        assert!(propose(lanes.each_ref(), ids, None).is_none());
        for i in 0..4 {
            let mut changed = ids;
            changed[i] = 4;
            assert!(propose(lanes.each_ref(), changed, start).is_none());
            lanes[i].cursor += 4096;
            assert!(propose(lanes.each_ref(), ids, start).is_none());
            lanes[i].cursor -= 4096;
        }
        for lane in &mut lanes {
            lane.cursor += 4096;
        }
        assert!(propose(lanes.each_ref(), ids, start).is_none());
    }

    #[test]
    fn pairs_require_a_full_schedule_and_more_than_4096_tokens_left() {
        let ids = [0, 1, 2, 3];
        let mut lanes = [4096; 4].map(lane);
        for lane in &mut lanes[1..] {
            lane.tokens.resize(16384, 0);
        }
        assert!(propose(lanes.each_ref(), ids, None).is_none());
        lanes[0].tokens.push(0);
        let (_, start) = propose(lanes.each_ref(), ids, None).unwrap();
        lanes[0].cursor += 2048;
        lanes[1].cursor += 2048;
        assert_eq!(propose(lanes.each_ref(), ids, start), Some(([2, 3], None)));
        lanes[0].tokens.truncate(8192);
        assert!(propose(lanes.each_ref(), ids, start).is_none());
        lanes[0].tokens.push(0);
        lanes[0].cursor = 4096;
        lanes[1].cursor = 4096;
        lanes[3].schedule = PrefillChunks::Full(1024);
        assert!(propose(lanes.each_ref(), ids, None).is_none());
    }

    #[test]
    fn count_only_completed_pairs_and_cancel_pending_work() {
        let mut probe = AirPairs {
            pending: None,
            calls: [0; 2],
        };
        let next = Some(([0, 1, 2, 3], 2048));
        let mut out = vec![CohortPrefill::default(); 4];
        out[0].chunks.push(2048);
        probe.record([0, 1], next, &out);
        assert_eq!(probe.calls(), [0, 0]);
        assert!(probe.pending.is_none());
        out[1].chunks.push(2048);
        probe.record([0, 1], next, &out);
        assert_eq!(probe.pending, next);
        probe.cancel();
        assert!(probe.pending.is_none());
        assert_eq!(probe.calls(), [1, 0]);
    }
}
