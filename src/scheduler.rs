//! Mixed-precision admission and decode rotation for the JSONL batch scheduler.
//!
//! - Admission merge: when an exact request is active, a newly admitted `auto` request runs
//!   the exact plan, so one decode tick keeps reading the weights once for every lane.
//!   `fast` requests are never merged.
//! - Starvation guard: while an exact request waits, the first free slot goes to the oldest
//!   waiting exact request and `fast` requests do not backfill.
//! - Rotation: lanes whose plans still differ decode in plan groups that alternate 1:1 per
//!   tick.

use crate::precision::{ModelKind, Plan, PrecisionMode};

pub const MAX_PREFILL_LANES: usize = 4;
pub const MAX_WIDE_DECODE_LANES: usize = 8;
pub const MAX_DEEPSEEK_DECODE_LANES: usize = 32;

/// The maximum width of a batched decode call for this model family.
pub fn decode_width(kind: ModelKind) -> usize {
    match kind {
        ModelKind::DeepSeek41 => MAX_DEEPSEEK_DECODE_LANES,
        ModelKind::Qwen4Moe35B
        | ModelKind::FlashNext
        | ModelKind::Qwen27
        | ModelKind::Glm53
        | ModelKind::NemoChonk => MAX_WIDE_DECODE_LANES,
        _ => MAX_PREFILL_LANES,
    }
}

/// The mode a request runs with, given the modes of the active lanes.
pub fn admitted_mode(requested: PrecisionMode, active: impl IntoIterator<Item = PrecisionMode>) -> PrecisionMode {
    if requested == PrecisionMode::Auto && active.into_iter().any(|mode| mode == PrecisionMode::Exact) {
        PrecisionMode::Exact
    } else {
        requested
    }
}

/// Index of the waiting request that gets the next free slot.
pub fn next_admission(waiting: &[PrecisionMode]) -> Option<usize> {
    waiting
        .iter()
        .position(|&mode| mode == PrecisionMode::Exact)
        .or_else(|| (!waiting.is_empty()).then_some(0))
}

/// True when the scheduler should look past a `fast` or `veryfast` request at the head of
/// the queue for an exact request before admitting it.
pub fn should_look_ahead(head: Option<PrecisionMode>) -> bool {
    matches!(head, Some(PrecisionMode::Fast | PrecisionMode::VeryFast))
}

/// Strict 1:1 rotation over the plan groups present in a tick.
#[derive(Clone, Copy, Debug, Default)]
pub struct Rotation {
    last: Option<Plan>,
}

impl Rotation {
    /// Choose the plan to decode this tick from the plans of the ready lanes. With one plan
    /// the choice is that plan. With several, the group after the previous one runs.
    pub fn choose(&mut self, plans: &[Plan]) -> Option<Plan> {
        let mut distinct: Vec<Plan> = plans.to_vec();
        distinct.sort_unstable();
        distinct.dedup();
        let choice = match (self.last, distinct.as_slice()) {
            (_, []) => return None,
            (_, [only]) => *only,
            (None, [first, ..]) => *first,
            (Some(last), groups) => *groups.iter().find(|&&plan| plan > last).unwrap_or(&groups[0]),
        };
        self.last = Some(choice);
        Some(choice)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use PrecisionMode::{Auto, Exact, Fast};

    #[test]
    fn auto_joins_an_active_exact_lane_but_fast_does_not() {
        assert_eq!(admitted_mode(Auto, [Exact, Auto]), Exact);
        assert_eq!(admitted_mode(Auto, [Auto, Fast]), Auto);
        assert_eq!(admitted_mode(Auto, []), Auto);
        assert_eq!(admitted_mode(Fast, [Exact]), Fast);
        assert_eq!(admitted_mode(Exact, [Fast]), Exact);
    }

    #[test]
    fn oldest_waiting_exact_goes_first() {
        assert_eq!(next_admission(&[]), None);
        assert_eq!(next_admission(&[Auto, Fast]), Some(0));
        assert_eq!(next_admission(&[Fast, Auto, Exact, Exact]), Some(2));
        assert_eq!(next_admission(&[Exact, Fast]), Some(0));
        assert!(should_look_ahead(Some(Fast)));
        assert!(!should_look_ahead(Some(Auto)));
        assert!(!should_look_ahead(None));
    }

    #[test]
    fn uniform_workloads_keep_fifo_and_one_group() {
        // Default runs (no per-request precision) never reorder and never split a tick.
        assert_eq!(next_admission(&[Auto, Auto, Auto]), Some(0));
        let mut rotation = Rotation::default();
        for _ in 0..3 {
            assert_eq!(rotation.choose(&[Plan::EXACT; 4]), Some(Plan::EXACT));
        }
    }

    #[test]
    fn mixed_plans_alternate_one_to_one() {
        let lossy = Plan::C_VERIFY_NAX_SDPA;
        let other = Plan::C_VERIFY_NAX_QMV;
        let mut rotation = Rotation::default();
        let plans = [lossy, Plan::EXACT, lossy, other];
        let picks: Vec<_> = (0..6).map(|_| rotation.choose(&plans).unwrap()).collect();
        assert_eq!(picks, [Plan::EXACT, other, lossy, Plan::EXACT, other, lossy]);
        // A group that leaves keeps the rotation going with the rest.
        assert_eq!(rotation.choose(&[Plan::EXACT, lossy]), Some(Plan::EXACT));
        assert_eq!(rotation.choose(&[Plan::EXACT, lossy]), Some(lossy));
        assert_eq!(rotation.choose(&[]), None);
    }
}
