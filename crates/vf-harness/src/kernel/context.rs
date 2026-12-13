//! The context lines of one model: the soft line where a run hands off and the hard line where it
//! must stop. Pure policy. It reads no storage and knows no kernel types, so a caller passes the
//! window and the limits of each layer.

use serde::{Deserialize, Serialize};

/// Soft line as a share of the window when no layer sets one. Calibration may replace it per model.
pub const DEFAULT_RATIO: u8 = 60;
/// Tokens kept free below the window for the next step: its output and reasoning, bounded tool
/// results, the handoff request and its note, and a margin for counting errors.
pub const DEFAULT_RESERVE: u64 = 16_384;
/// Bytes per token in an estimate of text the model has not counted yet.
const BYTES_PER_TOKEN: u64 = 4;

/// The limits one layer sets. A missing field keeps the value of the layer below.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContextLimits {
    /// Absolute soft line in tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cap: Option<u64>,
    /// Soft line as a percentage of the window, from 1 to 100.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ratio: Option<u8>,
    /// Tokens the hard line keeps free below the window.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reserve: Option<u64>,
}

impl ContextLimits {
    /// Rejects a ratio outside 1 to 100 and a zero cap.
    pub fn check(&self) -> Result<(), &'static str> {
        if self.ratio.is_some_and(|ratio| !(1..=100).contains(&ratio)) {
            return Err("ratio must be from 1 to 100");
        }
        if self.cap == Some(0) {
            return Err("cap must be positive");
        }
        Ok(())
    }

    /// `self` with each field that `over` sets replaced.
    pub fn merged(self, over: Self) -> Self {
        Self {
            cap: over.cap.or(self.cap),
            ratio: over.ratio.or(self.ratio),
            reserve: over.reserve.or(self.reserve),
        }
    }
}

/// The layer that set a limit, lowest first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LimitSource {
    Default,
    /// The person's saved limits for this model.
    User,
    /// A setting on the branch path.
    Branch,
}

/// The resolved limits of one model on one branch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Policy {
    pub cap: Option<u64>,
    pub ratio: u8,
    pub reserve: u64,
    /// The highest layer that set any limit.
    pub source: LimitSource,
}

/// Applies `layers` from the lowest to the highest over the defaults, field by field.
pub fn resolve_policy(layers: &[(LimitSource, ContextLimits)]) -> Policy {
    let mut limits = ContextLimits::default();
    let mut source = LimitSource::Default;
    for (layer, over) in layers {
        if *over != ContextLimits::default() {
            source = source.max(*layer);
        }
        limits = limits.merged(*over);
    }
    Policy {
        cap: limits.cap,
        ratio: limits.ratio.unwrap_or(DEFAULT_RATIO),
        reserve: limits.reserve.unwrap_or(DEFAULT_RESERVE),
        source,
    }
}

/// The lines of one window. A value that depends on an unknown window stays unknown.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Lines {
    /// The soft line: the smaller of the cap and the ratio of the window.
    pub soft: Option<u64>,
    /// The hard line: the window minus the reserve.
    pub hard: Option<u64>,
    /// Where a run hands off: the smaller of the two.
    pub effective: Option<u64>,
}

/// Computes the lines of `window` under a cap, a ratio in percent and a reserve.
pub fn lines(window: Option<u64>, cap: Option<u64>, ratio: u8, reserve: u64) -> Lines {
    let share = window.map(|window| {
        u64::try_from(u128::from(window) * u128::from(ratio.min(100)) / 100).unwrap_or(window)
    });
    let soft = match (cap, share) {
        (Some(cap), Some(share)) => Some(cap.min(share)),
        (cap, share) => cap.or(share),
    };
    let hard = window.map(|window| window.saturating_sub(reserve));
    let effective = match (soft, hard) {
        (Some(soft), Some(hard)) => Some(soft.min(hard)),
        (soft, hard) => soft.or(hard),
    };
    Lines {
        soft,
        hard,
        effective,
    }
}

/// Estimates the input of the next request: the tokens the model reported for the last call,
/// plus the text committed after it. Unknown without a report.
pub fn estimate(reported: Option<u64>, unsent_bytes: u64) -> Option<u64> {
    reported.map(|used| used.saturating_add(unsent_bytes.div_ceil(BYTES_PER_TOKEN)))
}

/// Measures the next request on one model path. Each entry is `(bytes, reported)` in path order:
/// `bytes` is the node body length and `reported` is the token count the model reported for a run
/// step (`None` for checkpoints and non-generated nodes). Returns `(used, floor)`: `used` is the
/// last reported input plus the byte estimate after it (or the byte estimate of the whole path
/// before any step), and `floor` is the first reported input after a leading checkpoint (or `used`
/// before any step after that checkpoint).
pub fn measure(steps: &[(u64, Option<u64>)], checkpoint_first: bool) -> (Option<u64>, Option<u64>) {
    let bytes = |slice: &[(u64, Option<u64>)]| slice.iter().map(|&(len, _)| len).sum::<u64>();
    let mut used = estimate(Some(0), bytes(steps));
    for (index, &(_, reported)) in steps.iter().enumerate().rev() {
        if let Some(input) = reported {
            used = estimate(Some(input), bytes(&steps[index + 1..]));
            break;
        }
    }
    let floor = if checkpoint_first {
        steps
            .iter()
            .find_map(|&(_, reported)| reported)
            .or(used)
    } else {
        None
    };
    (used, floor)
}

/// What a run does before its next model step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// Call the model.
    Continue,
    /// Write a handoff checkpoint first.
    HandOff,
    /// End the run: the input is past the hard line and no handoff can bring it under.
    Stop,
}

/// Decides the next step from the estimated input `used` of the next request. `floor` is the
/// input of the first request after the latest checkpoint, or `used` itself before that request:
/// a new handoff cannot go below it. `failed` tells that a handoff of this run already failed,
/// since the same run never tries twice.
pub fn next_step(lines: Lines, used: Option<u64>, floor: Option<u64>, failed: bool) -> Step {
    let Some(used) = used else {
        return Step::Continue;
    };
    let past = |line: Option<u64>| line.is_some_and(|line| used >= line);
    if !past(lines.effective) {
        return Step::Continue;
    }
    let helps = match (floor, lines.effective) {
        (Some(floor), Some(line)) => floor < line,
        _ => true,
    };
    if !failed && helps {
        Step::HandOff
    } else if past(lines.hard) {
        Step::Stop
    } else {
        Step::Continue
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn soft_line_takes_the_smaller_limit_and_unknown_stays_unknown() {
        // A 200,000 window hands off at 60%, or earlier at a smaller cap.
        assert_eq!(lines(Some(200_000), None, 60, 16_384).soft, Some(120_000));
        assert_eq!(
            lines(Some(200_000), Some(48_000), 60, 16_384).soft,
            Some(48_000)
        );
        let small = lines(Some(20_000), None, 100, 16_384);
        assert_eq!(small.hard, Some(3_616));
        assert_eq!(
            small.effective,
            Some(3_616),
            "the hard line wins when it comes first"
        );
        // Without a window only an absolute cap is known.
        assert_eq!(
            lines(None, Some(48_000), 60, 16_384),
            Lines {
                soft: Some(48_000),
                hard: None,
                effective: Some(48_000)
            }
        );
        assert_eq!(lines(None, None, 60, 16_384), Lines::default());
        assert_eq!(lines(Some(1_000), None, 60, 4_000).hard, Some(0));
    }

    #[test]
    fn higher_layers_override_field_by_field() {
        assert_eq!(
            resolve_policy(&[]),
            Policy {
                cap: None,
                ratio: DEFAULT_RATIO,
                reserve: DEFAULT_RESERVE,
                source: LimitSource::Default
            }
        );
        let user = ContextLimits {
            cap: Some(48_000),
            ratio: Some(50),
            reserve: None,
        };
        let branch = ContextLimits {
            ratio: Some(70),
            ..ContextLimits::default()
        };
        let policy = resolve_policy(&[(LimitSource::User, user), (LimitSource::Branch, branch)]);
        assert_eq!(
            (policy.cap, policy.ratio, policy.reserve, policy.source),
            (Some(48_000), 70, DEFAULT_RESERVE, LimitSource::Branch)
        );
        let empty_branch = resolve_policy(&[
            (LimitSource::User, user),
            (LimitSource::Branch, ContextLimits::default()),
        ]);
        assert_eq!(empty_branch.source, LimitSource::User);
        for bad in [
            ContextLimits {
                ratio: Some(0),
                ..ContextLimits::default()
            },
            ContextLimits {
                ratio: Some(101),
                ..ContextLimits::default()
            },
            ContextLimits {
                cap: Some(0),
                ..ContextLimits::default()
            },
        ] {
            assert!(bad.check().is_err());
        }
        assert_eq!(estimate(None, 400), None);
        assert_eq!(estimate(Some(1_000), 401), Some(1_101));
    }

    #[test]
    fn a_run_hands_off_once_per_input_and_stops_only_past_the_hard_line() {
        let lines = lines(Some(200_000), None, 60, 16_384);
        assert_eq!(next_step(lines, None, None, false), Step::Continue);
        assert_eq!(next_step(lines, Some(119_999), None, false), Step::Continue);
        assert_eq!(next_step(lines, Some(120_000), None, false), Step::HandOff);
        assert_eq!(
            next_step(lines, Some(150_000), Some(9_000), false),
            Step::HandOff
        );
        // A failed handoff is not tried again. Past the hard line the run stops.
        assert_eq!(
            next_step(lines, Some(150_000), Some(9_000), true),
            Step::Continue
        );
        assert_eq!(
            next_step(lines, Some(183_616), Some(9_000), true),
            Step::Stop
        );
        // Right after a checkpoint, or when the checkpoint alone is past the line, another
        // handoff cannot help.
        assert_eq!(
            next_step(lines, Some(130_000), Some(130_000), false),
            Step::Continue
        );
        assert_eq!(
            next_step(lines, Some(190_000), Some(125_000), false),
            Step::Stop
        );
        // Without a window only a cap triggers, and nothing stops the run.
        let capped = super::lines(None, Some(48_000), 60, 16_384);
        assert_eq!(next_step(capped, Some(48_000), None, false), Step::HandOff);
        assert_eq!(
            next_step(capped, Some(1_000_000), None, true),
            Step::Continue
        );
    }

    #[test]
    fn path_measurement_uses_the_latest_report_and_tracks_checkpoint_floor() {
        assert_eq!(measure(&[], false), (Some(0), None));
        assert_eq!(measure(&[(400, None), (1, None)], false), (Some(101), None));
        assert_eq!(
            measure(&[(400, None), (20, Some(1_000)), (401, None)], false),
            (Some(1_101), None)
        );
        // Before any step after a checkpoint, both used and floor come from the path bytes.
        assert_eq!(
            measure(&[(400, None), (40, None)], true),
            (Some(110), Some(110))
        );
        // Once steps run after the checkpoint, floor locks to the first step and used follows the
        // latest step plus trailing text.
        assert_eq!(
            measure(
                &[
                    (400, None),
                    (20, Some(2_000)),
                    (100, None),
                    (20, Some(5_000)),
                    (40, None),
                ],
                true,
            ),
            (Some(5_010), Some(2_000))
        );
    }
}
