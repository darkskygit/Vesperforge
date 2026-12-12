//! Wall-clock telemetry for the cache reclaim operations already used by text batching.

use std::{
    cell::Cell,
    fmt,
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Stage {
    #[default]
    None,
    Load,
    SessionOpen,
    PrefillStep(usize),
    Decode,
}

impl fmt::Display for Stage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::None => f.write_str("none"),
            Self::Load => f.write_str("load"),
            Self::SessionOpen => f.write_str("session_open"),
            Self::PrefillStep(step) => write!(f, "prefill_step_{step}"),
            Self::Decode => f.write_str("decode"),
        }
    }
}

#[derive(Clone, Copy, Default)]
pub struct Reclaim {
    pub calls: u64,
    pub elapsed: Duration,
}

impl Reclaim {
    fn record(&mut self, elapsed: Duration) {
        self.calls += 1;
        self.elapsed += elapsed;
    }
}

#[derive(Clone, Copy, Default)]
pub struct Report {
    pub ple_evict_stage: Stage,
    pub total: Reclaim,
    pub prefill: Reclaim,
    pub decode: Reclaim,
}

#[derive(Clone, Copy)]
struct Capture {
    stage: Stage,
    report: Report,
}

thread_local! {
    static CAPTURE: Cell<Option<Capture>> = const { Cell::new(None) };
}

pub fn capture<T>(run: impl FnOnce() -> T) -> T {
    struct Restore<'a>(&'a Cell<Option<Capture>>, Option<Capture>);

    impl Drop for Restore<'_> {
        fn drop(&mut self) {
            self.0.set(self.1);
        }
    }

    CAPTURE.with(|capture| {
        let previous = capture.replace(Some(Capture { stage: Stage::Load, report: Report::default() }));
        let _restore = Restore(capture, previous);
        run()
    })
}

pub fn report() -> Report {
    CAPTURE.with(|capture| capture.get().map_or_else(Report::default, |active| active.report))
}

fn update(change: impl FnOnce(&mut Capture)) {
    CAPTURE.with(|capture| {
        if let Some(mut active) = capture.get() {
            change(&mut active);
            capture.set(Some(active));
        }
    });
}

pub fn set_stage(stage: Stage) {
    update(|active| active.stage = stage);
}

pub(crate) fn record_ple_eviction() {
    update(|active| {
        if active.report.ple_evict_stage == Stage::None {
            active.report.ple_evict_stage = active.stage;
        }
    });
}

fn record_reclaim(elapsed: Duration) {
    update(|active| {
        active.report.total.record(elapsed);
        match active.stage {
            Stage::PrefillStep(_) => active.report.prefill.record(elapsed),
            Stage::Decode => active.report.decode.record(elapsed),
            _ => {}
        }
    });
}

/// Measure an existing synchronous cache reclaim on the current thread.
pub fn measure<T>(reclaim: impl FnOnce() -> T) -> T {
    if !CAPTURE.with(|capture| capture.get().is_some()) {
        return reclaim();
    }
    let start = Instant::now();
    let result = reclaim();
    record_reclaim(start.elapsed());
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_ple_eviction_and_reclaim_totals_follow_the_current_batch_stage() {
        for (stage, label) in [
            (Stage::None, "none"),
            (Stage::Load, "load"),
            (Stage::SessionOpen, "session_open"),
            (Stage::PrefillStep(17), "prefill_step_17"),
            (Stage::Decode, "decode"),
        ] {
            assert_eq!(stage.to_string(), label);
        }

        capture(|| {
            assert_eq!(report().ple_evict_stage, Stage::None);
            set_stage(Stage::SessionOpen);
            record_reclaim(Duration::from_millis(1));
            set_stage(Stage::PrefillStep(3));
            record_ple_eviction();
            record_reclaim(Duration::from_millis(2));
            set_stage(Stage::Decode);
            record_ple_eviction();
            record_reclaim(Duration::from_millis(4));
            let report = report();
            assert_eq!(report.ple_evict_stage, Stage::PrefillStep(3));
            assert_eq!(report.total.calls, 3);
            assert_eq!(report.total.elapsed, Duration::from_millis(7));
            assert_eq!(report.prefill.calls, 1);
            assert_eq!(report.prefill.elapsed, Duration::from_millis(2));
            assert_eq!(report.decode.calls, 1);
            assert_eq!(report.decode.elapsed, Duration::from_millis(4));
        });
        assert_eq!(report().total.calls, 0);

        capture(|| {
            record_ple_eviction();
            assert_eq!(report().ple_evict_stage, Stage::Load);
            assert_eq!(measure(|| 42), 42);
            assert_eq!(report().total.calls, 1);
            assert_eq!(report().prefill.calls, 0);
            assert_eq!(report().decode.calls, 0);
        });
    }
}
