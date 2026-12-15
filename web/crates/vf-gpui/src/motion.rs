//! Deterministic springs and visual presence driven by caller-supplied frame times.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, DefaultHasher, Hash};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MotionCause {
    /// Direct user interaction or live arrival.
    Interactive,
    /// Initial load, session switch, history backfill, reconnect catch-up, completed tree
    /// navigation, viewport or breakpoint change, theme change, font reflow or tab return.
    #[default]
    Epistemic,
}

/// A critically damped spring with rest thresholds in the value's units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpringSpec {
    omega_0: f64,
    pos_eps: f64,
    vel_eps: f64,
}

impl SpringSpec {
    pub const OVERLAY: Self = Self::overlay(42.0);
    pub const OVERLAY_EXIT: Self = Self::overlay(60.0);
    pub const PANEL_UNIT: Self = Self {
        omega_0: 32.0,
        pos_eps: 0.001,
        vel_eps: 0.01,
    };
    pub const PANEL_PX: Self = Self::pixels(32.0);
    pub const WHEEL: Self = Self::pixels(58.0);

    const fn overlay(omega_0: f64) -> Self {
        Self {
            omega_0,
            pos_eps: 0.004,
            vel_eps: 0.24,
        }
    }

    const fn pixels(omega_0: f64) -> Self {
        Self {
            omega_0,
            pos_eps: 0.5,
            vel_eps: 30.0,
        }
    }
}

/// A spring whose position and velocity carry across changes of target.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpringValue {
    position: f64,
    velocity: f64,
    target: f64,
    spec: SpringSpec,
    last_ms: f64,
}

impl SpringValue {
    pub fn new(value: f64, spec: SpringSpec, now_ms: f64) -> Self {
        Self {
            position: value,
            velocity: 0.0,
            target: value,
            spec,
            last_ms: now_ms,
        }
    }

    pub fn position(&self) -> f64 {
        self.position
    }

    /// Returns velocity in value units per second.
    pub fn velocity(&self) -> f64 {
        self.velocity
    }

    pub fn is_animating(&self) -> bool {
        self.position != self.target || self.velocity != 0.0
    }

    pub fn snap(&mut self, value: f64) {
        self.position = value;
        self.target = value;
        self.velocity = 0.0;
    }

    /// Samples the old trajectory at the event time before changing its target.
    pub fn retarget(
        &mut self,
        target: f64,
        spec: SpringSpec,
        now_ms: f64,
        cause: MotionCause,
        reduced_motion: bool,
    ) {
        if reduced_motion || cause == MotionCause::Epistemic {
            self.last_ms = self.last_ms.max(now_ms);
            self.snap(target);
        } else {
            self.advance(now_ms);
            self.target = target;
        }
        self.spec = spec;
    }

    /// Advances to a monotonic frame timestamp and returns whether another frame is needed.
    pub fn advance(&mut self, now_ms: f64) -> bool {
        let now_ms = self.last_ms.max(now_ms);
        let dt = (now_ms - self.last_ms).min(64.0) / 1000.0;
        self.last_ms = now_ms;
        if dt > 0.0 && self.is_animating() {
            // For critical damping, displacement is (offset + slope * t) * exp(-omega * t).
            let omega = self.spec.omega_0;
            let offset = self.position - self.target;
            let slope = self.velocity + omega * offset;
            let decay = (-omega * dt).exp();
            let displacement = offset + slope * dt;
            self.position = self.target + displacement * decay;
            self.velocity = (slope - omega * displacement) * decay;
            if (self.position - self.target).abs() <= self.spec.pos_eps
                && self.velocity.abs() <= self.spec.vel_eps
            {
                self.snap(self.target);
            }
        }
        self.is_animating()
    }
}

#[derive(Debug)]
struct Presence<S> {
    spring: SpringValue,
    logically_open: bool,
    snapshot: S,
}

/// Read-only visual state. Exiting entries release input immediately and retain their snapshot.
#[derive(Debug)]
pub struct PresenceEntry<'a, S> {
    pub progress: f32,
    pub exiting: bool,
    pub logically_open: bool,
    pub snapshot: &'a S,
}

impl<S> PresenceEntry<'_, S> {
    /// Maps entrance progress to an offset of up to eight pixels.
    pub fn slide_px(&self, max_px: f32) -> f32 {
        max_px.clamp(0.0, 8.0) * (1.0 - self.progress)
    }

    /// Maps progress to a scale between a minimum of at least 0.98 and full size.
    pub fn scale(&self, min_scale: f32) -> f32 {
        let min_scale = min_scale.clamp(0.98, 1.0);
        min_scale + (1.0 - min_scale) * self.progress
    }
}

impl<S> Presence<S> {
    fn entry(&self) -> PresenceEntry<'_, S> {
        PresenceEntry {
            progress: self.spring.position().clamp(0.0, 1.0) as f32,
            exiting: !self.logically_open,
            logically_open: self.logically_open,
            snapshot: &self.snapshot,
        }
    }
}

/// Tracks logical visibility separately from the lifetime of each visual snapshot.
#[derive(Debug)]
pub struct PresenceTable<K: Eq + Hash + Clone, S> {
    entries: HashMap<K, Presence<S>, BuildHasherDefault<DefaultHasher>>,
}

impl<K: Eq + Hash + Clone, S> Default for PresenceTable<K, S> {
    fn default() -> Self {
        Self {
            entries: HashMap::default(),
        }
    }
}

impl<K: Eq + Hash + Clone, S> PresenceTable<K, S> {
    /// Opens one surface. An interactive reopen of the same anchor preserves its trajectory.
    pub fn open(
        &mut self,
        key: K,
        snapshot: S,
        spec: SpringSpec,
        now_ms: f64,
        cause: MotionCause,
        reduced_motion: bool,
    ) {
        let mut spring = self
            .entries
            .get(&key)
            .map_or_else(|| SpringValue::new(0.0, spec, now_ms), |entry| entry.spring);
        spring.retarget(1.0, spec, now_ms, cause, reduced_motion);
        self.entries.insert(
            key,
            Presence {
                spring,
                logically_open: true,
                snapshot,
            },
        );
    }

    /// Replaces an open entry's snapshot while preserving its spring state.
    pub fn update_snapshot(&mut self, key: &K, snapshot: S) -> bool {
        let Some(entry) = self.entries.get_mut(key) else {
            return false;
        };
        if !entry.logically_open {
            return false;
        }
        entry.snapshot = snapshot;
        true
    }

    /// Drops the previous anchor immediately, then opens a fresh entry for the same surface.
    pub fn replace_anchor(
        &mut self,
        key: K,
        snapshot: S,
        spec: SpringSpec,
        now_ms: f64,
        cause: MotionCause,
        reduced_motion: bool,
    ) {
        self.entries.remove(&key);
        self.open(key, snapshot, spec, now_ms, cause, reduced_motion);
    }

    /// Releases input now. An interactive exit keeps the most recent snapshot until it settles.
    pub fn close(
        &mut self,
        key: &K,
        exit_spec: SpringSpec,
        now_ms: f64,
        cause: MotionCause,
        reduced_motion: bool,
    ) {
        if let Some(entry) = self.entries.get_mut(key) {
            entry.logically_open = false;
            entry
                .spring
                .retarget(0.0, exit_spec, now_ms, cause, reduced_motion);
            if !entry.spring.is_animating() {
                self.entries.remove(key);
            }
        }
    }

    pub fn is_logically_open(&self, key: &K) -> bool {
        self.entries
            .get(key)
            .is_some_and(|entry| entry.logically_open)
    }

    pub fn get(&self, key: &K) -> Option<PresenceEntry<'_, S>> {
        self.entries.get(key).map(Presence::entry)
    }

    /// Iterates the visual snapshots, including exits, in unspecified order.
    pub fn entries(&self) -> impl Iterator<Item = (&K, PresenceEntry<'_, S>)> {
        self.entries.iter().map(|(key, entry)| (key, entry.entry()))
    }

    /// Advances visual lifetimes and returns whether another frame is needed.
    pub fn advance(&mut self, now_ms: f64) -> bool {
        let mut animating = false;
        self.entries.retain(|_, entry| {
            let active = entry.spring.advance(now_ms);
            animating |= active;
            active || entry.logically_open
        });
        animating
    }

    pub fn next_frame_needed(&self) -> bool {
        self.entries
            .values()
            .any(|entry| entry.spring.is_animating())
    }

    /// Finishes all entrances and discards all exits immediately.
    pub fn snap_all(&mut self) {
        self.entries.retain(|_, entry| {
            if !entry.logically_open {
                return false;
            }
            entry.spring.snap(1.0);
            true
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ENTER: SpringSpec = SpringSpec::OVERLAY;
    const EXIT: SpringSpec = SpringSpec::OVERLAY_EXIT;
    const LIVE: MotionCause = MotionCause::Interactive;

    #[test]
    fn spring_converges_monotonically_from_rest() {
        for (spec, target) in [
            (ENTER, 1.0),
            (EXIT, -1.0),
            (SpringSpec::PANEL_UNIT, 1.0),
            (SpringSpec::PANEL_PX, -350.0),
            (SpringSpec::WHEEL, 350.0),
        ] {
            let mut spring = SpringValue::new(0.0, spec, 0.0);
            spring.retarget(target, spec, 0.0, LIVE, false);
            let mut previous = 0.0;
            for step in 1..=60 {
                spring.advance(f64::from(step) * 8.0);
                let progress = spring.position() / target;
                assert!((previous..=1.0).contains(&progress));
                if step == 1 {
                    assert!((0.0..1.0).contains(&progress) && progress > 0.0);
                }
                previous = progress;
            }
            assert!(!spring.is_animating());
            assert_eq!(spring.position(), target);
            assert_eq!(spring.velocity(), 0.0);
        }
    }

    #[test]
    fn retarget_inherits_event_time_position_and_velocity() {
        let mut spring = SpringValue::new(0.0, ENTER, 0.0);
        spring.retarget(1.0, ENTER, 0.0, LIVE, false);
        let mut continuing = spring;
        continuing.advance(50.0);

        spring.retarget(0.0, EXIT, 50.0, LIVE, false);
        assert_eq!(spring.position(), continuing.position());
        assert_eq!(spring.velocity(), continuing.velocity());
        spring.advance(50.001);
        assert!((spring.position() - continuing.position()).abs() < 1e-4);
        assert!(spring.velocity() > 0.0);
        spring.advance(70.0);
        assert!(spring.velocity() < 0.0);
    }

    #[test]
    fn spring_presets_settle_at_the_expected_frame() {
        for (spec, target, frames) in [
            (ENTER, 1.0, 23),
            (EXIT, -1.0, 17),
            (SpringSpec::PANEL_UNIT, 1.0, 41),
            (SpringSpec::PANEL_PX, -350.0, 35),
            (SpringSpec::WHEEL, 200.0, 18),
        ] {
            let mut spring = SpringValue::new(0.0, spec, 0.0);
            spring.retarget(target, spec, 0.0, LIVE, false);
            for frame in 1..frames {
                assert!(
                    spring.advance(f64::from(frame) * 8.0),
                    "{spec:?} at {frame}"
                );
            }
            assert!(!spring.advance(f64::from(frames) * 8.0), "{spec:?}");
            assert_eq!(spring.position(), target);
            assert_eq!(spring.velocity(), 0.0);
        }
    }

    #[test]
    fn long_steps_are_capped_and_stale_frames_do_not_rewind() {
        let mut spring = SpringValue::new(0.0, ENTER, 0.0);
        spring.retarget(1.0, ENTER, 0.0, LIVE, false);
        let mut capped = spring;
        capped.advance(64.0);
        spring.advance(1000.0);
        spring.advance(900.0);
        assert_eq!(spring.position(), capped.position());
        assert_eq!(spring.velocity(), capped.velocity());
        spring.advance(1016.0);
        capped.advance(80.0);
        assert_eq!(spring.position(), capped.position());
    }

    #[test]
    fn epistemic_and_reduced_motion_snap_without_velocity() {
        assert_eq!(MotionCause::default(), MotionCause::Epistemic);
        for (cause, reduced) in [(MotionCause::default(), false), (LIVE, true)] {
            let mut spring = SpringValue::new(0.0, ENTER, 0.0);
            spring.retarget(1.0, ENTER, 0.0, LIVE, false);
            spring.advance(50.0);
            assert!(spring.velocity() > 0.0);
            spring.retarget(2.0, ENTER, 50.0, cause, reduced);
            assert_eq!(spring.position(), 2.0);
            assert_eq!(spring.velocity(), 0.0);
            assert!(!spring.is_animating());

            let mut table = PresenceTable::default();
            table.open(1, "snapshot", ENTER, 0.0, cause, reduced);
            assert_eq!(table.get(&1).map(|entry| entry.progress), Some(1.0));
            assert!(!table.next_frame_needed());
            table.close(&1, EXIT, 0.0, cause, reduced);
            assert!(table.get(&1).is_none());
            assert!(!table.next_frame_needed());
        }
    }

    #[test]
    fn presence_releases_hits_before_discarding_the_snapshot() {
        let mut table = PresenceTable::default();
        table.open(1, "first", ENTER, 0.0, MotionCause::Epistemic, false);
        assert!(table.update_snapshot(&1, "latest"));
        table.close(&1, EXIT, 0.0, LIVE, false);

        assert!(!table.is_logically_open(&1));
        assert_eq!(
            table
                .get(&1)
                .map(|e| (e.progress, e.exiting, e.logically_open, *e.snapshot)),
            Some((1.0, true, false, "latest")),
        );
        assert!(!table.update_snapshot(&1, "after closing"));
        assert_eq!(table.get(&1).map(|entry| *entry.snapshot), Some("latest"));
        assert!(table.next_frame_needed());
        for frame in 1..=18 {
            table.advance(f64::from(frame) * 16.0);
        }
        assert!(!table.advance(304.0));
        assert!(!table.next_frame_needed());
        assert!(table.get(&1).is_none());
    }

    #[test]
    fn presence_snapshot_update_preserves_the_running_spring() {
        let mut table = PresenceTable::default();
        assert!(!table.update_snapshot(&1, "missing"));
        table.open(1, "initial", ENTER, 0.0, LIVE, false);
        assert!(table.advance(50.0));
        let spring = table.entries.get(&1).map(|entry| entry.spring);
        assert!(table.update_snapshot(&1, "updated"));
        assert_eq!(table.get(&1).map(|entry| *entry.snapshot), Some("updated"));
        assert_eq!(table.entries.get(&1).map(|entry| entry.spring), spring);
        assert!(table.advance(58.0));
        assert_ne!(table.entries.get(&1).map(|entry| entry.spring), spring);
    }

    #[test]
    fn presence_snap_all_keeps_open_snapshots_and_discards_exits() {
        let mut table = PresenceTable::default();
        table.open(1, "entering", ENTER, 0.0, LIVE, false);
        table.open(2, "exiting", ENTER, 0.0, MotionCause::Epistemic, false);
        table.close(&2, EXIT, 0.0, LIVE, false);
        assert!(table.advance(40.0));

        table.snap_all();

        assert_eq!(
            table
                .get(&1)
                .map(|e| (e.progress, e.logically_open, *e.snapshot)),
            Some((1.0, true, "entering"))
        );
        assert!(table.get(&2).is_none());
        assert!(!table.next_frame_needed());
        assert!(!table.advance(10_000.0));
    }

    #[test]
    fn presence_reopens_at_current_progress_and_replaces_anchors_immediately() {
        let mut table = PresenceTable::default();
        table.open(1, "old anchor", ENTER, 0.0, MotionCause::Epistemic, false);
        table.close(&1, EXIT, 0.0, LIVE, false);
        assert!(table.advance(50.0));
        let progress = table.get(&1).map(|entry| entry.progress);
        assert!(progress.is_some_and(|value| value > 0.0 && value < 1.0));

        table.open(1, "same anchor", ENTER, 50.0, LIVE, false);
        assert_eq!(table.get(&1).map(|entry| entry.progress), progress);
        assert!(table.is_logically_open(&1));

        table.close(&1, EXIT, 50.0, LIVE, false);
        table.replace_anchor(1, "new anchor", ENTER, 50.0, LIVE, false);
        assert_eq!(
            table
                .entries()
                .map(|(key, e)| (*key, e.progress, *e.snapshot))
                .collect::<Vec<_>>(),
            vec![(1, 0.0, "new anchor")],
        );
        for frame in 1..=18 {
            table.advance(50.0 + f64::from(frame) * 16.0);
        }
        assert!(!table.next_frame_needed());
        assert_eq!(table.get(&1).map(|entry| entry.progress), Some(1.0));
    }
}
