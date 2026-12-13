use vf_gpui::layout::Rect;

use crate::tokens::{M_ENTER, M_EXIT, RectExt};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct DeckTrayRects {
    pub queue: Option<Rect>,
    pub attachments: Option<Rect>,
}

#[derive(Clone, Debug, Default)]
struct SlotHeightTween {
    from_h: f32,
    target_h: f32,
    start_ms: Option<u64>,
    dur_ms: u64,
}

impl SlotHeightTween {
    fn ease_out_cubic(t: f32) -> f32 {
        let t = t.clamp(0.0, 1.0);
        1.0 - (1.0 - t) * (1.0 - t) * (1.0 - t)
    }

    fn smoothstep(t: f32) -> f32 {
        let t = t.clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }

    fn height(&self, now_ms: u64, reduced_motion: bool) -> f32 {
        if reduced_motion {
            return self.target_h;
        }
        let Some(start) = self.start_ms else {
            return self.target_h;
        };
        let elapsed = now_ms.saturating_sub(start);
        if self.dur_ms == 0 || elapsed >= self.dur_ms {
            return self.target_h;
        }
        let t = elapsed as f32 / self.dur_ms as f32;
        let eased = if self.target_h >= self.from_h {
            Self::ease_out_cubic(t)
        } else {
            Self::smoothstep(t)
        };
        self.from_h + (self.target_h - self.from_h) * eased
    }

    fn sync(&mut self, next_target: f32, now_ms: u64, reduced_motion: bool) -> f32 {
        let next_target = next_target.max(0.0);
        if (next_target - self.target_h).abs() > 0.01 {
            let cur = self.height(now_ms, reduced_motion);
            self.from_h = cur;
            self.target_h = next_target;
            self.dur_ms = if next_target >= cur { M_ENTER } else { M_EXIT };
            self.start_ms = if reduced_motion || self.dur_ms == 0 || (next_target - cur).abs() < 0.01 {
                None
            } else {
                Some(now_ms)
            };
        }
        let h = self.height(now_ms, reduced_motion);
        if self
            .start_ms
            .is_some_and(|start| now_ms.saturating_sub(start) >= self.dur_ms)
        {
            self.start_ms = None;
            self.from_h = self.target_h;
        }
        if h <= 0.001 && self.target_h == 0.0 {
            0.0
        } else {
            h
        }
    }

    fn is_animating(&self, now_ms: u64, reduced_motion: bool) -> bool {
        if reduced_motion || self.dur_ms == 0 {
            return false;
        }
        self.start_ms
            .is_some_and(|start| now_ms.saturating_sub(start) < self.dur_ms)
    }
}

/// Pure slot geometry container sitting between the Pulse Bar and `#vf-composer`.
///
/// Tweens slot height changes (`M_ENTER` on growth, `M_EXIT` on shrink) and expands `deck_rect.y`
/// upward while keeping `deck_rect.bottom()` fixed so `#vf-composer` never shifts.
#[derive(Clone, Debug, Default)]
pub struct DeckTrayState {
    queue: SlotHeightTween,
    attachments: SlotHeightTween,
    reduced_motion: bool,
}

impl DeckTrayState {
    pub fn set_reduced_motion(&mut self, reduced: bool) {
        self.reduced_motion = reduced;
    }

    /// Synchronizes slot target heights and advances height tweens.
    /// Returns `(queue_h, attachments_h)` for the current frame.
    pub fn sync(&mut self, queue_h: f32, attachments_h: f32, now_ms: u64) -> (f32, f32) {
        let q = self.queue.sync(queue_h, now_ms, self.reduced_motion);
        let a = self
            .attachments
            .sync(attachments_h, now_ms, self.reduced_motion);
        (q, a)
    }

    /// Returns the total tray height at `now_ms`. Strictly `0.0` when empty.
    pub fn total_height(&self, now_ms: u64) -> f32 {
        let q = self.queue.height(now_ms, self.reduced_motion);
        let a = self.attachments.height(now_ms, self.reduced_motion);
        let sum = (if q > 0.001 { q } else { 0.0 }) + (if a > 0.001 { a } else { 0.0 });
        if sum <= 0.001 { 0.0 } else { sum }
    }

    pub fn is_animating(&self, now_ms: u64) -> bool {
        self.queue.is_animating(now_ms, self.reduced_motion)
            || self.attachments.is_animating(now_ms, self.reduced_motion)
    }

    /// Pushes `deck_rect.y` upward by `tray_h` and grows `deck_rect.h` by `tray_h`, keeping
    /// `deck_rect.bottom()` unchanged.
    pub fn apply_to_deck_rect(deck_rect: Rect, tray_h: f32) -> Rect {
        if tray_h <= 0.0 {
            return deck_rect;
        }
        Rect::new(
            deck_rect.x,
            deck_rect.y - tray_h,
            deck_rect.w,
            deck_rect.h + tray_h,
        )
    }

    /// Computes ordered slot rectangles (queue above attachments) between the Pulse Bar and
    /// `#vf-composer`.
    pub fn slot_rects(
        deck_rect: Rect,
        pulse_h: f32,
        queue_h: f32,
        attachments_h: f32,
    ) -> DeckTrayRects {
        let mut y = deck_rect.y + pulse_h.max(0.0);
        let max_bottom = deck_rect.bottom();
        let queue = if queue_h > 0.0 && y < max_bottom {
            let h = queue_h.min(max_bottom - y);
            let rect = Rect::new(deck_rect.x, y, deck_rect.w, h);
            y += h;
            Some(rect)
        } else {
            None
        };
        let attachments = if attachments_h > 0.0 && y < max_bottom {
            let h = attachments_h.min(max_bottom - y);
            Some(Rect::new(deck_rect.x, y, deck_rect.w, h))
        } else {
            None
        };
        DeckTrayRects { queue, attachments }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_tray_has_zero_height_and_preserves_deck_rect() {
        let mut tray = DeckTrayState::default();
        let (q, a) = tray.sync(0.0, 0.0, 1_000);
        assert_eq!(q, 0.0);
        assert_eq!(a, 0.0);
        assert_eq!(tray.total_height(1_000), 0.0);
        assert!(!tray.is_animating(1_000));

        let base = Rect::new(200.0, 600.0, 760.0, 82.0);
        assert_eq!(DeckTrayState::apply_to_deck_rect(base, 0.0), base);
    }

    #[test]
    fn nonempty_tray_grows_upward_keeping_bottom_fixed_and_orders_slots() {
        let mut tray = DeckTrayState::default();
        tray.set_reduced_motion(true);
        let (q, a) = tray.sync(36.0, 52.0, 1_000);
        assert_eq!(q, 36.0);
        assert_eq!(a, 52.0);
        let total = tray.total_height(1_000);
        assert_eq!(total, 88.0);

        let base = Rect::new(200.0, 600.0, 760.0, 82.0);
        let expanded = DeckTrayState::apply_to_deck_rect(base, total);
        assert_eq!(expanded.x, base.x);
        assert_eq!(expanded.w, base.w);
        assert_eq!(expanded.y, base.y - 88.0);
        assert_eq!(expanded.h, base.h + 88.0);
        assert_eq!(expanded.bottom(), base.bottom());

        let slots = DeckTrayState::slot_rects(expanded, 28.0, q, a);
        let Some(qr) = slots.queue else {
            panic!("expected queue slot rect");
        };
        let Some(ar) = slots.attachments else {
            panic!("expected attachments slot rect");
        };
        assert_eq!(qr.y, expanded.y + 28.0);
        assert_eq!(qr.h, 36.0);
        assert_eq!(ar.y, qr.bottom());
        assert_eq!(ar.h, 52.0);
    }

    #[test]
    fn tray_tweens_height_growth_and_shrink_smoothly_and_settles() {
        let mut tray = DeckTrayState::default();
        let (q0, _) = tray.sync(36.0, 0.0, 1_000);
        assert_eq!(q0, 0.0);
        assert!(tray.is_animating(1_080));

        // Grow from 1 row (36) to 3 rows (84) mid-flight or after settling.
        let (q1, _) = tray.sync(36.0, 0.0, 1_160);
        assert!((q1 - 36.0).abs() < 1e-4);
        assert!(!tray.is_animating(1_160));

        let (q2, _) = tray.sync(84.0, 0.0, 1_200);
        assert!((q2 - 36.0).abs() < 1e-4);
        assert!(tray.is_animating(1_280));
        let mid = tray.total_height(1_280);
        assert!(mid > 36.0 && mid < 84.0);

        let (q3, _) = tray.sync(84.0, 0.0, 1_360);
        assert!((q3 - 84.0).abs() < 1e-4);
        assert!(!tray.is_animating(1_360));
    }
}
