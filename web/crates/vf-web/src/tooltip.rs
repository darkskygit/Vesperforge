use crate::ui::surface::{FloatKind, float};
use vf_gpui::layout::Rect;
use vf_gpui::motion::{MotionCause, SpringSpec, SpringValue};
use vf_gpui::scene::{FontWeight, LayerId, SceneBuilder};
use vf_gpui::text::TextMeasurer;

use crate::tokens::{Palette2026, RectExt, TypeRole, truncate_end};

pub const TOOLTIP_HOVER_DELAY_MS: u64 = 500;
pub const TOOLTIP_FOCUS_DELAY_MS: u64 = 800;
pub const TOOLTIP_GRACE_WINDOW_MS: u64 = 300;
pub const TOOLTIP_GAP_PX: f32 = 8.0;
pub const TOOLTIP_MAX_W: f32 = 240.0;
pub const TOOLTIP_PAD_X: f32 = 8.0;
pub const TOOLTIP_PAD_Y: f32 = 4.0;
const KEYCAP_RADIUS: f32 = 4.0;
const KEYCAP_PAD_X: f32 = 4.0;
const KEYCAP_GAP: f32 = 6.0;

#[derive(Clone, Debug, PartialEq)]
pub struct TooltipTarget {
    pub rect: Rect,
    pub label: String,
    pub keycap: Option<String>,
}

/// Global single-tooltip state machine.
///
/// Pointer dwell binds only to `hovered_hit_id` transitions so sub-pixel pointer jitter never
/// resets the 500 ms timer. Continuous grace windows (`<= 300 ms`) are tracked passively without
/// scheduling any timer.
#[derive(Clone, Debug, Default)]
pub struct TooltipState {
    hovered_hit_id: Option<String>,
    hover_started_ms: Option<u64>,
    hover_target: Option<TooltipTarget>,
    hover_immediate: bool,
    focus_id: Option<String>,
    focus_started_ms: Option<u64>,
    focus_target: Option<TooltipTarget>,
    last_closed_ms: Option<u64>,
    dismissed_hit_id: Option<String>,
}

fn fade_alpha(elapsed: u64, reduced_motion: bool) -> f32 {
    if reduced_motion { return 1.0; }
    let mut spring = SpringValue::new(0.0, SpringSpec::OVERLAY, 0.0);
    spring.retarget(1.0, SpringSpec::OVERLAY, 0.0, MotionCause::Interactive, false);
    // The analytic spring caps one advance to a frame interval. Three steps reach rest.
    for at in [64, 128, 192] {
        spring.advance(elapsed.min(at) as f64);
    }
    spring.position() as f32
}

impl TooltipState {
    fn hover_is_visible(&self, now_ms: u64) -> bool {
        let Some(started) = self.hover_started_ms else {
            return false;
        };
        if self.hover_target.is_none() {
            return false;
        }
        self.hover_immediate || now_ms.saturating_sub(started) >= TOOLTIP_HOVER_DELAY_MS
    }

    fn focus_is_visible(&self, now_ms: u64) -> bool {
        let Some(started) = self.focus_started_ms else {
            return false;
        };
        self.focus_target.is_some() && now_ms.saturating_sub(started) >= TOOLTIP_FOCUS_DELAY_MS
    }

    /// Updates pointer hover target. Repeated calls with the same `hit_id` keep the dwell timer,
    /// unless a target is newly supplied when `hover_started_ms` was cleared.
    pub fn on_hover_change(
        &mut self,
        hit_id: Option<&str>,
        target: Option<TooltipTarget>,
        now_ms: u64,
    ) {
        if hit_id.is_some() && hit_id == self.dismissed_hit_id.as_deref() {
            return;
        }
        if hit_id != self.dismissed_hit_id.as_deref() {
            self.dismissed_hit_id = None;
        }
        if hit_id == self.hovered_hit_id.as_deref() {
            if let Some(target) = target {
                self.hover_target = Some(target);
                if self.hover_started_ms.is_none() {
                    let within_grace = self
                        .last_closed_ms
                        .is_some_and(|closed| now_ms.saturating_sub(closed) <= TOOLTIP_GRACE_WINDOW_MS);
                    self.hover_started_ms = Some(now_ms);
                    self.hover_immediate = within_grace;
                }
            }
            return;
        }

        if self.hover_is_visible(now_ms) {
            self.last_closed_ms = Some(now_ms);
        }

        self.hovered_hit_id = hit_id.map(ToOwned::to_owned);
        if hit_id.is_some()
            && let Some(target) = target
        {
            let within_grace = self
                .last_closed_ms
                .is_some_and(|closed| now_ms.saturating_sub(closed) <= TOOLTIP_GRACE_WINDOW_MS);
            self.hover_target = Some(target);
            self.hover_started_ms = Some(now_ms);
            self.hover_immediate = within_grace;
        } else {
            self.hover_target = None;
            self.hover_started_ms = None;
            self.hover_immediate = false;
        }
    }

    /// Immediately dismisses any active hover or focus tooltip.
    pub fn dismiss(&mut self, now_ms: u64) {
        if self.hover_is_visible(now_ms) || self.focus_is_visible(now_ms) {
            self.last_closed_ms = Some(now_ms);
        }
        self.dismissed_hit_id = self.hovered_hit_id.clone();
        self.hover_target = None;
        self.hover_started_ms = None;
        self.hover_immediate = false;
        self.focus_id = None;
        self.focus_started_ms = None;
        self.focus_target = None;
    }

    /// Refreshes active tooltip anchor rectangles from the latest rendered frame.
    pub fn sync_anchor_from_frame(&mut self, frame: &vf_gpui::scene::SceneFrame) {
        if let Some(hit_id) = self.hovered_hit_id.as_deref()
            && let Some(target) = self.hover_target.as_mut()
            && let Some(region) = frame.hit_regions.iter().rev().find(|r| r.id == hit_id)
        {
            target.rect = region.rect;
        }
        if let Some(focus_id) = self.focus_id.as_deref()
            && let Some(target) = self.focus_target.as_mut()
            && let Some(region) = frame.hit_regions.iter().rev().find(|r| r.id == focus_id)
        {
            target.rect = region.rect;
        }
    }

    /// Updates keyboard-navigation focus target. Programmatic focus and `#vf-composer` never arm
    /// the 800 ms focus tooltip timer.
    pub fn on_focus_visible(
        &mut self,
        focus_id: Option<&str>,
        target: Option<TooltipTarget>,
        is_keyboard_nav: bool,
        is_composer: bool,
        now_ms: u64,
    ) {
        if !is_keyboard_nav || is_composer || focus_id.is_none() || target.is_none() {
            if self.focus_is_visible(now_ms) {
                self.last_closed_ms = Some(now_ms);
            }
            self.focus_id = None;
            self.focus_started_ms = None;
            self.focus_target = None;
            return;
        }

        if focus_id == self.focus_id.as_deref() {
            if target.is_some() {
                self.focus_target = target;
            }
            return;
        }

        if self.focus_is_visible(now_ms) {
            self.last_closed_ms = Some(now_ms);
        }
        self.focus_id = focus_id.map(ToOwned::to_owned);
        self.focus_started_ms = Some(now_ms);
        self.focus_target = target;
    }

    /// Returns the next timer delay in milliseconds, or `None` when resting or inactive.
    pub fn next_timer_ms(&self, now_ms: u64, reduced_motion: bool) -> Option<u64> {
        let mut next: Option<u64> = None;
        let mut at = |d: u64| {
            next = Some(next.map_or(d, |c| c.min(d)));
        };

        if self.hover_target.is_some()
            && let Some(started) = self.hover_started_ms
        {
            let elapsed = now_ms.saturating_sub(started);
            if !self.hover_immediate {
                if elapsed < TOOLTIP_HOVER_DELAY_MS {
                    at(TOOLTIP_HOVER_DELAY_MS - elapsed);
                } else if fade_alpha(elapsed - TOOLTIP_HOVER_DELAY_MS, reduced_motion) < 1.0 {
                    at(16);
                }
            }
        }

        if self.focus_target.is_some()
            && let Some(started) = self.focus_started_ms
        {
            let elapsed = now_ms.saturating_sub(started);
            if elapsed < TOOLTIP_FOCUS_DELAY_MS {
                at(TOOLTIP_FOCUS_DELAY_MS - elapsed);
            } else if fade_alpha(elapsed - TOOLTIP_FOCUS_DELAY_MS, reduced_motion) < 1.0 {
                at(16);
            }
        }

        next
    }

    /// Returns the active tooltip target and opacity `0.0..=1.0` when visible.
    pub fn active_render(&self, now_ms: u64, reduced_motion: bool) -> Option<(&TooltipTarget, f32)> {
        if let Some(target) = self.hover_target.as_ref()
            && let Some(started) = self.hover_started_ms
        {
            let elapsed = now_ms.saturating_sub(started);
            if self.hover_immediate { return Some((target, 1.0)); }
            if elapsed >= TOOLTIP_HOVER_DELAY_MS {
                return Some((target, fade_alpha(elapsed - TOOLTIP_HOVER_DELAY_MS, reduced_motion)));
            }
        }

        if let Some(target) = self.focus_target.as_ref()
            && let Some(started) = self.focus_started_ms
        {
            let elapsed = now_ms.saturating_sub(started);
            if elapsed >= TOOLTIP_FOCUS_DELAY_MS {
                return Some((target, fade_alpha(elapsed - TOOLTIP_FOCUS_DELAY_MS, reduced_motion)));
            }
        }

        None
    }
}

/// Renders the active tooltip strictly on `LayerId::Overlay` at 8 px above (or below) `target`.
pub(crate) fn render_tooltip(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    viewport: Rect,
    target: &TooltipTarget,
    alpha: f32,
    plates: &mut crate::ui::surface::Plates,
) {
    if alpha <= 0.001 || target.label.is_empty() {
        return;
    }
    let prev_layer = scene.layer();
    scene.set_layer(LayerId::Overlay);

    let meta_tm = TypeRole::Meta.metrics();
    let kbd_tm = TypeRole::mono_meta();
    let keycap_w = target.keycap.as_deref().map_or(0.0, |kbd| {
        measurer.measure_width(kbd, kbd_tm.size, true) + KEYCAP_PAD_X * 2.0 + KEYCAP_GAP
    });
    let max_label_w = (TOOLTIP_MAX_W - TOOLTIP_PAD_X * 2.0 - keycap_w).max(24.0);
    let label_text = truncate_end(measurer, &target.label, meta_tm.size, false, max_label_w);
    let label_w = measurer.measure_width(&label_text, meta_tm.size, false);
    let box_w = (TOOLTIP_PAD_X * 2.0 + label_w + keycap_w).min(TOOLTIP_MAX_W);
    let box_h = meta_tm.line_height + TOOLTIP_PAD_Y * 2.0;

    let min_x = viewport.x + TOOLTIP_GAP_PX;
    let max_x = (viewport.right() - TOOLTIP_GAP_PX - box_w).max(min_x);
    let box_x = (target.rect.x + (target.rect.w - box_w) * 0.5).clamp(min_x, max_x);

    let above_y = target.rect.y - TOOLTIP_GAP_PX - box_h;
    let box_y = if above_y >= viewport.y + 4.0 {
        above_y
    } else {
        target.rect.bottom() + TOOLTIP_GAP_PX
    };
    let box_rect = Rect::new(box_x, box_y, box_w, box_h);

    let pushed_layer = if alpha < 0.999 {
        let origin = (box_rect.x + box_rect.w * 0.5, box_rect.y + box_rect.h * 0.5);
        scene.push_layer(alpha, 1.0, origin, (0.0, 0.0));
        true
    } else {
        false
    };

    let depth = plates.float_depth(box_rect);
    float(scene, pal, box_rect, FloatKind::Tooltip, depth, plates);

    let text_x = box_rect.x + TOOLTIP_PAD_X;
    let text_y = box_rect.y + TOOLTIP_PAD_Y;
    scene.text(
        text_x,
        text_y,
        label_text,
        pal.fg1,
        meta_tm.size,
        meta_tm.line_height,
        false,
        FontWeight::Regular,
        false,
        Some(max_label_w),
    );

    if let Some(kbd) = target.keycap.as_deref() {
        let kbd_text_w = measurer.measure_width(kbd, kbd_tm.size, true);
        let badge_w = kbd_text_w + KEYCAP_PAD_X * 2.0;
        let badge_x = box_rect.right() - TOOLTIP_PAD_X - badge_w;
        let badge_rect = Rect::new(badge_x, box_rect.y + 3.0, badge_w, box_rect.h - 6.0);
        scene.fill_rect(badge_rect, pal.well, KEYCAP_RADIUS);
        scene.stroke_rect(badge_rect, pal.line, 1.0, KEYCAP_RADIUS, false);
        scene.text(
            badge_rect.x + KEYCAP_PAD_X,
            text_y,
            kbd,
            pal.fg2,
            kbd_tm.size,
            kbd_tm.line_height,
            true,
            FontWeight::Regular,
            false,
            None,
        );
    }

    if pushed_layer {
        scene.pop_layer();
    }
    scene.set_layer(prev_layer);
}

#[cfg(test)]
mod tests {
    use super::*;
    use vf_gpui::theme::ThemeMode;

    struct FixedMeasurer;

    impl TextMeasurer for FixedMeasurer {
        fn measure_width(&self, text: &str, size: f32, _mono: bool) -> f32 {
            text.chars().count() as f32 * size * 0.55
        }

        fn measure_weighted(&self, text: &str, size: f32, mono: bool, _weight: FontWeight) -> f32 {
            self.measure_width(text, size, mono)
        }
    }

    fn sample_target(x: f32, y: f32) -> TooltipTarget {
        TooltipTarget {
            rect: Rect::new(x, y, 28.0, 28.0),
            label: "Unload model".to_owned(),
            keycap: Some("U".to_owned()),
        }
    }

    #[test]
    fn hover_timer_three_states_and_jitter_stability() {
        let mut tip = TooltipState::default();
        tip.on_hover_change(Some("btn:unload"), Some(sample_target(100.0, 200.0)), 1_000);

        assert_eq!(tip.next_timer_ms(1_000, false), Some(500));
        assert_eq!(tip.next_timer_ms(1_250, false), Some(250));
        assert!(tip.active_render(1_499, false).is_none());

        // Sub-pixel jitter on the same hovered_hit_id must not reset the 500 ms timer.
        tip.on_hover_change(Some("btn:unload"), Some(sample_target(100.5, 200.5)), 1_300);
        assert_eq!(tip.next_timer_ms(1_300, false), Some(200));

        // The spring fades in after the dwell threshold.
        assert_eq!(tip.next_timer_ms(1_500, false), Some(16));
        assert_eq!(tip.next_timer_ms(1_560, false), Some(16));
        let Some((_, mid_alpha)) = tip.active_render(1_560, false) else {
            panic!("expected visible tooltip during fade-in");
        };
        assert!((0.65..0.8).contains(&mid_alpha));

        // Settled hover has no frame timer.
        assert_eq!(tip.next_timer_ms(1_700, false), None);
        assert_eq!(tip.next_timer_ms(2_000, false), None);
        let Some((_, full_alpha)) = tip.active_render(1_700, false) else {
            panic!("expected visible tooltip at rest");
        };
        assert!((full_alpha - 1.0).abs() < 1e-6);
    }

    #[test]
    fn grace_window_schedules_no_timer_and_shows_within_300ms() {
        let mut tip = TooltipState::default();
        tip.on_hover_change(Some("btn:a"), Some(sample_target(100.0, 200.0)), 1_000);
        assert!(tip.active_render(1_650, false).is_some());

        // Leaving must not arm any 300 ms timer.
        tip.on_hover_change(None, None, 1_700);
        assert_eq!(tip.next_timer_ms(1_700, false), None);
        assert_eq!(tip.next_timer_ms(1_850, false), None);

        // Moving to a new target 250 ms later shows immediately.
        tip.on_hover_change(Some("btn:b"), Some(sample_target(140.0, 200.0)), 1_950);
        let Some((target, alpha)) = tip.active_render(1_950, false) else {
            panic!("expected immediate tooltip within 300 ms grace window");
        };
        assert_eq!(target.rect.x, 140.0);
        assert_eq!(alpha, 1.0);
        assert_eq!(tip.next_timer_ms(1_950, false), None);
        assert_eq!(tip.next_timer_ms(2_070, false), None);
    }

    #[test]
    fn reduced_motion_and_keyboard_focus_invariants() {
        let mut tip = TooltipState::default();
        // Programmatic focus and #vf-composer never arm the 800 ms timer.
        tip.on_focus_visible(Some("btn:a"), Some(sample_target(100.0, 200.0)), false, false, 100);
        assert_eq!(tip.next_timer_ms(100, false), None);
        tip.on_focus_visible(Some("vf-composer"), Some(sample_target(100.0, 200.0)), true, true, 100);
        assert_eq!(tip.next_timer_ms(100, false), None);

        // Keyboard-nav focus arms 800 ms timer and reduced_motion snaps at 800 ms.
        tip.on_focus_visible(Some("btn:a"), Some(sample_target(100.0, 200.0)), true, false, 100);
        assert_eq!(tip.next_timer_ms(100, true), Some(800));
        assert!(tip.active_render(899, true).is_none());
        assert_eq!(tip.next_timer_ms(900, true), None);
        let Some((_, alpha)) = tip.active_render(900, true) else {
            panic!("expected focus tooltip at 800 ms");
        };
        assert!((alpha - 1.0).abs() < 1e-6);
    }

    #[test]
    fn tooltip_renders_exclusively_on_overlay_layer() {
        let pal = Palette2026::for_mode(ThemeMode::Dark);
        let mut scene = SceneBuilder::new(1280.0, 800.0, 1.0);
        let target = sample_target(100.0, 200.0);
        render_tooltip(
            &mut scene,
            &pal,
            &FixedMeasurer,
            Rect::new(0.0, 0.0, 1280.0, 800.0),
            &target,
            1.0,
            &mut crate::ui::surface::Plates::default(),
        );
        let frame = scene.finish();
        assert!(frame.commands.is_empty(), "tooltip must not draw on Content layer");
        assert!(!frame.overlay.is_empty(), "tooltip must draw on Overlay layer");
    }

    #[test]
    fn tooltip_uses_nested_fill_only_where_it_overlaps_a_visible_surface() {
        use crate::ui::surface::{FloatKind, FloatDepth, Plates};
        use vf_gpui::scene::DrawCommand;

        let pal = Palette2026::dark();
        let mut scene = SceneBuilder::new(800.0, 600.0, 1.0);
        let viewport = Rect::new(0.0, 0.0, 800.0, 600.0);
        let mut plates = Plates::default();
        scene.push_layer(1.0, 1.0, (0.0, 0.0), (0.0, 150.0));
        scene.push_clip(Rect::new(0.0, 0.0, 270.0, 60.0));
        float(&mut scene, &pal, Rect::new(40.0, 0.0, 600.0, 80.0),
            FloatKind::Menu, FloatDepth::Base, &mut plates);
        scene.pop_clip();
        scene.pop_layer();
        for x in [100.0, 500.0] {
            render_tooltip(&mut scene, &pal, &FixedMeasurer, viewport, &sample_target(x, 200.0), 1.0, &mut plates);
        }

        let fills: Vec<_> = scene.finish().overlay.into_iter().filter_map(|cmd| match cmd {
            DrawCommand::FillRect { color, .. } if color == pal.float.to_css() || color == pal.float_2.to_css() => Some(color),
            _ => None,
        }).collect();
        assert_eq!(fills, [pal.float_2.to_css(), pal.float.to_css()]);
    }

    #[test]
    fn render_tooltip_restores_layer_and_hover_wait_keeps_focus_tooltip() {
        let pal = Palette2026::for_mode(ThemeMode::Dark);
        let mut scene = SceneBuilder::new(1280.0, 800.0, 1.0);
        assert_eq!(scene.layer(), LayerId::Content);
        render_tooltip(
            &mut scene,
            &pal,
            &FixedMeasurer,
            Rect::new(0.0, 0.0, 1280.0, 800.0),
            &sample_target(100.0, 200.0),
            1.0,
            &mut crate::ui::surface::Plates::default(),
        );
        assert_eq!(scene.layer(), LayerId::Content);

        let mut tip = TooltipState::default();
        tip.on_focus_visible(Some("btn:focus"), Some(sample_target(40.0, 200.0)), true, false, 100);
        assert!(tip.active_render(900, true).is_some());
        // Entering a hover target for < 500 ms must not hide the already-visible focus tooltip.
        tip.on_hover_change(Some("btn:other"), Some(sample_target(100.0, 200.0)), 950);
        let Some((shown, _)) = tip.active_render(1_000, true) else {
            panic!("focus tooltip should remain visible while hover is < 500 ms");
        };
        assert_eq!(shown.rect.x, 40.0);

        tip.dismiss(1_050);
        assert!(tip.active_render(1_050, true).is_none());
    }
}

