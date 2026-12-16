use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, ICON_STROKE, IconId, SceneBuilder};
use vf_gpui::text::TextMeasurer;
use vf_gpui::theme::{Color, ThemeMode, ThemeTokenStore};

use crate::tokens::{Palette2026, R_CHIP, TypeRole, pointer_size};

use super::hit;

use super::surface::FloatDepth;

#[derive(Clone, Copy)]
pub(crate) enum ControlSurface {
    Paper,
    Float(FloatDepth),
}

impl ControlSurface {
    fn color(self, pal: &Palette2026) -> Color {
        match self {
            Self::Paper => pal.bg1,
            Self::Float(depth) => depth.color(pal),
        }
    }
}

const SEG_H: f32 = 22.0;
const SEG_PAD_X: f32 = 9.0;

/// Width of a segmented control with `labels`.
pub fn segmented_width(measurer: &dyn TextMeasurer, labels: &[&str]) -> f32 {
    segmented_width_for_pointer(measurer, labels, false)
}

pub(crate) fn segmented_width_for_pointer(measurer: &dyn TextMeasurer, labels: &[&str], touch: bool) -> f32 {
    4.0 + labels
        .iter()
        .take(4)
        .map(|label| segment_width(measurer, label, touch))
        .sum::<f32>()
}

fn segment_width(measurer: &dyn TextMeasurer, label: &str, touch: bool) -> f32 {
    let tm = TypeRole::Meta.metrics();
    let width = measurer.measure_weighted(label, tm.size, false, FontWeight::Medium) + 2.0 * SEG_PAD_X;
    pointer_size(width, touch)
}

/// A neutral segmented control whose right edge is `right` and center is `cy`. `selected` is
/// the index of the chosen segment, fractional while the thumb slides. Each segment is a hit
/// region with `action` and its payload.
#[allow(clippy::too_many_arguments)]
pub(crate) fn segmented(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    surface: ControlSurface,
    measurer: &dyn TextMeasurer,
    right: f32,
    cy: f32,
    segments: &[(&str, &str)],
    chosen: usize,
    selected: f32,
    action: &str,
) {
    segmented_for_pointer(scene, pal, surface, measurer, right, cy, segments, chosen, selected, action, false);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn segmented_for_pointer(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    surface: ControlSurface,
    measurer: &dyn TextMeasurer,
    right: f32,
    cy: f32,
    segments: &[(&str, &str)],
    chosen: usize,
    selected: f32,
    action: &str,
    touch: bool,
) {
    let tm = TypeRole::Meta.metrics();
    let segments = &segments[..segments.len().min(4)];
    let labels: Vec<&str> = segments.iter().map(|(l, _)| *l).collect();
    let w = segmented_width_for_pointer(measurer, &labels, touch);
    let track = Rect::new(right - w, cy - SEG_H * 0.5, w, SEG_H);
    let well = match surface {
        ControlSurface::Paper => pal.page_segmented_well,
        ControlSurface::Float(_) => pal.control_well,
    };
    scene.fill_rect(track, well, R_CHIP);
    let mut cells = Vec::with_capacity(segments.len());
    let mut x = track.x + 2.0;
    for label in &labels {
        let sw = segment_width(measurer, label, touch);
        cells.push(Rect::new(x, track.y, sw, SEG_H));
        x += sw;
    }
    // The thumb slides between the cells it sits between.
    let lo = (selected.floor().max(0.0) as usize).min(cells.len().saturating_sub(1));
    let hi = (lo + 1).min(cells.len().saturating_sub(1));
    let t = (selected - lo as f32).clamp(0.0, 1.0);
    if let (Some(a), Some(b)) = (cells.get(lo), cells.get(hi)) {
        let thumb = Rect::new(a.x + (b.x - a.x) * t, track.y + 2.0, a.w + (b.w - a.w) * t, SEG_H - 4.0);
        scene.fill_rect(thumb, surface.color(pal), R_CHIP - 2.0);
        scene.stroke_rect(thumb, pal.line2, 1.0, R_CHIP - 2.0, false);
    }
    for (i, ((label, payload), cell)) in segments.iter().zip(&cells).enumerate() {
        let id = format!("{action}:{payload}");
        let hover = scene.motion(&id).hover;
        scene.mark_hit_styled(&id);
        let fg = if i == chosen {
            pal.fg1
        } else {
            pal.fg1.mix(pal.fg2, hover)
        };
        let lw = measurer.measure_weighted(label, tm.size, false, FontWeight::Medium);
        scene.text(
            cell.x + (cell.w - lw) * 0.5,
            cy - tm.line_height * 0.5,
            *label,
            fg,
            tm.size,
            tm.line_height,
            false,
            FontWeight::Medium,
            false,
            None,
        );
        let hit_h = pointer_size(cell.h, touch);
        hit(scene, Rect::new(cell.x, cy - hit_h * 0.5, cell.w, hit_h), action, *payload);
    }
}

pub const SWITCH_W: f32 = 28.0;
pub const SWITCH_H: f32 = 16.0;

/// A neutral switch whose right edge is `right` and center is `cy`. `on` runs from `0.0` (off)
/// to `1.0` (on) while the knob slides.
pub(crate) fn switch(scene: &mut SceneBuilder, pal: &Palette2026, surface: ControlSurface, right: f32, cy: f32, on: f32, opacity: f32) {
    let on = on.clamp(0.0, 1.0);
    let track = Rect::new(right - SWITCH_W, cy - SWITCH_H * 0.5, SWITCH_W, SWITCH_H);
    scene.fill_rect(track, pal.control_well.faded(opacity), SWITCH_H * 0.5);
    if on > 0.0 {
        scene.fill_rect(track, pal.fg1.faded(on * opacity), SWITCH_H * 0.5);
    }
    if on < 1.0 {
        scene.stroke_rect(track, pal.line2.faded((1.0 - on) * opacity), 1.0, SWITCH_H * 0.5, false);
    }
    let knob_x = track.x + 2.0 + (SWITCH_W - 16.0) * on;
    let knob = Rect::new(knob_x, track.y + 2.0, 12.0, 12.0);
    scene.fill_rect(knob, pal.bg1.mix(surface.color(pal), on).faded(opacity), R_CHIP);
    if on < 1.0 {
        scene.stroke_rect(knob, pal.line2.faded((1.0 - on) * opacity), 1.0, R_CHIP, false);
    }
}

pub fn checkbox(scene: &mut SceneBuilder, theme: &ThemeTokenStore, mode: ThemeMode, rect: Rect, checked: bool, disabled: bool) {
    let outline = if mode == ThemeMode::Dark {
        theme.color(mode, "ink").faded(0.6)
    } else {
        theme.color(mode, "ink-3")
    };
    let a = if disabled { 0.5 } else { 1.0 };
    if checked {
        scene.fill_rect(rect, theme.color(mode, "accent").faded(a), R_CHIP - 2.0);
        scene.icon(
            IconId::Check,
            Rect::new(rect.x + 2.0, rect.y + 2.0, rect.w - 4.0, rect.h - 4.0),
            theme.color(mode, "on-accent").faded(a),
            ICON_STROKE,
        );
    } else {
        scene.stroke_rect(rect, outline.faded(a), 1.0, R_CHIP - 2.0, false);
    }
}

pub(crate) fn radio(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, checked: bool) {
    scene.stroke_rect(rect, pal.fg3, 1.0, rect.w * 0.5, false);
    if checked {
        let center = rect.inset(4.0, 4.0);
        scene.fill_rect(center, pal.accent, center.w * 0.5);
    }
}

pub(crate) fn option_checkbox(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, checked: bool) {
    let radius = R_CHIP - 3.0;
    if checked {
        scene.fill_rect(rect, pal.accent_bg, radius);
        scene.icon(IconId::Check, Rect::new(rect.x + 2.0, rect.y + 2.0, rect.w - 4.0, rect.h - 4.0),
            Color::rgb(255, 255, 255), ICON_STROKE);
    } else {
        scene.stroke_rect(rect, pal.line2, 1.0, radius, false);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vf_gpui::{scene::DrawCommand, text::CachedTextMeasurer};

    #[test]
    fn page_segmented_track_contrasts_with_both_backgrounds() {
        for pal in [Palette2026::light(), Palette2026::dark()] {
            let mut scene = SceneBuilder::new(200.0, 50.0, 2.0);
            segmented(&mut scene, &pal, ControlSurface::Paper, &CachedTextMeasurer::new(),
                190.0, 25.0, &[("All", "all"), ("Active", "active")], 0, 0.0, "test");
            let well = pal.page_segmented_well;
            assert!(matches!(scene.finish().commands.first(), Some(DrawCommand::FillRect { rect, color, .. })
                if rect.h == SEG_H && *color == well.to_css()));
            let alpha = (f32::from(well.a) * 100.0 / 255.0).round() / 100.0;
            for bg in [pal.bg1, pal.bg2] {
                let ratio = well.mix(bg, alpha).contrast_ratio(bg);
                assert!(ratio >= 1.10, "{} track contrast is {ratio:.3}", bg.to_hex());
            }
        }
    }
}
