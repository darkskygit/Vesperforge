//! The solid floating menu shared by the host menu, the session row menu and the Deck menus,
//! with its neutral segmented control and switch.

use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, SceneBuilder};
use vf_gpui::text::TextMeasurer;
use vf_gpui::theme::{Color, ThemeMode};

use crate::tokens::{Palette2026, R_CARD, R_CHIP, RectExt, TypeRole};
use crate::ui::hit;

/// Inset of the rows from the menu edge.
pub const MENU_PAD: f32 = 4.0;
pub const MENU_ROW_H: f32 = 30.0;
/// A separator takes 4 px above, 1 px of line and 4 px below.
pub const MENU_SEP_H: f32 = 9.0;
/// Text starts 12 px inside the menu, 8 px inside a row.
pub const MENU_TEXT_X: f32 = 8.0;

/// Draws the menu body: a float shadow, a solid `raised` fill and a 1 px `line2` border.
pub fn draw_menu_surface(scene: &mut SceneBuilder, pal: &Palette2026, r: Rect) {
    scene.shadow(r, R_CARD, 8.0, 24.0, pal.shadow_float);
    scene.fill_rect(r, pal.raised, R_CARD);
    scene.stroke_rect(r, pal.line2, 1.0, R_CARD, false);
}

/// Paints the hover fill of a menu row whose hit id is `id`.
pub fn menu_row_hover(scene: &mut SceneBuilder, pal: &Palette2026, row: Rect, id: &str) {
    let hover = scene.motion(id).hover;
    if hover > 0.0 {
        scene.fill_rect(row, pal.hover.faded(hover), R_CHIP);
    }
    scene.mark_hit_styled(id);
}

/// Draws a separator in the menu `r` at `y` and returns the y below it.
pub fn menu_separator(scene: &mut SceneBuilder, pal: &Palette2026, r: Rect, y: f32) -> f32 {
    scene.fill_rect(Rect::new(r.x + 8.0, y + 4.0, r.w - 16.0, 1.0), pal.line, 0.0);
    y + MENU_SEP_H
}

/// The well a segmented control or a switch sits in. It is darker than the menu face.
pub fn groove(pal: &Palette2026, mode: ThemeMode) -> Color {
    match mode {
        ThemeMode::Light => pal.bg2,
        ThemeMode::Dark => pal.well,
    }
}

const SEG_H: f32 = 22.0;
const SEG_PAD_X: f32 = 9.0;

/// Width of a segmented control with `labels`.
pub fn segmented_width(measurer: &dyn TextMeasurer, labels: &[&str]) -> f32 {
    let tm = TypeRole::Meta.metrics();
    4.0 + labels
        .iter()
        .map(|l| measurer.measure_weighted(l, tm.size, false, FontWeight::Medium) + 2.0 * SEG_PAD_X)
        .sum::<f32>()
}

/// A neutral segmented control whose right edge is `right` and center is `cy`. `selected` is
/// the index of the chosen segment, fractional while the thumb slides. Each segment is a hit
/// region with `action` and its payload.
#[allow(clippy::too_many_arguments)]
pub fn draw_segmented(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    mode: ThemeMode,
    measurer: &dyn TextMeasurer,
    right: f32,
    cy: f32,
    segments: &[(&str, &str)],
    chosen: usize,
    selected: f32,
    action: &str,
) {
    let tm = TypeRole::Meta.metrics();
    let labels: Vec<&str> = segments.iter().map(|(l, _)| *l).collect();
    let w = segmented_width(measurer, &labels);
    let track = Rect::new(right - w, cy - SEG_H * 0.5, w, SEG_H);
    scene.fill_rect(track, groove(pal, mode), R_CHIP);
    let mut cells = Vec::with_capacity(segments.len());
    let mut x = track.x + 2.0;
    for label in &labels {
        let sw = measurer.measure_weighted(label, tm.size, false, FontWeight::Medium) + 2.0 * SEG_PAD_X;
        cells.push(Rect::new(x, track.y, sw, SEG_H));
        x += sw;
    }
    // The thumb slides between the cells it sits between.
    let lo = (selected.floor().max(0.0) as usize).min(cells.len().saturating_sub(1));
    let hi = (lo + 1).min(cells.len().saturating_sub(1));
    let t = (selected - lo as f32).clamp(0.0, 1.0);
    if let (Some(a), Some(b)) = (cells.get(lo), cells.get(hi)) {
        let thumb = Rect::new(a.x + (b.x - a.x) * t, track.y + 2.0, a.w + (b.w - a.w) * t, SEG_H - 4.0);
        scene.fill_rect(thumb, pal.raised, 4.0);
        scene.stroke_rect(thumb, pal.line2, 1.0, 4.0, false);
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
        hit(scene, *cell, action, *payload);
    }
}

pub const SWITCH_W: f32 = 28.0;
pub const SWITCH_H: f32 = 16.0;

/// A neutral switch whose right edge is `right` and center is `cy`. `on` runs from `0.0` (off)
/// to `1.0` (on) while the knob slides.
pub fn draw_switch(scene: &mut SceneBuilder, pal: &Palette2026, mode: ThemeMode, right: f32, cy: f32, on: f32) {
    let on = on.clamp(0.0, 1.0);
    let track = Rect::new(right - SWITCH_W, cy - SWITCH_H * 0.5, SWITCH_W, SWITCH_H);
    scene.fill_rect(track, pal.fg1.mix(groove(pal, mode), on), SWITCH_H * 0.5);
    if on < 1.0 {
        scene.stroke_rect(track, pal.line2.faded(1.0 - on), 1.0, SWITCH_H * 0.5, false);
    }
    let knob_x = track.x + 2.0 + (SWITCH_W - 16.0) * on;
    let knob = Rect::new(knob_x, track.y + 2.0, 12.0, 12.0);
    scene.fill_rect(knob, pal.bg1.mix(pal.raised, on), 6.0);
    if on < 1.0 {
        scene.stroke_rect(knob, pal.line2.faded(1.0 - on), 1.0, 6.0, false);
    }
}

/// The right edge of a row's trailing control.
pub fn row_right(row: Rect) -> f32 {
    row.right() - MENU_TEXT_X
}
