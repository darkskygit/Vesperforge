use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, SceneBuilder};
use vf_gpui::text::TextMeasurer;

use crate::tokens::{Palette2026, R_CHIP, R_DECK_BTN, RectExt, TypeRole};

pub(crate) fn text_field(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, invalid: bool) {
    let border = if invalid { pal.red } else { pal.accent };
    scene.fill_rect(rect, pal.bg1, R_CHIP);
    scene.stroke_rect(rect, border, 1.0, R_CHIP, false);
    scene.stroke_rect(rect.inset(-2.0, -2.0), border.faded(0.22), 2.0, R_DECK_BTN, false);
}

pub(crate) fn search_field(
    scene: &mut SceneBuilder, pal: &Palette2026, measurer: &dyn TextMeasurer,
    rect: Rect, query: &str, native_input: bool,
) {
    let cy = rect.y + rect.h * 0.5;
    crate::palette::draw_search_icon(scene, Rect::new(rect.x - 25.0, cy - 6.0, 12.0, 12.0), pal.fg3);
    if native_input { return; }
    let tm = TypeRole::Prompt.metrics();
    let (text, color) = if query.is_empty() { ("Search, or / @ :", pal.fg3) } else { (query, pal.fg1) };
    super::label(scene, rect.x, cy - tm.line_height * 0.5, text, color, tm, FontWeight::Regular, rect.w);
    if !query.is_empty() {
        let width = measurer.measure_width(query, tm.size, false).min(rect.w - 2.5);
        scene.fill_rect(Rect::new(rect.x + width + 1.0, cy - 8.5, 1.5, 17.0), pal.accent, crate::tokens::MARKER_RADIUS);
    }
}

pub(crate) fn number_field(scene: &mut SceneBuilder, pal: &Palette2026, track: Rect, fraction: f32, value: &str) {
    let radius = track.h * 0.5;
    scene.fill_rect(track, pal.line2, radius);
    if fraction > 0.0 {
        scene.fill_rect(Rect::new(track.x, track.y, (track.w * fraction.min(1.0)).max(radius), track.h), pal.fg2, radius);
    }
    let tm = TypeRole::mono_meta();
    scene.text(track.right() + 8.0, track.y + (track.h - tm.line_height) * 0.5, value,
        pal.fg3, tm.size, tm.line_height, true, FontWeight::Regular, false, None);
}
