use vf_gpui::layout::Rect;
use vf_gpui::anchor::DomAnchor;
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

pub(crate) fn number_readout(scene: &mut SceneBuilder, pal: &Palette2026, track: Rect, fraction: f32, value: &str) {
    track_fill(scene, pal, track, fraction, true);
    let tm = TypeRole::mono_meta();
    scene.text(track.right() + 8.0, track.y + (track.h - tm.line_height) * 0.5, value,
        pal.fg3, tm.size, tm.line_height, true, FontWeight::Regular, false, None);
}


fn track_fill(scene: &mut SceneBuilder, pal: &Palette2026, track: Rect, fraction: f32, enabled: bool) {
    let radius = track.h * 0.5;
    scene.fill_rect(track, pal.line2, radius);
    if fraction > 0.0 {
        let ink = if enabled { pal.fg2 } else { pal.fg3 };
        scene.fill_rect(Rect::new(track.x, track.y, (track.w * fraction.min(1.0)).max(radius), track.h), ink, radius);
    }
}

pub(crate) fn track_marker(scene: &mut SceneBuilder, pal: &Palette2026, track: Rect, x: f32, enabled: bool) {
    scene.fill_rect(Rect::new(x, track.y - 3.0, 1.5, track.h + 6.0),
        if enabled { pal.fg1 } else { pal.fg3 }, crate::tokens::MARKER_RADIUS);
}

pub(crate) fn number_track(rect: Rect) -> Rect {
    Rect::new(rect.x + 6.0, rect.y + (rect.h - 6.0) * 0.5, (rect.w - 66.0).max(1.0), 6.0)
}

pub(crate) fn number_field(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, fraction: f32,
    value: &str, id: &str, enabled: bool, focused: bool) {
    let track = number_track(rect);
    let hovered = enabled && scene.motion(&format!("view:slide:{id}")).hover > 0.0;
    if hovered || focused {
        scene.stroke_rect(rect, if focused { pal.accent } else { pal.line2 }, 1.0, R_CHIP, false);
    }
    track_fill(scene, pal, track, fraction, enabled);
    let tm = TypeRole::mono_meta();
    let x = track.right() + 8.0;
    let readout = Rect::new(x, rect.y + (rect.h - tm.line_height) * 0.5, (rect.right() - x).max(0.0), tm.line_height);
    scene.label(readout, value, pal.fg3, tm.size, true, FontWeight::Regular, vf_gpui::scene::TextAlign::Right);
    track_marker(scene, pal, track, track.x + track.w * fraction, enabled);
}

pub(crate) fn page_text_field(scene: &mut SceneBuilder, pal: &Palette2026, measure: &dyn TextMeasurer, rect: Rect, id: &str,
    text: &str, placeholder: &str, focused: bool, disabled: bool, mono: bool, multiline: bool) {
    if focused {
        text_field(scene, pal, rect, false);
        let purpose = match (multiline, mono) {
            (true, true) => "plugin-field-multiline-mono",
            (true, false) => "plugin-field-multiline",
            (false, true) => "plugin-field-mono",
            (false, false) => "plugin-field",
        };
        scene.push_anchor(DomAnchor::ephemeral_input(id, purpose, rect.inset(7.0, if multiline { 6.0 } else { 0.0 }), placeholder, text));
    } else {
        let opacity = if disabled { 0.55 } else { 1.0 };
        scene.fill_rect(rect, pal.well.faded(opacity), R_CHIP);
        scene.stroke_rect(rect, pal.line2.faded(opacity), 1.0, R_CHIP, false);
        let tm = if mono { TypeRole::mono_meta() } else { TypeRole::Ui.metrics() };
        let label = if text.is_empty() { placeholder } else { text };
        let w = (rect.w - 14.0).max(1.0);
        let lines = if multiline {
            label.lines().flat_map(|line| measure.wrap_lines(line, w, tm.size, mono)).collect::<Vec<_>>()
        } else { vec![label.to_owned()] };
        let limit = if multiline { ((rect.h - 12.0) / tm.line_height).max(1.0) as usize } else { 1 };
        let top = rect.y + if multiline { 6.0 } else { (rect.h - tm.line_height) * 0.5 };
        for (index, line) in lines.into_iter().take(limit).enumerate() {
            super::label(scene, rect.x + 7.0, top + index as f32 * tm.line_height,
                line, if disabled { pal.fg3.faded(opacity) } else if text.is_empty() { pal.fg3 } else { pal.fg1 },
                tm, FontWeight::Regular, w);
        }
    }
}
