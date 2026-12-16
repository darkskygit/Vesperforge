use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, ICON_STROKE, IconId, SceneBuilder};
use vf_gpui::text::TextMeasurer;

use crate::layout_row::{CHIP_GAP, ICON_BOX_16};
use crate::tokens::{Palette2026, R_CHIP, RectExt, TypeRole};

pub(crate) const CHIP_H: f32 = 22.0;

#[derive(Clone, Copy)]
pub(crate) enum ChipTone {
    Neutral,
    Warning,
}

pub(crate) fn chip(
    scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, text: &str,
    leading: Option<IconId>, tone: ChipTone,
) {
    let (fill, ink) = match tone {
        ChipTone::Neutral => (pal.sel, pal.fg2),
        ChipTone::Warning => (pal.amber_bg, pal.amber),
    };
    scene.fill_rect(rect, fill, R_CHIP);
    let mut x = rect.x + 5.0;
    if matches!(tone, ChipTone::Warning) {
        scene.stroke_rect(rect, pal.amber_line, 1.0, R_CHIP, false);
        x = rect.x + 9.0;
    }
    if let Some(icon) = leading {
        let icon_x = if text.is_empty() { rect.x + (rect.w - ICON_BOX_16) * 0.5 } else { x };
        let icon_y = rect.y + (rect.h - ICON_BOX_16) * 0.5;
        scene.icon(icon, Rect::new(icon_x, icon_y, ICON_BOX_16, ICON_BOX_16), ink, ICON_STROKE);
        x += ICON_BOX_16 + CHIP_GAP;
    }
    if !text.is_empty() {
        let (tm, weight) = match tone {
            ChipTone::Neutral => (TypeRole::mono_meta(), FontWeight::Regular),
            ChipTone::Warning => (TypeRole::Ui.metrics(), FontWeight::Medium),
        };
        scene.text(x, rect.y + (rect.h - tm.line_height) * 0.5, text, ink, tm.size,
            tm.line_height, tm.mono, weight, false, None);
    }
}

pub(crate) fn value_chip(
    scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, text: &str, accented: bool,
) {
    chip_with_role(scene, pal, rect, text, None, false, accented, false, TypeRole::mono_meta());
}

pub(crate) const CHOICE_CHROME_WIDTH: f32 = 24.0;

pub(crate) fn choice_path_label(measure: &dyn TextMeasurer, text: &str, width: f32, lead: bool) -> String {
    let size = TypeRole::Ui.metrics().size;
    let chrome = if lead { 18.0 } else { CHOICE_CHROME_WIDTH };
    let available = (width - chrome).max(0.0);
    let weight = if lead { FontWeight::Medium } else { FontWeight::Regular };
    let fits = |text: &str| measure.measure_weighted(text, size, false, weight) <= available;
    if !text.contains(" / ") || fits(text) { return text.to_owned(); }
    for (index, _) in text.match_indices(" / ") {
        let tail = format!("…{}", &text[index..]);
        if fits(&tail) { return tail; }
    }
    let last = text.rsplit(" / ").next().unwrap_or(text);
    for (index, _) in last.char_indices() {
        let tail = format!("…{}", &last[index..]);
        if fits(&tail) { return tail; }
    }
    "…".into()
}

pub(crate) fn choice_chip(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, text: &str, open: bool, placeholder: bool) {
    chip_with_role(scene, pal, rect, text, None, true, open, placeholder, TypeRole::Ui.metrics());
}

pub(crate) fn section_choice(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, text: &str, open: bool, placeholder: bool) {
    if open { scene.fill_rect(rect, pal.well, R_CHIP); }
    let cy = rect.y + rect.h * 0.5;
    let tm = TypeRole::Ui.metrics();
    let ink = if placeholder { pal.fg3 } else { pal.fg1 };
    super::label(scene, rect.x, cy - tm.line_height * 0.5, text, ink, tm, FontWeight::Medium, (rect.w - 18.0).max(0.0));
    scene.icon(IconId::ChevDown, Rect::new(rect.right() - 14.0, cy - 6.0, 12.0, 12.0), pal.fg3, ICON_STROKE);
}

fn chip_with_role(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, text: &str,
    leading: Option<IconId>, arrow: bool, accented: bool, placeholder: bool, tm: vf_gpui::text::TypeMetrics) {
    let r = Rect::new(rect.x, rect.y + (rect.h - CHIP_H) * 0.5, rect.w, CHIP_H);
    let fg = if placeholder { pal.fg3 } else if arrow { pal.fg1 } else if accented { pal.accent } else { pal.fg2 };
    scene.fill_rect(r, if arrow { pal.page_segmented_well } else if accented { pal.accent.faded(0.10) } else { pal.sel }, R_CHIP);
    let mut x = r.x + 4.0;
    let mut right = r.right() - 4.0;
    if let Some(icon) = leading {
        scene.icon(icon, Rect::new(x, r.y + 5.0, 12.0, 12.0), fg, ICON_STROKE);
        x += 16.0;
    }
    if arrow {
        right -= 12.0;
        scene.icon(IconId::ChevDown, Rect::new(right, r.y + 5.0, 12.0, 12.0), if accented { pal.fg1 } else { pal.fg3 }, ICON_STROKE);
        right -= 4.0;
    }
    super::label(scene, x, r.y + (r.h - tm.line_height) * 0.5, text, fg, tm, FontWeight::Regular, (right - x).max(0.0));
}

pub(crate) fn chip_frame(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    rect: Rect,
    id: &str,
    active: bool,
) {
    let rect = Rect::new(rect.x, rect.y + (rect.h - CHIP_H) * 0.5, rect.w, CHIP_H);
    let motion = scene.motion(id);
    if active {
        scene.fill_rect(rect, pal.sel, R_CHIP);
    } else if motion.hover > 0.0 {
        scene.fill_rect(rect, pal.hover.faded(motion.hover), R_CHIP);
    }
    scene.stroke_rect(rect, pal.line, 1.0, R_CHIP, false);
    scene.mark_hit_styled(id);
}
