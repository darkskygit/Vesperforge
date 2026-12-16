use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, IconId, SceneBuilder, TextAlign};
use vf_gpui::text::TextMeasurer;
use vf_gpui::theme::Color;

use crate::tokens::{Palette2026, R_CHIP, R_DECK, RectExt, TOUCH_TARGET, TypeRole, VIEWER_SCRIM};
use crate::ui::{ButtonHit, ButtonKind, hit::hit_id, icon_button};

pub(crate) fn thumb(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, hash: &str, hit: Option<ButtonHit<'_>>) {
    thumbnail(scene, pal, rect, hash, hit, true);
}

pub(crate) fn thumb_contain(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, hash: &str, hit: Option<ButtonHit<'_>>) {
    thumbnail(scene, pal, rect, hash, hit, false);
}

pub(crate) fn framed_thumb_contain(
    scene: &mut SceneBuilder, pal: &Palette2026, measurer: &dyn TextMeasurer,
    rect: Rect, hash: &str, overflow: Option<usize>, hit: ButtonHit<'_>,
) {
    thumb_contain(scene, pal, rect, hash, Some(hit));
    if let Some(extra) = overflow {
        scene.fill_rect(rect, crate::tokens::VIEWER_SCRIM, R_CHIP);
        let (text, tm, weight) = (format!("+{extra}"), TypeRole::Title.metrics(), FontWeight::Medium);
        let width = measurer.measure_weighted(&text, tm.size, tm.mono, weight);
        scene.text(rect.x + (rect.w - width) * 0.5, rect.y + (rect.h - tm.line_height) * 0.5,
            text, vf_gpui::theme::Color::rgb(255, 255, 255), tm.size, tm.line_height, tm.mono, weight, false, None);
    }
    scene.stroke_rect(rect, pal.line, 1.0, R_CHIP, false);
}

fn thumbnail(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, hash: &str, hit: Option<ButtonHit<'_>>, cover: bool) {
    scene.fill_rect(rect, pal.well, R_CHIP);
    if cover { scene.image_cover(hash, rect, R_CHIP); }
    else { scene.image_contain(hash, rect, R_CHIP); }
    if let Some(hit) = hit {
        let id = hit_id(&hit);
        let hover = scene.motion(&id).hover;
        scene.mark_hit_styled(&id);
        if hover > 0.0 {
            scene.fill_rect(rect, pal.hover.faded(hover), R_CHIP);
        }
        if let Some((tip, key)) = hit.tooltip {
            scene.tooltip(&id, tip, key);
        }
        scene.push_hit(HitRegion {
            id, rect: hit.target.unwrap_or(rect), cursor: CursorKind::Pointer,
            action: hit.action.to_owned(), payload: hit.payload,
        });
    }
}

pub(crate) fn thumb_width(size: Option<[u32; 2]>, height: f32) -> f32 {
    match size {
        Some([w, h]) if w > 0 && h > 0 => (height * w as f32 / h as f32).clamp(48.0, 112.0),
        _ => height,
    }
}

pub(crate) const VIEWER_CONTROL_BG: Color = Color { a: 255, ..VIEWER_SCRIM };

pub(crate) fn viewer_navigation(scene: &mut SceneBuilder, measurer: &dyn TextMeasurer, viewport: Rect, inset: f32, position: usize, total: usize) {
    let white = Color::rgb(255, 255, 255);
    let size = TOUCH_TARGET;
    let tm = TypeRole::mono_meta();
    let y = viewport.bottom() - inset - tm.line_height - size - 6.0;
    let x = viewport.x + viewport.w * 0.5;
    let label = format!("{position} / {total}");
    let center_w = (measurer.measure_width(&label, tm.size, true) + 20.0).max(size);
    let center = Rect::new(x - center_w * 0.5, y, center_w, size);
    scene.fill_rect(Rect::new(center.x - size, y, center_w + size * 2.0, size), VIEWER_CONTROL_BG, R_DECK);
    scene.label(center, label, white, tm.size, true, FontWeight::Regular, TextAlign::Center);
    let pal = Palette2026 { hover: white.faded(0.14), sel: white.faded(0.22), fg2: white, ..Palette2026::dark() };
    let style = ButtonKind::Ghost.style();
    for (bx, icon, action, tip) in [
        (center.x - size, IconId::ChevLeft, "viewer:previous", "Previous image"),
        (center.right(), IconId::ChevRight, "viewer:next", "Next image"),
    ] {
        let button = Rect::new(bx, y, size, size);
        icon_button(scene, &pal, button, style, icon,
            ButtonHit { target: Some(button), ..ButtonHit::new(action, "") }, (tip, None));
    }
}
