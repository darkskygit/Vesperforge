use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, SceneBuilder};
use vf_gpui::text::TextMeasurer;

use crate::tokens::{Palette2026, R_CHIP, TypeRole};
use crate::ui::{ButtonHit, hit::hit_id};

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
