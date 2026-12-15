use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::Rect;
use vf_gpui::scene::SceneBuilder;

use crate::tokens::{Palette2026, R_CHIP};
use crate::ui::{ButtonHit, hit::hit_id};

pub(crate) fn thumb(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, hash: &str, hit: Option<ButtonHit<'_>>) {
    thumbnail(scene, pal, rect, hash, hit, true);
}

pub(crate) fn thumb_contain(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, hash: &str, hit: Option<ButtonHit<'_>>) {
    thumbnail(scene, pal, rect, hash, hit, false);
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
