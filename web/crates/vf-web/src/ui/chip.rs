use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, ICON_STROKE, IconId, SceneBuilder};

use crate::tokens::{Palette2026, R_CHIP, RectExt, TypeRole};

pub(crate) const CHIP_H: f32 = 22.0;

pub(crate) fn chip(
    scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, text: &str,
    leading: Option<IconId>, arrow: bool, accented: bool,
) {
    let r = Rect::new(rect.x, rect.y + (rect.h - CHIP_H) * 0.5, rect.w, CHIP_H);
    let fg = if accented { pal.accent } else { pal.fg2 };
    scene.fill_rect(r, if accented { pal.accent.faded(0.10) } else { pal.sel }, R_CHIP);
    let mut x = r.x + 4.0;
    let mut right = r.right() - 4.0;
    if let Some(icon) = leading {
        scene.icon(icon, Rect::new(x, r.y + 5.0, 12.0, 12.0), fg, ICON_STROKE);
        x += 16.0;
    }
    if arrow {
        right -= 12.0;
        scene.icon(IconId::ChevDown, Rect::new(right, r.y + 5.0, 12.0, 12.0), fg, ICON_STROKE);
        right -= 4.0;
    }
    let tm = TypeRole::mono_meta();
    super::label(scene, x, r.y + 3.0, text, fg, tm, FontWeight::Regular, (right - x).max(0.0));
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
