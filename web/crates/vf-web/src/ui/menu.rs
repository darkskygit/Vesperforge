//! The solid floating menu shared by the host menu, the session row menu and the Deck menus.

use vf_gpui::layout::Rect;
use vf_gpui::scene::SceneBuilder;

use crate::tokens::{Palette2026, R_CARD, R_CHIP, RectExt};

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

/// The right edge of a row's trailing control.
pub fn row_right(row: Rect) -> f32 {
    row.right() - MENU_TEXT_X
}
