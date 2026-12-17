//! Shared menu row layout and feedback.

use vf_gpui::layout::Rect;
use vf_gpui::scene::SceneBuilder;

use crate::tokens::{Palette2026, R_CHIP, RectExt};

/// Inset of the rows from the menu edge.
pub const MENU_PAD: f32 = 4.0;
pub const MENU_ROW_H: f32 = 30.0;

pub(crate) fn menu_row_height(touch: bool) -> f32 {
    crate::tokens::pointer_size(MENU_ROW_H, touch)
}

/// A separator takes 4 px above, 1 px of line and 4 px below.
pub const MENU_SEP_H: f32 = 9.0;
/// Text starts 12 px inside the menu, 8 px inside a row.
pub const MENU_TEXT_X: f32 = 8.0;

/// Paints the hover fill of a menu row whose hit id is `id`.
pub fn menu_row_hover(scene: &mut SceneBuilder, pal: &Palette2026, row: Rect, id: &str) {
    menu_row(scene, pal, row, id, false, scene.motion(id).hover);
}

/// Draws a separator in the menu `r` at `y` and returns the y below it.
pub fn menu_separator(scene: &mut SceneBuilder, pal: &Palette2026, r: Rect, y: f32) -> f32 {
    scene.line(r.x + 8.0, y + 4.0, r.right() - 8.0, y + 4.0, pal.line, crate::tokens::HAIRLINE);
    y + MENU_SEP_H
}

/// The right edge of a row's trailing control.
pub fn row_right(row: Rect) -> f32 {
    row.right() - MENU_TEXT_X
}

pub(crate) fn menu_row(
    scene: &mut SceneBuilder, pal: &Palette2026, row: Rect, id: &str,
    selected: bool, hover: f32,
) {
    if selected {
        scene.fill_rect(row, pal.sel, R_CHIP);
    } else if hover > 0.0 {
        scene.fill_rect(row, pal.hover.faded(hover), R_CHIP);
    }
    scene.mark_hit_styled(id);
}

pub(crate) fn menu_header(scene: &mut SceneBuilder, pal: &Palette2026, row: Rect, text: &str) {
    super::row::section_header(scene, pal, row.inset(MENU_TEXT_X, 0.0), text);
}
