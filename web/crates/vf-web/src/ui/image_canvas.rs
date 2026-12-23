use vf_gpui::{layout::Rect, scene::SceneBuilder};

use crate::tokens::{HAIRLINE, Palette2026, R_CARD, R_PILL, RectExt};

#[derive(Clone, Copy)]
pub(crate) struct ImageGeometry {
    pub(crate) cell: Rect,
    pub(crate) natural: (f32, f32),
    pub(crate) fit_scale: f32,
}

impl ImageGeometry {
    pub(crate) fn fit(cell: Rect, natural: (f32, f32)) -> Self {
        Self { cell, natural, fit_scale: (cell.w / natural.0).min(cell.h / natural.1) }
    }

    /// The zoom that maps one image pixel to one device pixel.
    pub(crate) fn actual_zoom(self, dpr: f32) -> f32 {
        let zoom = 1.0 / (self.fit_scale * dpr);
        if zoom.is_finite() && zoom > 0.0 { zoom } else { 1.0 }
    }

    pub(crate) fn size(self, k: f32) -> (f32, f32) {
        let scale = self.fit_scale * k;
        (self.natural.0 * scale, self.natural.1 * scale)
    }

    pub(crate) fn overflow(self, k: f32) -> (f32, f32) {
        let (w, h) = self.size(k);
        ((w - self.cell.w).max(0.0), (h - self.cell.h).max(0.0))
    }

    pub(crate) fn image(self, k: f32, pan: (f32, f32)) -> Rect {
        let (w, h) = self.size(k);
        let (ox, oy) = self.overflow(k);
        Rect::new(
            self.cell.x + (self.cell.w - w) * 0.5 + pan.0 * ox,
            self.cell.y + (self.cell.h - h) * 0.5 + pan.1 * oy,
            w,
            h,
        )
    }
}

pub(crate) const COMPARE_GAP: f32 = 8.0;

pub(crate) fn compare_columns(avail: Rect, count: usize) -> usize {
    if count == 2 && avail.w < avail.h { 1 } else { 2 }
}

pub(crate) fn compare_cell(avail: Rect, count: usize, slot: usize) -> Rect {
    let columns = compare_columns(avail, count);
    let rows = count.div_ceil(columns);
    let w = ((avail.w - (columns - 1) as f32 * COMPARE_GAP) / columns as f32).max(1.0);
    let h = ((avail.h - (rows - 1) as f32 * COMPARE_GAP) / rows as f32).max(1.0);
    Rect::new(avail.x + (slot % columns) as f32 * (w + COMPARE_GAP),
        avail.y + (slot / columns) as f32 * (h + COMPARE_GAP), w, h)
}

pub(crate) fn pan_fraction(pixels: f32, overflow: f32) -> f32 {
    if overflow > 0.0 { (pixels / overflow).clamp(-0.5, 0.5) } else { 0.0 }
}

pub(crate) fn stage_background(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect) {
    scene.fill_rect(rect, pal.bg2, R_CARD);
}

pub(crate) fn aspect_frame(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, overlay: bool) {
    if !overlay { scene.fill_rect(rect, pal.bg1, 0.0); }
    scene.stroke_rect(rect, pal.line, HAIRLINE, 0.0, false);
}

pub(crate) fn aspect_region(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, selected: bool, warning: bool) {
    let ink = if warning { pal.amber } else if selected { pal.link } else { pal.fg3 };
    scene.stroke_rect(rect, ink, if selected { 2.0 } else { HAIRLINE }, 0.0, warning);
}

pub(crate) fn aspect_label(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, text: &str) {
    let plate = super::row::tile_action_plate(scene, pal, rect, false);
    super::label_in(scene, rect.inset(5.0, 0.0), text, plate.fg1, crate::tokens::TypeRole::Meta.metrics(),
        vf_gpui::scene::FontWeight::Regular, vf_gpui::scene::TextAlign::Left);
}

pub(crate) fn wipe_handle(scene: &mut SceneBuilder, pal: &Palette2026, area: Rect, x: f32) -> Rect {
    scene.line(x, area.y, x, area.bottom(), crate::tokens::VIEWER_SCRIM, 3.0);
    scene.line(x, area.y, x, area.bottom(), pal.bg0, HAIRLINE);
    let grip = Rect::new(x - 22.0, area.y, 44.0, area.h);
    let handle = grip.centered(24.0, 32.0);
    scene.fill_rect(handle, pal.bg0, R_PILL);
    scene.line(x, handle.y + 8.0, x, handle.bottom() - 8.0, pal.fg2, HAIRLINE);
    grip
}
