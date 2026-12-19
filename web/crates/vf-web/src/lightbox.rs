//! The image viewer: an image grows out of its thumbnail over a fixed scrim, fits the window or
//! shows its own pixels, and zooms and pans under the pointer.

use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, HitHoverStyle, ICON_STROKE, IconId, LayerId, SceneBuilder};
use vf_gpui::text::TextMeasurer;
use vf_gpui::theme::Color;

use crate::tokens::{M_MOVE, Palette2026, RectExt, TOUCH_TARGET, TypeRole, truncate_end};
use crate::ui::media::{VIEWER_TITLE_H, viewer_caption, viewer_cell, viewer_footer_top, viewer_navigation};
use crate::ui::{META_GAP, block_hits, hit_styled, hit_with_tooltip, lerp_rect};

/// How long the image takes to return to its thumbnail.
pub const VIEWER_CLOSE_MS: u64 = 140;
const MAX_SCALE: f32 = 8.0;
/// A press that moves less than this is a click.
const CLICK_SLOP: f32 = 3.0;

/// One image the viewer can show.
#[derive(Clone, Debug, PartialEq)]
pub struct ViewerItem {
    /// Content hash, or the handle of a local preview.
    pub hash: String,
    pub name: String,
    /// Width and height in pixels, when known.
    pub size: Option<[u32; 2]>,
    pub byte_len: u64,
}

#[derive(Clone, Debug)]
struct Press {
    x: f32,
    y: f32,
    index: usize,
    pan: (f32, f32),
    moved: bool,
}

#[derive(Clone, Copy, Debug)]
struct ViewerLayout {
    viewport: Rect,
    narrow: bool,
    coarse: bool,
}

#[derive(Clone, Copy)]
struct ImageGeometry {
    cell: Rect,
    natural: (f32, f32),
    fit_scale: f32,
}

impl ImageGeometry {
    fn size(self, k: f32) -> (f32, f32) {
        let scale = self.fit_scale * k;
        (self.natural.0 * scale, self.natural.1 * scale)
    }

    fn overflow(self, k: f32) -> (f32, f32) {
        let (w, h) = self.size(k);
        ((w - self.cell.w).max(0.0), (h - self.cell.h).max(0.0))
    }

    fn image(self, k: f32, pan: (f32, f32)) -> Rect {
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

const COMPARE_GAP: f32 = 8.0;

fn compare_columns(avail: Rect, count: usize) -> usize {
    if count == 2 && avail.w < avail.h { 1 } else { 2 }
}

fn compare_cell(avail: Rect, count: usize, slot: usize) -> Rect {
    let columns = compare_columns(avail, count);
    let rows = count.div_ceil(columns);
    let w = ((avail.w - (columns - 1) as f32 * COMPARE_GAP) / columns as f32).max(1.0);
    let h = ((avail.h - (rows - 1) as f32 * COMPARE_GAP) / rows as f32).max(1.0);
    Rect::new(avail.x + (slot % columns) as f32 * (w + COMPARE_GAP),
        avail.y + (slot / columns) as f32 * (h + COMPARE_GAP), w, h)
}

fn pan_fraction(pixels: f32, overflow: f32) -> f32 {
    if overflow > 0.0 { (pixels / overflow).clamp(-0.5, 0.5) } else { 0.0 }
}

/// The open viewer. Empty `items` means closed.
#[derive(Clone, Debug, Default)]
pub struct ViewerState {
    items: Vec<ViewerItem>,
    index: usize,
    /// The displayed item indices in compare mode, including the active index.
    pub compare: Vec<usize>,
    /// The thumbnail the image grows from and returns to.
    origin: Option<Rect>,
    opened_at: u64,
    closing_at: Option<u64>,
    /// Shared multiplier relative to each cell's fit scale. `None` fits the cell.
    zoom: Option<f32>,
    /// Shared displacement as a fraction of the overflow on each axis.
    pan: (f32, f32),
    actual_on_layout: bool,
    press: Option<Press>,
    layout: Option<ViewerLayout>,
    image_rect: Rect,
    /// Where the image stood when it began to close.
    close_from: Option<Rect>,
    /// Device pixels per CSS pixel of the last frame.
    dpr: f32,
    reduced_motion: bool,
}

impl ViewerState {
    pub fn set_reduced_motion(&mut self, reduced: bool) {
        self.reduced_motion = reduced;
    }

    /// Opens `items` at `index`, growing from `origin`.
    pub fn open(&mut self, items: Vec<ViewerItem>, index: usize, origin: Option<Rect>, now_ms: u64) {
        self.open_compare(items, index, origin, now_ms, false);
    }

    /// Opens a batch with optional comparison of its first four images.
    pub fn open_compare(&mut self, items: Vec<ViewerItem>, index: usize, origin: Option<Rect>, now_ms: u64, compare: bool) {
        if items.is_empty() {
            return;
        }
        let index = index.min(items.len() - 1);
        *self = Self {
            items,
            index,
            origin,
            opened_at: now_ms,
            reduced_motion: self.reduced_motion,
            dpr: self.dpr,
            ..Self::default()
        };
        if compare && self.items.len() >= 2 {
            let count = self.items.len().min(4);
            let start = (index + 1).saturating_sub(count);
            self.compare.extend(start..start + count);
            self.origin = None;
        }
    }

    /// Whether the viewer takes input: open and not closing.
    pub fn is_open(&self) -> bool {
        !self.items.is_empty() && self.closing_at.is_none()
    }

    pub fn current(&self) -> Option<&ViewerItem> {
        self.items.get(self.index)
    }

    pub fn is_fit(&self) -> bool {
        self.zoom.is_none()
    }

    pub fn close(&mut self, now_ms: u64) {
        if !self.is_open() {
            return;
        }
        self.press = None;
        self.close_from = Some(self.image_rect);
        if self.reduced_motion || !self.compare.is_empty() {
            self.items.clear();
            self.compare.clear();
        } else {
            self.closing_at = Some(now_ms);
        }
    }

    pub fn toggle_compare(&mut self) {
        if !self.is_open() || self.items.len() < 2 {
            return;
        }
        if self.compare.is_empty() {
            let count = self.items.len().min(4);
            let start = self.index.min(self.items.len() - count);
            self.compare.extend(start..start + count);
        } else {
            self.compare.clear();
        }
        self.reset_transform();
        self.origin = None;
    }

    pub fn focus_cell(&mut self, index: usize) {
        if self.is_open() && self.compare.contains(&index) {
            self.index = index;
            self.press = None;
        }
    }

    fn reset_transform(&mut self) {
        self.zoom = None;
        self.pan = (0.0, 0.0);
        self.actual_on_layout = false;
        self.press = None;
    }

    /// Moves the focus through the batch, wrapping at its ends.
    pub fn step(&mut self, delta: i32) {
        if !self.is_open() || self.items.len() < 2 {
            return;
        }
        let n = self.items.len() as i64;
        self.index = (self.index as i64 + i64::from(delta)).rem_euclid(n) as usize;
        self.press = None;
        if self.compare.is_empty() {
            self.reset_transform();
            // A different image has a different thumbnail origin.
            self.origin = None;
        } else if !self.compare.contains(&self.index) {
            let count = self.compare.len();
            let start = self.compare[0].clamp(
                (self.index + 1).saturating_sub(count),
                self.index.min(self.items.len() - count),
            );
            self.compare.clear();
            self.compare.extend(start..start + count);
        }
    }

    /// Switches between fitting the active cell and mapping one image pixel to one device pixel.
    pub fn toggle_zoom(&mut self) {
        if self.zoom.is_some() || self.actual_on_layout {
            self.reset_transform();
            return;
        }
        self.pan = (0.0, 0.0);
        if let Some(geometry) = self.geometry(self.index, true) {
            self.zoom = Some(self.actual_scale() / geometry.fit_scale);
        } else {
            self.actual_on_layout = true;
        }
    }

    /// CSS pixels per image pixel at the image's own size.
    pub fn actual_scale(&self) -> f32 {
        1.0 / if self.dpr > 0.0 { self.dpr } else { 1.0 }
    }

    /// Zooms around the pointer. `delta_y` is a wheel delta in CSS pixels.
    pub fn wheel(&mut self, x: f32, y: f32, delta_y: f32) {
        if !self.is_open() || !delta_y.is_finite() || delta_y == 0.0 {
            return;
        }
        let fit = self.zoom.is_none();
        let index = if self.compare.is_empty() {
            self.index
        } else if let Some(index) = self.compare.iter().copied().find(|&index| {
            self.geometry(index, fit).is_some_and(|g| g.cell.contains(x, y))
        }) {
            index
        } else {
            return;
        };
        let Some(geometry) = self.geometry(index, fit) else { return };
        let cur = self.zoom.unwrap_or(1.0);
        let actual = self.actual_scale() / geometry.fit_scale;
        let max = if self.compare.is_empty() {
            MAX_SCALE / geometry.fit_scale
        } else {
            self.compare.iter().filter_map(|&i| self.geometry(i, false))
                .map(|g| MAX_SCALE / g.fit_scale).fold(MAX_SCALE, f32::max)
        };
        let next = (cur * (-delta_y * 0.002).exp()).clamp(actual.min(1.0).min(cur), max.max(cur));
        if (next - 1.0).abs() < 1e-3 {
            self.reset_transform();
            return;
        }
        let before = geometry.image(cur, self.pan);
        let after_geometry = self.geometry(index, false).unwrap_or(geometry);
        let after = after_geometry.image(next, (0.0, 0.0));
        let (ox, oy) = after_geometry.overflow(next);
        let ratio = next / cur;
        self.pan = (
            pan_fraction(x - (x - before.x) * ratio - after.x, ox),
            pan_fraction(y - (y - before.y) * ratio - after.y, oy),
        );
        self.zoom = Some(next);
    }

    /// Begins a press on the active image or another comparison cell.
    pub fn press(&mut self, x: f32, y: f32, cell: Option<usize>) {
        self.press = Some(Press { x, y, index: cell.unwrap_or(self.index), pan: self.pan, moved: false });
    }

    pub fn is_pressed(&self) -> bool {
        self.press.is_some()
    }

    pub fn drag(&mut self, x: f32, y: f32) {
        let Some(p) = &mut self.press else { return };
        let (dx, dy) = (x - p.x, y - p.y);
        p.moved |= dx.abs() >= CLICK_SLOP || dy.abs() >= CLICK_SLOP;
        let (index, pan, moved) = (p.index, p.pan, p.moved);
        if moved && let Some(k) = self.zoom && let Some(g) = self.geometry(index, false) {
            let (ox, oy) = g.overflow(k);
            self.pan = (
                if ox > 0.0 { pan_fraction(pan.0 * ox + dx, ox) } else { pan.0 },
                if oy > 0.0 { pan_fraction(pan.1 * oy + dy, oy) } else { pan.1 },
            );
        }
    }

    pub fn release(&mut self) {
        if let Some(p) = self.press.take() && !p.moved {
            if p.index == self.index {
                self.toggle_zoom();
            } else {
                self.focus_cell(p.index);
            }
        }
    }

    pub(crate) fn cancel_press(&mut self) {
        self.press = None;
    }

    pub fn is_animating(&self, now_ms: u64) -> bool {
        if self.reduced_motion || self.items.is_empty() {
            return false;
        }
        match self.closing_at {
            // The frame after the return clears the viewer.
            Some(_) => true,
            None => self.origin.is_some() && now_ms < self.opened_at + M_MOVE,
        }
    }

    /// Ends a finished close. Call once per frame before drawing.
    pub fn settle(&mut self, now_ms: u64) {
        if let Some(at) = self.closing_at
            && now_ms >= at + VIEWER_CLOSE_MS
        {
            self.items.clear();
            self.closing_at = None;
        }
    }

    fn geometry(&self, index: usize, fit: bool) -> Option<ImageGeometry> {
        let ViewerLayout { viewport, narrow, coarse } = self.layout?;
        let inset = if narrow { 12.0 } else { 32.0 };
        let inset_rect = |r: Rect| Rect::new(r.x + inset, r.y + inset,
            (r.w - inset * 2.0).max(1.0), (r.h - inset * 2.0).max(1.0));
        let natural = |index: usize, fallback: f32| self.items.get(index).map(|item| {
            item.size.map_or((fallback, fallback), |[w, h]| (w.max(1) as f32, h.max(1) as f32))
        });
        if self.compare.is_empty() {
            let fit_viewport = if coarse && self.items.len() > 1 {
                let footer = viewer_footer_top(viewport, narrow, false);
                Rect { h: (footer - viewport.y + inset - 4.0).max(1.0), ..viewport }
            } else { viewport };
            let room = inset_rect(fit_viewport);
            let (iw, ih) = natural(index, room.w.min(room.h))?;
            let fit_scale = (room.w / iw).min(room.h / ih).min(1.0);
            let cell = if fit { fit_viewport } else { viewport };
            return Some(ImageGeometry { cell, fit_scale, natural: (iw, ih) });
        }
        let top = viewport.y + 16.0 + TOUCH_TARGET + 8.0;
        let avail = Rect::new(viewport.x + inset, top, (viewport.w - inset * 2.0).max(1.0),
            (viewer_footer_top(viewport, narrow, true) - 8.0 - top).max(1.0));
        let slot = self.compare.iter().position(|&i| i == index)?;
        let max_cell = compare_cell(avail, self.compare.len(), slot);
        let max_body_h = (max_cell.h - VIEWER_TITLE_H).max(1.0);
        let image = |index| {
            let (iw, ih) = natural(index, max_cell.w.min(max_body_h))?;
            let fit_scale = (max_cell.w / iw).min(max_body_h / ih);
            Some(((iw, ih), fit_scale, (ih * fit_scale).clamp(1.0, max_body_h)))
        };
        let ((iw, ih), fit_scale, body_h) = image(index)?;
        let columns = compare_columns(avail, self.compare.len());
        let row = slot / columns;
        let mut group_h = 0.0;
        let mut row_y = 0.0;
        for (i, cells) in self.compare.chunks(columns).enumerate() {
            let height = cells.iter().filter_map(|&index| image(index).map(|(_, _, h)| h)).fold(1.0, f32::max);
            if i > 0 { group_h += COMPARE_GAP; }
            if i == row { row_y = group_h; }
            group_h += VIEWER_TITLE_H + height;
        }
        let y = avail.y + (avail.h - group_h) * 0.5 + row_y + VIEWER_TITLE_H;
        let cell = Rect::new(max_cell.x, y, max_cell.w, body_h);
        Some(ImageGeometry { cell, fit_scale, natural: (iw, ih) })
    }

    /// Draws the viewer on the overlay layer.
    pub fn render(
        &mut self,
        scene: &mut SceneBuilder,
        _pal: &Palette2026,
        measurer: &dyn TextMeasurer,
        viewport: Rect,
        narrow: bool,
        coarse: bool,
        now_ms: u64,
    ) {
        if self.items.is_empty() {
            return;
        }
        self.dpr = scene.dpr();
        self.layout = Some(ViewerLayout { viewport, narrow, coarse });
        if std::mem::take(&mut self.actual_on_layout) {
            self.toggle_zoom();
        }
        let comparing = !self.compare.is_empty();
        let geometry = self.geometry(self.index, self.is_fit()).expect("active viewer image");
        let target = geometry.image(self.zoom.unwrap_or(1.0), self.pan);
        let (rect, t) = match self.closing_at {
            Some(at) => {
                let p = (now_ms.saturating_sub(at) as f32 / VIEWER_CLOSE_MS as f32).clamp(0.0, 1.0);
                let from = self.close_from.unwrap_or(target);
                match self.origin {
                    Some(origin) => (lerp_rect(from, origin, p), 1.0 - p),
                    None => (from, 1.0 - p),
                }
            }
            None => {
                let p = if self.reduced_motion || self.origin.is_none() {
                    1.0
                } else {
                    (now_ms.saturating_sub(self.opened_at) as f32 / M_MOVE as f32).clamp(0.0, 1.0)
                };
                let eased = 1.0 - (1.0 - p) * (1.0 - p) * (1.0 - p);
                match self.origin {
                    Some(origin) if p < 1.0 => (lerp_rect(origin, target, p), eased),
                    _ => (target, eased),
                }
            }
        };
        self.image_rect = rect;
        let layer = scene.layer();
        scene.set_layer(LayerId::Overlay);
        let dark = Palette2026::dark();
        let backdrop = if comparing { dark.bg0 } else { dark.bg0.faded(t) };
        scene.fill_rect(viewport, backdrop, 0.0);
        let item = &self.items[self.index];
        let closing = self.closing_at.is_some();
        if closing {
            // Nothing takes a click while the image returns.
            block_hits(scene, viewport, "viewer:closing");
        } else {
            scene.push_hit(HitRegion {
                id: "viewer:backdrop".to_owned(),
                rect: viewport,
                cursor: CursorKind::Default,
                action: "viewer:scrim".to_owned(),
                payload: String::new(),
            });
        }
        if comparing {
            for &index in &self.compare {
                let geometry = self.geometry(index, self.is_fit()).expect("visible comparison image");
                viewer_cell(scene, &dark, measurer, geometry.cell,
                    geometry.image(self.zoom.unwrap_or(1.0), self.pan),
                    &self.items[index], index, index == self.index);
            }
        } else {
            scene.image_cover(&item.hash, rect, 10.0);
        }
        if !closing {
            if !comparing {
                hit_styled(scene, rect, "viewer:image", "", HitHoverStyle::None);
            }
            let white = Color::rgb(255, 255, 255);
            let close = Rect::new(viewport.right() - 16.0 - 28.0, viewport.y + 16.0, 28.0, 28.0);
            let m = scene.motion("viewer:close");
            let close_bg = if comparing || coarse {
                white.mix(dark.float, 0.14 * m.hover + 0.18 * m.press)
            } else {
                white.faded(0.10 + 0.10 * m.hover + 0.18 * m.press)
            };
            scene.fill_rect(close, close_bg, crate::tokens::R_DECK);
            scene.mark_hit_styled_with_radius("viewer:close", 14.0);
            scene.icon(IconId::X, Rect::new(close.x + 7.0, close.y + 7.0, 14.0, 14.0), white.faded(0.85), ICON_STROKE);
            let close_hit = if coarse {
                Rect::new(close.x - 8.0, close.y - 8.0, TOUCH_TARGET, TOUCH_TARGET)
            } else {
                close
            };
            hit_with_tooltip(scene, close_hit, "viewer:close", "", "Close", Some("esc"));
            let zoom = item.size.is_some().then(|| self.geometry(self.index, false)).flatten()
                .map(|geometry| 100.0 * self.zoom.unwrap_or(1.0) * geometry.fit_scale / self.actual_scale());
            if self.items.len() > 1 {
                viewer_navigation(scene, measurer, viewport, narrow, self.index + 1, self.items.len(), true, comparing, zoom.filter(|_| comparing));
            }
            if !comparing {
                let tm = TypeRole::mono_meta();
                let inset = if narrow { 12.0 } else { 16.0 };
                let caption = Rect::new(viewport.x + inset, viewport.bottom() - inset - tm.line_height,
                    (viewport.w - inset * 2.0).max(40.0), tm.line_height);
                let mut parts = caption_parts(item);
                if let Some(zoom) = zoom { parts.push(format!("{zoom:.0}%")); }
                if !item.name.is_empty() {
                    let suffix_w = parts[1..].iter().map(|part| measurer.measure_width(part, tm.size, true, FontWeight::Regular) + META_GAP).sum::<f32>();
                    let room = (caption.w - 16.0 - suffix_w).max(24.0);
                    parts[0] = truncate_middle(measurer, &item.name, tm.size, FontWeight::Regular, room);
                }
                viewer_caption(scene, measurer, caption, &parts, t);
            }
        }
        scene.set_layer(layer);
    }
}

/// The file name, dimensions and size, leaving out what is unknown.
fn caption_parts(item: &ViewerItem) -> Vec<String> {
    let mut parts: Vec<String> = Some(item.name.clone()).filter(|n| !n.is_empty()).into_iter().collect();
    if let Some([w, h]) = item.size {
        parts.push(format!("{w}×{h}"));
    }
    if item.byte_len > 0 {
        parts.push(crate::ui::format_bytes(item.byte_len));
    }
    parts
}

fn caption(item: &ViewerItem) -> String {
    caption_parts(item).join("  ")
}

/// The caption as a tooltip line: the size and bytes stay whole, and only the file name is
/// shortened in the middle so it fits the tooltip's width.
pub fn tooltip_caption(measurer: &dyn TextMeasurer, item: &ViewerItem) -> String {
    let full = caption(item);
    let tm = TypeRole::Meta.metrics();
    let max_w = crate::tooltip::TOOLTIP_MAX_W - 2.0 * crate::tooltip::TOOLTIP_PAD_X - 2.0;
    if item.name.is_empty() || measurer.measure_width(&full, tm.size, false, FontWeight::Regular) <= max_w {
        return full;
    }
    let suffix = &full[item.name.len()..];
    let room = (max_w - measurer.measure_width(suffix, tm.size, false, FontWeight::Regular)).max(24.0);
    format!("{}{suffix}", truncate_middle_with(measurer, &item.name, tm.size, false, FontWeight::Regular, room))
}

/// Shortens `text` in the middle so the file name keeps its start and its extension.
pub fn truncate_middle(
    measurer: &dyn TextMeasurer,
    text: &str,
    size: f32,
    weight: FontWeight,
    max_w: f32,
) -> String {
    truncate_middle_with(measurer, text, size, true, weight, max_w)
}

pub(crate) fn truncate_middle_with(
    measurer: &dyn TextMeasurer,
    text: &str,
    size: f32,
    mono: bool,
    weight: FontWeight,
    max_w: f32,
) -> String {
    if measurer.measure_width(text, size, mono, weight) <= max_w {
        return text.to_owned();
    }
    let chars: Vec<char> = text.chars().collect();
    let mut keep = chars.len();
    while keep > 2 {
        keep -= 1;
        let head = keep.div_ceil(2);
        let tail = keep / 2;
        let probe: String = chars
            .iter()
            .take(head)
            .chain(std::iter::once(&'…'))
            .chain(chars.iter().skip(chars.len() - tail))
            .collect();
        if measurer.measure_width(&probe, size, mono, weight) <= max_w {
            return probe;
        }
    }
    truncate_end(measurer, text, size, mono, weight, max_w)
}

#[cfg(test)]
mod tests {
    use super::*;
    use vf_gpui::scene::FontWeight;

    struct FixedMeasurer;

    impl TextMeasurer for FixedMeasurer {
        fn measure_width(&self, text: &str, size: f32, _mono: bool, _weight: FontWeight) -> f32 {
            text.chars().count() as f32 * size * 0.6
        }
    }

    fn item(name: &str) -> ViewerItem {
        ViewerItem {
            hash: "ab".repeat(32),
            name: name.to_owned(),
            size: Some([2880, 1800]),
            byte_len: 188_416,
        }
    }

    fn frame(v: &mut ViewerState, now_ms: u64) -> vf_gpui::scene::SceneFrame {
        let pal = Palette2026::dark();
        let mut scene = SceneBuilder::new(1440.0, 900.0, 1.0);
        v.settle(now_ms);
        v.render(&mut scene, &pal, &FixedMeasurer, Rect::new(0.0, 0.0, 1440.0, 900.0), false, false, now_ms);
        scene.finish()
    }

    #[test]
    fn viewer_grows_from_the_thumbnail_settles_and_returns_on_close() {
        let mut v = ViewerState::default();
        let thumb = Rect::new(300.0, 400.0, 102.0, 64.0);
        v.open(vec![item("shot.png"), item("two.png")], 0, Some(thumb), 1_000);
        frame(&mut v, 1_000);
        assert_eq!(v.image_rect, thumb);
        assert!(v.is_animating(1_100));
        frame(&mut v, 1_100);
        assert!(v.image_rect.w > thumb.w && v.image_rect.w < 1376.0);
        let desktop = frame(&mut v, 1_000 + M_MOVE);
        let close = desktop.hit_regions.iter().find(|hit| hit.action == "viewer:close").unwrap().rect;
        assert_eq!((close.w, close.h), (28.0, 28.0));
        // 2880×1800 fits 1376×836 at a scale of 836 / 1800.
        let fit = 836.0 / 1800.0;
        assert!((v.image_rect.h - 836.0).abs() < 0.5 && (v.image_rect.w - 2880.0 * fit).abs() < 0.5);
        assert!(!v.is_animating(1_000 + M_MOVE));

        v.toggle_zoom();
        frame(&mut v, 1_300);
        assert_eq!((v.image_rect.w, v.image_rect.h), (2880.0, 1800.0));
        v.step(1);
        assert!(v.is_fit());
        assert_eq!(v.current().map(|i| i.name.as_str()), Some("two.png"));

        v.close(1_400);
        assert!(!v.is_open());
        frame(&mut v, 1_400 + VIEWER_CLOSE_MS / 2);
        assert!(v.is_animating(1_400 + VIEWER_CLOSE_MS / 2));
        let done = frame(&mut v, 1_400 + VIEWER_CLOSE_MS);
        assert!(done.overlay.is_empty());
        assert!(!v.is_animating(1_400 + VIEWER_CLOSE_MS));
    }

    #[test]
    fn touch_viewer_reserves_room_for_two_digit_counts_and_tall_images() {
        use vf_gpui::scene::DrawCommand;

        let mut v = ViewerState::default();
        let mut tall = item("tall.png");
        tall.size = Some([1000, 2400]);
        v.open(vec![tall; 12], 8, None, 0);
        v.step(1);

        let mut scene = SceneBuilder::new(390.0, 844.0, 2.0);
        let viewport = Rect::new(0.0, 0.0, 390.0, 844.0);
        v.render(&mut scene, &Palette2026::light(), &FixedMeasurer, viewport, true, true, 0);
        let frame = scene.finish();
        let label_w = frame.overlay.iter().find_map(|cmd| match cmd {
            DrawCommand::Text { text, max_width: Some(w), size, .. } if text == "10 / 12" => {
                Some((*w, FixedMeasurer.measure_width(text, *size, true, FontWeight::Regular)))
            }
            _ => None,
        }).expect("the viewer shows the full counter");
        let (center_w, text_w) = label_w;
        assert!(center_w >= text_w + 16.0 && center_w > 46.5);
        let target = |action| frame.hit_regions.iter().find(|h| h.action == action).unwrap().rect;
        let previous = target("viewer:previous");
        let next = target("viewer:next");
        for r in [previous, next] {
            assert_eq!((r.w, r.h), (44.0, 44.0));
        }
        assert!(next.x - previous.right() >= center_w - 0.01);
        assert!(v.image_rect.bottom() <= previous.y - 4.0);
    }

    #[test]
    fn a_single_image_sits_on_the_opaque_stage_with_its_zoom_on_a_caption_chip() {
        use vf_gpui::scene::DrawCommand;

        let dark = Palette2026::dark();
        assert_eq!(dark.bg0.a, 255);
        let mut v = ViewerState::default();
        v.open(vec![item("shot.png"), item("two.png")], 0, None, 0);
        // 2880×1800 fits 1376×836, so Fit shows 46% and actual pixels show 100%.
        for (zoomed, zoom) in [(false, "46%"), (true, "100%")] {
            if zoomed { v.toggle_zoom(); }
            let f = frame(&mut v, 500);
            let fills: Vec<_> = f.overlay.iter().enumerate().filter_map(|(i, cmd)| match cmd {
                DrawCommand::FillRect { rect, color, radius } => Some((i, *rect, color.as_str(), *radius)),
                _ => None,
            }).collect();
            assert_eq!(fills[0].1, Rect::new(0.0, 0.0, 1440.0, 900.0));
            assert_eq!(fills[0].2, dark.bg0.to_css(), "the steady stage is opaque");
            let text = |label: &str| f.overlay.iter().enumerate().find_map(|(i, cmd)| match cmd {
                DrawCommand::Text { x, y, text, .. } if text == label => Some((i, *x, *y)),
                _ => None,
            }).unwrap_or_else(|| panic!("no {label}"));
            let (name_at, x, y) = text("shot.png");
            let (zoom_at, zx, _) = text(zoom);
            let chip = fills.iter().find(|(_, rect, color, radius)| *color == dark.float.to_css()
                && *radius == crate::tokens::R_CHIP && rect.contains(x, y + 1.0)).expect("caption chip");
            assert!(chip.0 < name_at && chip.0 < zoom_at && chip.1.contains(zx, y + 1.0));
            assert_eq!((x - chip.1.x, chip.1.h), (8.0, TypeRole::mono_meta().line_height + 6.0));
            text("1 / 2");
            for action in ["viewer:previous", "viewer:next", "viewer:toggle_compare"] {
                assert!(f.hit_regions.iter().any(|hit| hit.action == action), "{action}");
            }
        }
        v.toggle_compare();
        assert!(!v.compare.is_empty());
        v.toggle_compare();
        assert_eq!(v.current(), Some(&item("shot.png")));
    }

    #[test]
    fn actual_pixels_put_one_image_pixel_on_one_device_pixel() {
        let mut v = ViewerState::default();
        v.open(vec![item("shot.png")], 0, None, 0);
        let pal = Palette2026::dark();
        let mut scene = SceneBuilder::new(1440.0, 900.0, 2.0);
        v.render(&mut scene, &pal, &FixedMeasurer, Rect::new(0.0, 0.0, 1440.0, 900.0), false, false, 500);
        v.toggle_zoom();
        let mut scene = SceneBuilder::new(1440.0, 900.0, 2.0);
        v.render(&mut scene, &pal, &FixedMeasurer, Rect::new(0.0, 0.0, 1440.0, 900.0), false, false, 600);
        assert_eq!((v.image_rect.w, v.image_rect.h), (1440.0, 900.0), "2880 image pixels on 2880 device pixels");
    }

    #[test]
    fn a_still_press_toggles_zoom_and_a_drag_pans_only_when_zoomed() {
        let mut v = ViewerState::default();
        v.open(vec![item("shot.png")], 0, None, 0);
        frame(&mut v, 500);
        v.press(700.0, 450.0, None);
        v.drag(701.0, 451.0);
        v.release();
        assert!(!v.is_fit());
        frame(&mut v, 600);
        v.press(700.0, 450.0, None);
        v.drag(600.0, 400.0);
        v.release();
        assert!(!v.is_fit(), "a drag never toggles");
        frame(&mut v, 700);
        assert!((v.image_rect.x - (32.0 + (1376.0 - 2880.0) * 0.5 - 100.0)).abs() < 0.5);
        v.wheel(720.0, 450.0, 4000.0);
        assert!(v.is_fit(), "zooming out stops at the fitted size");
    }

    #[test]
    fn compare_cells_follow_the_available_aspect_ratio() {
        for (width, height, count, columns) in [
            (1440.0, 900.0, 2, 2), (390.0, 844.0, 2, 1),
            (1440.0, 900.0, 3, 2), (390.0, 844.0, 3, 2),
            (1440.0, 900.0, 4, 2), (390.0, 844.0, 4, 2),
        ] {
            let avail = Rect::new(12.0, 68.0, width, height);
            let first = compare_cell(avail, count, 0);
            let rows = count.div_ceil(columns);
            assert_eq!(first.w * columns as f32 + 8.0 * (columns - 1) as f32, avail.w);
            assert_eq!(first.h * rows as f32 + 8.0 * (rows - 1) as f32, avail.h);
            for slot in 0..count {
                let cell = compare_cell(avail, count, slot);
                assert_eq!(cell.x, first.x + (first.w + 8.0) * (slot % columns) as f32);
                assert_eq!(cell.y, first.y + (first.h + 8.0) * (slot / columns) as f32);
            }
        }
    }

    #[test]
    fn compare_rows_fit_their_images_and_keep_the_same_bounds_at_actual_size() {
        use vf_gpui::scene::DrawCommand;
        for (width, height, count, narrow) in [
            (1440.0, 900.0, 2, false), (1024.0, 768.0, 4, false), (390.0, 844.0, 2, true),
        ] {
            let mut v = ViewerState::default();
            let square = ViewerItem { size: Some([1024, 1024]), ..item("Square") };
            let wide = ViewerItem { size: Some([1024, 768]), ..item("Wide") };
            let items = (0..count).map(|i| if i % 2 == 0 { square.clone() } else { wide.clone() }).collect();
            v.open_compare(items, 0, None, 0, true);
            let viewport = Rect::new(0.0, 0.0, width, height);
            let render = |v: &mut ViewerState| {
                let mut scene = SceneBuilder::new(width, height, 2.0);
                v.render(&mut scene, &Palette2026::dark(), &FixedMeasurer, viewport, narrow, narrow, 0);
                scene.finish()
            };
            let fit = render(&mut v);
            let cells: Vec<_> = (0..count).map(|i| {
                let g = v.geometry(i, true).unwrap();
                let image = g.image(1.0, (0.0, 0.0));
                assert!((g.cell.y - image.y).abs() < 0.001);
                assert!((g.cell.bottom() - image.bottom()).abs() < 0.001);
                g.cell
            }).collect();
            let top = 16.0 + TOUCH_TARGET + 8.0;
            let bottom = viewer_footer_top(viewport, narrow, true) - 8.0;
            let cells_bottom = cells.iter().map(|rect| rect.bottom()).fold(0.0, f32::max);
            assert!((cells[0].y - VIEWER_TITLE_H - top - (bottom - cells_bottom)).abs() < 0.001);
            if width == 1440.0 {
                assert_eq!((cells[0].w, cells[0].h), (684.0, 684.0));
                assert!(fit.overlay.iter().any(|cmd| matches!(cmd, DrawCommand::Text { text, .. } if text == "1 / 2  134%")));
            }
            v.toggle_zoom();
            let actual = render(&mut v);
            assert!(actual.overlay.iter().any(|cmd| matches!(cmd, DrawCommand::Text { text, .. } if text.ends_with("  100%"))));
            for (i, cell) in cells.into_iter().enumerate() { assert_eq!(v.geometry(i, false).unwrap().cell, cell); }
        }
    }

    #[test]
    fn compare_wheel_and_drag_keep_the_same_crop_at_both_resolutions() {
        let mut v = ViewerState::default();
        let image = |pixels| ViewerItem { size: Some([pixels, pixels]), ..item("Square") };
        v.open_compare(vec![image(1024), image(2048)], 0, None, 0, true);
        frame(&mut v, 0);
        let first = v.geometry(0, true).unwrap();
        let second = v.geometry(1, true).unwrap();
        let (x, y) = (first.cell.x + first.cell.w * 0.5 + 40.0, first.cell.y + first.cell.h * 0.5 + 20.0);
        let fit = first.image(1.0, (0.0, 0.0));
        v.wheel(x, y, -350.0);
        let zoomed = first.image(v.zoom.unwrap(), v.pan);
        assert!(((x - fit.x) / fit.w - (x - zoomed.x) / zoomed.w).abs() < 1e-6);
        assert!(((y - fit.y) / fit.h - (y - zoomed.y) / zoomed.h).abs() < 1e-6);
        let assert_same_crop = |v: &ViewerState| {
            let k = v.zoom.unwrap();
            let a = first.image(k, v.pan);
            let b = second.image(k, v.pan);
            assert_eq!((a.w, a.h), (b.w, b.h));
            assert!(((a.x - first.cell.x) - (b.x - second.cell.x)).abs() < 0.001);
            assert!(((a.y - first.cell.y) - (b.y - second.cell.y)).abs() < 0.001);
        };
        assert_same_crop(&v);
        v.press(x, y, None);
        v.drag(x - 80.0, y + 40.0);
        v.release();
        assert_same_crop(&v);
        v.press(x, y, None);
        v.drag(x - 10_000.0, y + 10_000.0);
        v.release();
        assert_eq!(v.pan, (-0.5, 0.5));
        assert_same_crop(&v);
        v.wheel(x, y, -10_000.0);
        assert_eq!(v.zoom, Some(MAX_SCALE / second.fit_scale));
        v.wheel(x, y, 10_000.0);
        assert!(v.is_fit());
        assert_eq!(v.pan, (0.0, 0.0));
    }

    #[test]
    fn compare_wheel_reaches_actual_pixels_for_a_four_times_larger_image() {
        let mut v = ViewerState::default();
        let image = |pixels| ViewerItem { size: Some([pixels, pixels]), ..item("Square") };
        v.open_compare(vec![image(1024), image(2048), image(4096), image(1024)], 0, None, 0, true);
        let viewport = Rect::new(0.0, 0.0, 390.0, 844.0);
        let mut scene = SceneBuilder::new(viewport.w, viewport.h, 2.0);
        v.render(&mut scene, &Palette2026::dark(), &FixedMeasurer, viewport, true, true, 0);
        let largest = v.geometry(2, true).unwrap();
        let first = v.geometry(0, true).unwrap().cell;
        let (x, y) = (first.x + first.w * 0.5, first.y + first.h * 0.5);
        let actual = v.actual_scale() / largest.fit_scale;
        assert!(actual > MAX_SCALE);
        v.wheel(x, y, -actual.ln() / 0.002);
        assert!((largest.image(v.zoom.unwrap(), v.pan).w - 2048.0).abs() < 0.001);
        let transform = (v.zoom, v.pan);
        v.focus_cell(2);
        assert_eq!((v.zoom, v.pan), transform);
    }

    #[test]
    fn compare_zoom_clips_images_below_their_title_bands() {
        use vf_gpui::scene::DrawCommand;
        let mut v = ViewerState::default();
        v.open_compare(vec![item("First.png"), item("Second.png")], 0, None, 0, true);
        frame(&mut v, 0);
        v.toggle_zoom();
        let scene = frame(&mut v, 0);
        let mut pictures = 0;
        for commands in scene.overlay.windows(3) {
            if let [DrawCommand::PushClip { rect }, DrawCommand::Image { rect: image, radius, .. }, DrawCommand::PopClip] = commands {
                let body = v.geometry(pictures, false).unwrap().cell.snap(1.0);
                assert_eq!(*rect, body);
                assert!(image.y < body.y && image.bottom() > body.bottom());
                assert_eq!(*radius, 0.0);
                let title_y = body.y - VIEWER_TITLE_H;
                assert!(scene.overlay.iter().any(|command| {
                    matches!(command, DrawCommand::Text { text, y, .. }
                        if text == &v.items[pictures].name && *y == title_y)
                }));
                pictures += 1;
            }
        }
        assert_eq!(pictures, 2);
    }

    #[test]
    fn compare_click_focuses_then_toggles_actual_pixels() {
        let mut v = ViewerState::default();
        v.open_compare(vec![item("A"), item("B")], 0, None, 0, true);
        frame(&mut v, 0);
        v.press(1024.0, 440.0, Some(1));
        v.drag(1024.0 + CLICK_SLOP, 440.0);
        v.release();
        assert_eq!(v.index, 0);
        v.press(1024.0, 440.0, Some(1));
        v.release();
        assert_eq!(v.index, 1);
        assert!(v.is_fit());
        v.press(1024.0, 440.0, None);
        v.release();
        let g = v.geometry(1, false).unwrap();
        assert_eq!(v.zoom, Some(v.actual_scale() / g.fit_scale));
        assert!((g.image(v.zoom.unwrap(), v.pan).w - 2880.0).abs() < 0.001);
        v.press(1024.0, 440.0, None);
        v.release();
        assert!(v.is_fit());
    }

    #[test]
    fn compare_steps_slide_the_window_and_wrap_at_batch_ends() {
        let mut v = ViewerState::default();
        v.open_compare(vec![item("A"); 6], 3, None, 0, true);
        assert_eq!(v.compare, [0, 1, 2, 3]);
        for (delta, active, expected) in [
            (1, 4, [1, 2, 3, 4]), (1, 5, [2, 3, 4, 5]),
            (1, 0, [0, 1, 2, 3]), (-1, 5, [2, 3, 4, 5]),
        ] {
            v.step(delta);
            assert_eq!(v.index, active);
            assert_eq!(v.compare, expected);
        }
        v.toggle_compare();
        assert!(v.compare.is_empty());
        v.toggle_compare();
        assert_eq!(v.compare, [2, 3, 4, 5]);
        v.close(0);
        assert!(v.compare.is_empty());
        v.open_compare(vec![item("A")], 99, None, 0, true);
        v.toggle_compare();
        assert!(v.is_open() && v.compare.is_empty());
        v.open_compare(vec![item("A"); 6], 99, None, 0, true);
        assert_eq!(v.compare, [2, 3, 4, 5]);
        assert_eq!(v.index, 5);
    }

    #[test]
    fn a_tooltip_caption_keeps_its_size_and_bytes_whole() {
        let long = ViewerItem {
            name: "截图-一个非常非常非常长的文件名称-2026-12-14-final.png".to_owned(),
            ..item("x")
        };
        let tip = tooltip_caption(&FixedMeasurer, &long);
        assert!(tip.ends_with(".png  2880×1800  184.0 KB") && tip.contains('…'), "{tip}");
        assert_eq!(tooltip_caption(&FixedMeasurer, &item("a.png")), "a.png  2880×1800  184.0 KB");
    }

    #[test]
    fn caption_keeps_the_extension_when_shortened() {
        assert_eq!(caption(&item("a.png")), "a.png  2880×1800  184.0 KB");
        let long = "截图-一个非常非常非常长的文件名称-2026-12-14-final.png";
        let shown = truncate_middle(&FixedMeasurer, long, 11.0, FontWeight::Regular, 160.0);
        assert!(shown.contains('…') && shown.ends_with(".png"), "{shown}");
        assert!(FixedMeasurer.measure_width(&shown, 11.0, true, FontWeight::Regular) <= 160.0);
    }
}
