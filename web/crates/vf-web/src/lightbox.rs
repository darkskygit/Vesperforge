//! The image viewer: an image grows out of its thumbnail over a fixed scrim, fits the window or
//! shows its own pixels, and zooms and pans under the pointer.

use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, HitHoverStyle, ICON_STROKE, IconId, LayerId, SceneBuilder};
use vf_gpui::text::TextMeasurer;
use vf_gpui::theme::Color;

use crate::tokens::{M_MOVE, Palette2026, RectExt, TOUCH_TARGET, TypeRole, VIEWER_SCRIM, truncate_end};
use crate::ui::{META_GAP, MetaOverflow, block_hits, hit_styled, hit_with_tooltip, lerp_rect, meta_row};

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

#[derive(Clone, Debug, Default)]
struct Press {
    x: f32,
    y: f32,
    pan: (f32, f32),
    moved: bool,
}

/// The open viewer. Empty `items` means closed.
#[derive(Clone, Debug, Default)]
pub struct ViewerState {
    items: Vec<ViewerItem>,
    index: usize,
    /// The thumbnail the image grows from and returns to.
    origin: Option<Rect>,
    opened_at: u64,
    closing_at: Option<u64>,
    /// `None` fits the image to the window. Otherwise CSS pixels per image pixel.
    zoom: Option<f32>,
    pan: (f32, f32),
    press: Option<Press>,
    /// Geometry of the last frame, for zoom and pan.
    fit_scale: f32,
    natural: (f32, f32),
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
        if self.reduced_motion {
            self.items.clear();
        } else {
            self.closing_at = Some(now_ms);
        }
    }

    /// Shows the next (`1`) or previous (`-1`) image, fitted.
    pub fn step(&mut self, delta: i32) {
        if !self.is_open() || self.items.len() < 2 {
            return;
        }
        let n = self.items.len() as i32;
        self.index = (self.index as i32 + delta).rem_euclid(n) as usize;
        self.zoom = None;
        self.pan = (0.0, 0.0);
        // The thumbnail of another image is elsewhere, so the image closes in place.
        self.origin = None;
    }

    /// Switches between fitting the window and the image's own pixels: one image pixel on one
    /// device pixel, so a high density screen shows a screenshot pixel for pixel.
    pub fn toggle_zoom(&mut self) {
        self.zoom = if self.zoom.is_some() { None } else { Some(self.actual_scale()) };
        self.pan = (0.0, 0.0);
    }

    /// CSS pixels per image pixel at the image's own size.
    pub fn actual_scale(&self) -> f32 {
        1.0 / if self.dpr > 0.0 { self.dpr } else { 1.0 }
    }

    /// Zooms around the pointer. `delta_y` is a wheel delta in CSS pixels.
    pub fn wheel(&mut self, x: f32, y: f32, delta_y: f32) {
        if !self.is_open() || self.natural.0 <= 0.0 {
            return;
        }
        let cur = self.zoom.unwrap_or(self.fit_scale);
        let min = self.fit_scale.min(self.actual_scale());
        let next = (cur * (-delta_y * 0.002).exp()).clamp(min, MAX_SCALE);
        // Keep the image point under the pointer still.
        let r = self.image_rect;
        let (cx, cy) = (r.x + r.w * 0.5, r.y + r.h * 0.5);
        let k = next / cur;
        self.pan.0 += (x - cx) * (1.0 - k);
        self.pan.1 += (y - cy) * (1.0 - k);
        self.zoom = if (next - self.fit_scale).abs() < 1e-3 { None } else { Some(next) };
        if self.zoom.is_none() {
            self.pan = (0.0, 0.0);
        }
    }

    /// A press on the image. A press that does not move toggles the zoom when it ends.
    pub fn press(&mut self, x: f32, y: f32) {
        self.press = Some(Press {
            x,
            y,
            pan: self.pan,
            moved: false,
        });
    }

    pub fn is_pressed(&self) -> bool {
        self.press.is_some()
    }

    pub fn drag(&mut self, x: f32, y: f32) {
        let zoomed = self.zoom.is_some();
        if let Some(p) = self.press.as_mut() {
            let (dx, dy) = (x - p.x, y - p.y);
            if dx.abs() > CLICK_SLOP || dy.abs() > CLICK_SLOP {
                p.moved = true;
            }
            if p.moved && zoomed {
                self.pan = (p.pan.0 + dx, p.pan.1 + dy);
            }
        }
    }

    pub fn release(&mut self) {
        if let Some(p) = self.press.take()
            && !p.moved
        {
            self.toggle_zoom();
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

    fn target_rect(&mut self, viewport: Rect, narrow: bool) -> Rect {
        let inset = if narrow { 12.0 } else { 32.0 };
        let avail = Rect::new(viewport.x + inset, viewport.y + inset, (viewport.w - inset * 2.0).max(1.0), (viewport.h - inset * 2.0).max(1.0));
        let (iw, ih) = self
            .current()
            .and_then(|item| item.size)
            .map_or((avail.w.min(avail.h), avail.w.min(avail.h)), |[w, h]| (w.max(1) as f32, h.max(1) as f32));
        self.natural = (iw, ih);
        self.fit_scale = (avail.w / iw).min(avail.h / ih).min(1.0);
        let scale = self.zoom.unwrap_or(self.fit_scale);
        let (w, h) = (iw * scale, ih * scale);
        // An image smaller than the window stays centered; a larger one pans within its edges.
        let clamp_pan = |pan: f32, size: f32, room: f32| {
            let slack = ((size - room) * 0.5).max(0.0);
            pan.clamp(-slack, slack)
        };
        self.pan = (clamp_pan(self.pan.0, w, viewport.w), clamp_pan(self.pan.1, h, viewport.h));
        Rect::new(
            avail.x + (avail.w - w) * 0.5 + self.pan.0,
            avail.y + (avail.h - h) * 0.5 + self.pan.1,
            w,
            h,
        )
    }

    /// Draws the viewer on the overlay layer.
    pub fn render(
        &mut self,
        scene: &mut SceneBuilder,
        pal: &Palette2026,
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
        let navigation = coarse && self.items.len() > 1;
        let image_viewport = if navigation && self.zoom.is_none() {
            Rect { h: (viewport.h - TypeRole::mono_meta().line_height - TOUCH_TARGET - 12.0).max(1.0), ..viewport }
        } else { viewport };
        let target = self.target_rect(image_viewport, narrow);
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
                let p = if self.reduced_motion {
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
        scene.fill_rect(viewport, VIEWER_SCRIM.faded(t), 0.0);
        let Some(item) = self.items.get(self.index).cloned() else {
            scene.set_layer(layer);
            return;
        };
        let closing = self.closing_at.is_some();
        if closing {
            // Nothing takes a click while the image returns.
            block_hits(scene, viewport, "viewer:closing");
        } else {
            hit_styled(scene, viewport, "viewer:scrim", "", HitHoverStyle::None);
        }
        scene.image_cover(&item.hash, rect, 10.0);
        if !closing {
            hit_styled(scene, rect, "viewer:image", "", HitHoverStyle::None);
            let white = Color::rgb(255, 255, 255);
            let close = Rect::new(viewport.right() - 16.0 - 28.0, viewport.y + 16.0, 28.0, 28.0);
            let m = scene.motion("viewer:close");
            let close_bg = if coarse {
                white.mix(crate::ui::media::VIEWER_CONTROL_BG, 0.10 * m.hover)
            } else {
                white.faded(0.10 + 0.10 * m.hover)
            };
            scene.fill_rect(close, close_bg, crate::tokens::R_DECK);
            scene.mark_hit_styled_with_radius("viewer:close", 14.0);
            scene.icon(IconId::X, Rect::new(close.x + 7.0, close.y + 7.0, 14.0, 14.0), white.faded(0.85), ICON_STROKE);
            hit_with_tooltip(scene, close, "viewer:close", "", "Close", Some("esc"));
            let tm = TypeRole::mono_meta();
            let inset = if narrow { 12.0 } else { 16.0 };
            let max_w = (viewport.w - inset * 2.0).max(40.0);
            if navigation {
                crate::ui::media::viewer_navigation(scene, measurer, viewport, inset, self.index + 1, self.items.len());
            }
            let mut parts = caption_parts(&item);
            if !item.name.is_empty() {
                let suffix_w = parts[1..].iter().map(|part| measurer.measure_width(part, tm.size, true) + META_GAP).sum::<f32>();
                let room = (max_w - suffix_w).max(24.0);
                parts[0] = truncate_middle(measurer, &item.name, tm.size, room);
            }
            meta_row(
                scene, measurer, Rect::new(viewport.x + inset, viewport.bottom() - inset - tm.line_height, max_w, tm.line_height), tm,
                parts.iter().map(|part| (part, white.faded(0.7 * t))), MetaOverflow::Ellipsis, false, FontWeight::Regular,
            );
        }
        let _ = pal;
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
    if item.name.is_empty() || measurer.measure_width(&full, tm.size, false) <= max_w {
        return full;
    }
    let suffix = &full[item.name.len()..];
    let room = (max_w - measurer.measure_width(suffix, tm.size, false)).max(24.0);
    format!("{}{suffix}", truncate_middle_with(measurer, &item.name, tm.size, false, room))
}

/// Shortens `text` in the middle so the file name keeps its start and its extension.
pub fn truncate_middle(measurer: &dyn TextMeasurer, text: &str, size: f32, max_w: f32) -> String {
    truncate_middle_with(measurer, text, size, true, max_w)
}

fn truncate_middle_with(measurer: &dyn TextMeasurer, text: &str, size: f32, mono: bool, max_w: f32) -> String {
    if measurer.measure_width(text, size, mono) <= max_w {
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
        if measurer.measure_width(&probe, size, mono) <= max_w {
            return probe;
        }
    }
    truncate_end(measurer, text, size, mono, max_w)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FixedMeasurer;

    impl TextMeasurer for FixedMeasurer {
        fn measure_width(&self, text: &str, size: f32, _mono: bool) -> f32 {
            text.chars().count() as f32 * size * 0.6
        }

        fn measure_weighted(&self, text: &str, size: f32, mono: bool, _weight: FontWeight) -> f32 {
            self.measure_width(text, size, mono)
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
        frame(&mut v, 1_000 + M_MOVE);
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
                Some((*w, FixedMeasurer.measure_width(text, *size, true)))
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
        v.press(700.0, 450.0);
        v.drag(701.0, 451.0);
        v.release();
        assert!(!v.is_fit());
        frame(&mut v, 600);
        v.press(700.0, 450.0);
        v.drag(600.0, 400.0);
        v.release();
        assert!(!v.is_fit(), "a drag never toggles");
        frame(&mut v, 700);
        assert!((v.image_rect.x - (32.0 + (1376.0 - 2880.0) * 0.5 - 100.0)).abs() < 0.5);
        v.wheel(720.0, 450.0, 4000.0);
        assert!(v.is_fit(), "zooming out stops at the fitted size");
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
        let shown = truncate_middle(&FixedMeasurer, long, 11.0, 160.0);
        assert!(shown.contains('…') && shown.ends_with(".png"), "{shown}");
        assert!(FixedMeasurer.measure_width(&shown, 11.0, true) <= 160.0);
    }
}
