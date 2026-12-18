use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::NonNull;

use objc2_core_foundation::{CFRetained, CGPoint, CGRect};
use objc2_core_graphics::{
    CGBitmapContextCreate, CGColorSpace, CGContext, CGGlyph, CGImageAlphaInfo,
    CGImageByteOrderInfo, kCGColorSpaceSRGB,
};
use objc2_core_text::{CTFont, CTFontOrientation};

const GRAY_INITIAL: u32 = 2048;
const COLOR_INITIAL: u32 = 1024;
const ATLAS_MAX: u32 = 4096;
const GLYPH_PAD: u32 = 1;

/// Quantizes horizontal device-pixel subpixel phase into 4 bins for small text (`<= 18px`).
pub fn subpixel_phase(size_px: f32, frac_device_x: f32) -> u8 {
    if size_px > 18.0 {
        return 0;
    }
    ((frac_device_x.rem_euclid(1.0) * 4.0).floor() as u8) & 3
}

/// Allocated glyph entry inside either the grayscale or color shelf atlas.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AtlasEntry {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub bearing_x: i32,
    pub bearing_y: i32,
    pub is_color: bool,
    pub generation: u64,
}

impl AtlasEntry {
    /// Computes the quad top-left in device pixels without double-applying subpixel offset.
    pub fn quad_origin_px(&self, dev_x: f32, baseline_dev_y: f32, size_px: f32) -> [f32; 2] {
        let x = if !self.is_color && size_px <= 18.0 {
            dev_x.floor()
        } else {
            dev_x
        };
        [
            x + self.bearing_x as f32,
            baseline_dev_y.round() - self.bearing_y as f32,
        ]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct GlyphKey {
    font_ptr: usize,
    glyph: CGGlyph,
    is_color: bool,
    dpr_q100: u32,
    phase: u8,
}

/// Growable shelf-packed pixel atlas with deterministic reset when full at `max_size`.
pub struct ShelfPage {
    pub width: u32,
    pub height: u32,
    pub max_size: u32,
    pub bytes_per_pixel: u32,
    pub pixels: Vec<u8>,
    cursor_x: u32,
    cursor_y: u32,
    shelf_height: u32,
    pub generation: u64,
    pub dirty: bool,
    pub dirty_y0: u32,
    pub dirty_y1: u32,
}

impl ShelfPage {
    pub fn new(initial: u32, max_size: u32, bytes_per_pixel: u32) -> Self {
        let len = (initial as usize)
            .saturating_mul(initial as usize)
            .saturating_mul(bytes_per_pixel as usize);
        Self {
            width: initial,
            height: initial,
            max_size: max_size.max(initial),
            bytes_per_pixel,
            pixels: vec![0; len],
            cursor_x: 0,
            cursor_y: 0,
            shelf_height: 0,
            generation: 1,
            dirty: false,
            dirty_y0: u32::MAX,
            dirty_y1: 0,
        }
    }

    /// Returns the number of active rows from row 0 through the current shelf.
    pub fn used_rows(&self) -> u32 {
        self.cursor_y
            .saturating_add(self.shelf_height)
            .min(self.height)
            .max(1)
    }

    /// Clears the dirty flag and row span after GPU upload.
    pub fn clear_dirty(&mut self) {
        self.dirty = false;
        self.dirty_y0 = u32::MAX;
        self.dirty_y1 = 0;
    }

    /// Allocates a `(w, h)` slot, growing up to `max_size` or clearing on overflow.
    pub fn allocate(&mut self, w: u32, h: u32) -> Option<(u32, u32)> {
        if w == 0 || h == 0 || w > self.max_size || h > self.max_size {
            return None;
        }
        let wrap = |p: &mut Self| {
            if p.cursor_x.saturating_add(w) > p.width {
                p.cursor_x = 0;
                p.cursor_y = p.cursor_y.saturating_add(p.shelf_height);
                p.shelf_height = 0;
            }
        };
        wrap(self);
        while self.cursor_y.saturating_add(h) > self.height || w > self.width {
            if self.grow() {
                wrap(self);
            } else {
                self.reset();
                break;
            }
        }
        if self.cursor_x.saturating_add(w) > self.width
            || self.cursor_y.saturating_add(h) > self.height
        {
            return None;
        }
        let pos = (self.cursor_x, self.cursor_y);
        self.cursor_x = self.cursor_x.saturating_add(w.saturating_add(GLYPH_PAD));
        self.shelf_height = self.shelf_height.max(h.saturating_add(GLYPH_PAD));
        Some(pos)
    }

    fn grow(&mut self) -> bool {
        if self.width >= self.max_size && self.height >= self.max_size {
            return false;
        }
        let (new_w, new_h) = (
            self.width.saturating_mul(2).min(self.max_size),
            self.height.saturating_mul(2).min(self.max_size),
        );
        let bpp = self.bytes_per_pixel as usize;
        let (old_stride, new_stride) = (
            (self.width as usize).saturating_mul(bpp),
            (new_w as usize).saturating_mul(bpp),
        );
        let mut next = vec![0u8; new_stride.saturating_mul(new_h as usize)];
        for row in 0..self.height as usize {
            let (s, d) = (
                row.saturating_mul(old_stride),
                row.saturating_mul(new_stride),
            );
            if let (Some(src), Some(dst)) = (
                self.pixels.get(s..s + old_stride),
                next.get_mut(d..d + old_stride),
            ) {
                dst.copy_from_slice(src);
            }
        }
        (self.width, self.height, self.pixels, self.dirty) = (new_w, new_h, next, true);
        self.dirty_y0 = 0;
        self.dirty_y1 = self.used_rows();
        true
    }

    fn reset(&mut self) {
        self.pixels.fill(0);
        (self.cursor_x, self.cursor_y, self.shelf_height, self.dirty) = (0, 0, 0, true);
        self.dirty_y0 = 0;
        self.dirty_y1 = 1;
        self.generation = self.generation.wrapping_add(1);
    }

    pub(crate) fn blit(&mut self, dst_x: u32, dst_y: u32, w: u32, h: u32, src: &[u8]) {
        let bpp = self.bytes_per_pixel as usize;
        let (src_stride, dst_stride) = (
            (w as usize).saturating_mul(bpp),
            (self.width as usize).saturating_mul(bpp),
        );
        for row in 0..h as usize {
            let s = row.saturating_mul(src_stride);
            let d = (dst_y as usize + row)
                .saturating_mul(dst_stride)
                .saturating_add((dst_x as usize).saturating_mul(bpp));
            if let (Some(ss), Some(ds)) = (
                src.get(s..s + src_stride),
                self.pixels.get_mut(d..d + src_stride),
            ) {
                ds.copy_from_slice(ss);
            }
        }
        self.dirty = true;
        self.dirty_y0 = self.dirty_y0.min(dst_y);
        self.dirty_y1 = self.dirty_y1.max(dst_y.saturating_add(h).min(self.height));
    }

    /// Reads the pixel bytes of one allocated rectangle for verification.
    pub fn slice_rect(&self, x: u32, y: u32, w: u32, h: u32) -> Vec<u8> {
        let bpp = self.bytes_per_pixel as usize;
        let (stride, row_bytes) = (
            (self.width as usize).saturating_mul(bpp),
            (w as usize).saturating_mul(bpp),
        );
        let mut out = Vec::with_capacity(row_bytes.saturating_mul(h as usize));
        for row in 0..h as usize {
            let off = (y as usize + row)
                .saturating_mul(stride)
                .saturating_add((x as usize).saturating_mul(bpp));
            if let Some(slice) = self.pixels.get(off..off + row_bytes) {
                out.extend_from_slice(slice);
            }
        }
        out
    }
}

/// Dual glyph atlas holding grayscale `R8Unorm` masks and `BGRA8Unorm` color emoji.
pub struct GlyphAtlas {
    pub gray: ShelfPage,
    pub color: ShelfPage,
    entries: HashMap<GlyphKey, AtlasEntry>,
    gray_fonts: HashMap<usize, CFRetained<CTFont>>,
    color_fonts: HashMap<usize, CFRetained<CTFont>>,
}

impl Default for GlyphAtlas {
    fn default() -> Self {
        Self::new()
    }
}

impl GlyphAtlas {
    pub fn new() -> Self {
        Self {
            gray: ShelfPage::new(GRAY_INITIAL, ATLAS_MAX, 1),
            color: ShelfPage::new(COLOR_INITIAL, ATLAS_MAX, 4),
            entries: HashMap::new(),
            gray_fonts: HashMap::new(),
            color_fonts: HashMap::new(),
        }
    }

    /// Rasterizes one glyph into the grayscale or color atlas and caches its slot.
    pub fn rasterize_glyph(
        &mut self,
        font: &CTFont,
        glyph: CGGlyph,
        is_color: bool,
        dpr: f32,
        frac_device_x: f32,
    ) -> Option<AtlasEntry> {
        let scale = f64::from(dpr.max(1.0));
        let phase = if is_color {
            0
        } else {
            subpixel_phase(unsafe { font.size() as f32 }, frac_device_x)
        };
        let key = GlyphKey {
            font_ptr: (font as *const CTFont) as usize,
            glyph,
            is_color,
            dpr_q100: (dpr * 100.0).round().clamp(100.0, 800.0) as u32,
            phase,
        };
        let page_gen = if is_color {
            self.color.generation
        } else {
            self.gray.generation
        };
        if let Some(cached) = self.entries.get(&key).copied()
            && cached.generation == page_gen
        {
            return Some(cached);
        }
        let mut bbox = CGRect::default();
        unsafe {
            font.bounding_rects_for_glyphs(
                CTFontOrientation::Default,
                NonNull::from(&glyph),
                &mut bbox,
                1,
            )
        };
        if bbox.size.width <= 0.0 || bbox.size.height <= 0.0 {
            return None;
        }
        let (min_x, min_y) = (
            (bbox.origin.x * scale).floor() as i32 - 1,
            (bbox.origin.y * scale).floor() as i32 - 1,
        );
        let (max_x, max_y) = (
            ((bbox.origin.x + bbox.size.width) * scale).ceil() as i32 + 2,
            ((bbox.origin.y + bbox.size.height) * scale).ceil() as i32 + 1,
        );
        let (w, h) = (
            u32::try_from(max_x.saturating_sub(min_x)).ok()?,
            u32::try_from(max_y.saturating_sub(min_y)).ok()?,
        );
        let bitmap = rasterize_bitmap(
            font,
            glyph,
            is_color,
            w,
            h,
            scale,
            min_x,
            min_y,
            f64::from(phase) * 0.25,
        )?;
        let (page, fonts) = if is_color {
            (&mut self.color, &mut self.color_fonts)
        } else {
            (&mut self.gray, &mut self.gray_fonts)
        };
        let prev_gen = page.generation;
        let (ax, ay) = page.allocate(w, h)?;
        if page.generation != prev_gen {
            self.entries.retain(|k, _| k.is_color != is_color);
            fonts.clear();
        }
        fonts
            .entry(key.font_ptr)
            .or_insert_with(|| unsafe { CFRetained::retain(NonNull::from(font)) });
        page.blit(ax, ay, w, h, &bitmap);
        let entry = AtlasEntry {
            x: ax,
            y: ay,
            width: w,
            height: h,
            bearing_x: min_x,
            bearing_y: max_y,
            is_color,
            generation: page.generation,
        };
        self.entries.insert(key, entry);
        Some(entry)
    }
}

#[allow(clippy::too_many_arguments)]
fn rasterize_bitmap(
    font: &CTFont,
    glyph: CGGlyph,
    is_color: bool,
    w: u32,
    h: u32,
    scale: f64,
    min_x: i32,
    min_y: i32,
    sub_x: f64,
) -> Option<Vec<u8>> {
    let bpp = if is_color { 4usize } else { 1usize };
    let stride = (w as usize).checked_mul(bpp)?;
    let mut buf = vec![0u8; stride.checked_mul(h as usize)?];
    let space = if is_color {
        unsafe { CGColorSpace::with_name(Some(kCGColorSpaceSRGB)) }
    } else {
        CGColorSpace::new_device_gray()
    }?;
    let info = if is_color {
        CGImageByteOrderInfo::Order32Little.0 | CGImageAlphaInfo::PremultipliedFirst.0
    } else {
        CGImageAlphaInfo::None.0
    };
    let ctx = unsafe {
        CGBitmapContextCreate(
            buf.as_mut_ptr().cast::<c_void>(),
            w as usize,
            h as usize,
            8,
            stride,
            Some(&space),
            info,
        )
    }?;
    CGContext::set_allows_antialiasing(Some(&ctx), true);
    CGContext::set_should_antialias(Some(&ctx), true);
    CGContext::set_allows_font_smoothing(Some(&ctx), false);
    CGContext::set_should_smooth_fonts(Some(&ctx), false);
    CGContext::set_allows_font_subpixel_positioning(Some(&ctx), true);
    CGContext::set_should_subpixel_position_fonts(Some(&ctx), true);
    if !is_color {
        CGContext::set_gray_fill_color(Some(&ctx), 1.0, 1.0);
    }
    CGContext::scale_ctm(Some(&ctx), scale, scale);
    let pos = CGPoint::new(
        (-f64::from(min_x) + sub_x) / scale,
        -f64::from(min_y) / scale,
    );
    unsafe { font.draw_glyphs(NonNull::from(&glyph), NonNull::from(&pos), 1, &ctx) };
    Some(buf)
}

#[cfg(test)]
mod tests {
    use vf_gpui::scene::FontWeight;

    use crate::core_text::CoreTextMeasurer;

    use super::{AtlasEntry, GlyphAtlas, ShelfPage, subpixel_phase};

    #[test]
    fn rasterizes_latin_cjk_and_color_emoji_into_dual_atlases() {
        let measurer = CoreTextMeasurer::new();
        let mut atlas = GlyphAtlas::new();
        for (sample, expect_color) in [("H", false), ("直", false), ("🚀", true)] {
            let line = measurer.shape_line(sample, 16.0, false, FontWeight::Regular, false);
            let glyph = line.glyphs.first().expect("shaped glyph");
            assert_eq!(glyph.is_color, expect_color, "color flag for {sample}");
            let entry = atlas
                .rasterize_glyph(&glyph.font, glyph.glyph, glyph.is_color, 2.0, 0.25)
                .expect("rasterized atlas entry");
            assert_eq!(entry.is_color, expect_color);
            let pixels = if expect_color {
                atlas
                    .color
                    .slice_rect(entry.x, entry.y, entry.width, entry.height)
            } else {
                atlas
                    .gray
                    .slice_rect(entry.x, entry.y, entry.width, entry.height)
            };
            assert!(pixels.iter().any(|&b| b > 0), "blank bitmap for {sample}");
        }
    }

    #[test]
    fn retains_fallback_fonts_across_line_drop_and_clears_on_reset() {
        let measurer = CoreTextMeasurer::new();
        let mut atlas = GlyphAtlas::new();
        atlas.gray = ShelfPage::new(64, 64, 1);
        let fallback_ptr = {
            let line = measurer.shape_line("直", 16.0, false, FontWeight::Regular, false);
            let glyph = line.glyphs.first().expect("cjk glyph");
            let font_ref: &objc2_core_text::CTFont = &glyph.font;
            let ptr = (font_ref as *const objc2_core_text::CTFont) as usize;
            atlas
                .rasterize_glyph(&glyph.font, glyph.glyph, false, 2.0, 0.0)
                .expect("slot");
            ptr
        };
        assert!(atlas.gray_fonts.contains_key(&fallback_ptr));
        let retained = atlas.gray_fonts.get(&fallback_ptr).expect("retained font");
        assert!(unsafe { retained.size() } > 0.0);

        let line2 = measurer.shape_line("H", 16.0, false, FontWeight::Regular, false);
        let glyph2 = line2.glyphs.first().expect("latin glyph");
        let _ = atlas.gray.allocate(60, 60);
        let _ = atlas
            .rasterize_glyph(&glyph2.font, glyph2.glyph, false, 2.0, 0.0)
            .expect("reset slot");
        assert!(!atlas.gray_fonts.contains_key(&fallback_ptr));
        assert_eq!(atlas.gray_fonts.len(), 1);
    }

    #[test]
    fn quad_origin_avoids_subpixel_double_shift() {
        let gray = AtlasEntry {
            x: 0,
            y: 0,
            width: 10,
            height: 12,
            bearing_x: 2,
            bearing_y: 11,
            is_color: false,
            generation: 1,
        };
        assert_eq!(gray.quad_origin_px(10.75, 20.4, 14.0), [12.0, 9.0]);
        assert_eq!(gray.quad_origin_px(10.75, 20.6, 20.0), [12.75, 10.0]);
        let color = AtlasEntry {
            is_color: true,
            ..gray
        };
        assert_eq!(color.quad_origin_px(10.75, 20.4, 14.0), [12.75, 9.0]);
    }

    #[test]
    fn shelf_wraps_grows_and_resets_without_overflow() {
        let mut page = ShelfPage::new(32, 64, 1);
        let a = page.allocate(20, 12).expect("slot a");
        let b = page.allocate(20, 12).expect("slot b wraps to next shelf");
        assert_eq!(a, (0, 0));
        assert_eq!(b.0, 0);
        assert!(b.1 >= 12);
        let c = page
            .allocate(20, 20)
            .expect("slot c triggers growth to 64x64");
        assert_eq!((page.width, page.height), (64, 64));
        assert!(c.0 + 20 <= page.width && c.1 + 20 <= page.height);
        let gen_before = page.generation;
        for _ in 0..32 {
            let slot = page
                .allocate(24, 24)
                .expect("allocation succeeds via reset");
            assert!(slot.0 + 24 <= page.width && slot.1 + 24 <= page.height);
        }
        assert!(page.generation > gen_before);
        assert!(page.allocate(65, 10).is_none());
        assert_eq!(subpixel_phase(14.0, 0.51), 2);
        assert_eq!(subpixel_phase(20.0, 0.51), 0);
    }
}
