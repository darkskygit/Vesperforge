use std::cell::RefCell;
use std::collections::HashMap;
use std::ptr::{NonNull, null, null_mut};
use std::rc::Rc;

use objc2_core_foundation::{
    CFAttributedString, CFDictionary, CFNumber, CFRange, CFRetained, CFString, CFType, CGPoint,
    CGRect,
};
use objc2_core_graphics::CGGlyph;
use objc2_core_text::{
    CTFont, CTFontDescriptor, CTFontOrientation, CTFontSymbolicTraits, CTFontUIFontType, CTLine,
    CTRun, kCTFontAttributeName, kCTFontTraitsAttribute, kCTFontWeightTrait, kCTKernAttributeName,
};
use vf_gpui::scene::FontWeight;
use vf_gpui::text::TextMeasurer;

const MAX_WIDTH_CACHE: usize = 8192;
const MAX_SHAPED_CACHE: usize = 4096;

#[link(name = "CoreText", kind = "framework")]
unsafe extern "C" {
    static kCTFontUIFontDesignTrait: &'static CFString;
    static kCTFontUIFontDesignMonospaced: &'static CFString;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct FontKey {
    size_q100: u32,
    mono: bool,
    weight: u16,
    italic: bool,
}

#[derive(Clone)]
struct CachedFont {
    font: CFRetained<CTFont>,
    cap_height: f32,
}

/// One positioned glyph emitted by `CTLine` shaping.
pub struct ShapedGlyph {
    pub font: CFRetained<CTFont>,
    pub glyph: CGGlyph,
    pub x: f32,
    pub y: f32,
    pub is_color: bool,
}

/// Shaped single-line text ready for glyph atlas rasterization.
pub struct ShapedLine {
    pub width: f32,
    pub cap_height: f32,
    pub glyphs: Vec<ShapedGlyph>,
}

/// Returns the `-0.01em` tracking applied to large semibold sans text.
pub fn tracking_px(size_px: f32, mono: bool, weight: FontWeight) -> f32 {
    if !mono && size_px >= 19.5 && (weight as u16) >= 600 {
        -0.01 * size_px
    } else {
        0.0
    }
}

/// Computes the optical alphabetic baseline inside a line box from measured cap height.
pub fn optical_baseline(y: f32, line_height: f32, size_px: f32, cap_height: f32) -> f32 {
    let lh = if line_height > 0.0 {
        line_height
    } else {
        size_px
    };
    y + (lh + cap_height) * 0.5
}

fn size_key(size_px: f32) -> u32 {
    (size_px * 100.0).round().clamp(1.0, 100_000.0) as u32
}

fn ct_weight(weight: FontWeight) -> f64 {
    match weight {
        FontWeight::Regular => 0.0,
        FontWeight::Medium => 0.23,
        FontWeight::Semibold => 0.30,
    }
}

fn create_font(size_px: f32, mono: bool, weight: FontWeight, italic: bool) -> CFRetained<CTFont> {
    let size = f64::from(size_px.max(1.0));
    let lang = CFString::from_str("zh-CN");
    let base =
        unsafe { CTFont::new_ui_font_for_language(CTFontUIFontType::System, size, Some(&lang)) }
            .or_else(|| unsafe {
                CTFont::new_ui_font_for_language(
                    CTFontUIFontType::UserFixedPitch,
                    size,
                    Some(&lang),
                )
            })
            .unwrap_or_else(|| unsafe {
                CTFont::with_name(&CFString::from_str(".AppleSystemUIFont"), size, null())
            });
    let weight_num = CFNumber::new_f64(ct_weight(weight));
    let traits_dict = unsafe {
        if mono {
            CFDictionary::from_slices(
                &[kCTFontWeightTrait, kCTFontUIFontDesignTrait],
                &[
                    weight_num.as_ref() as &CFType,
                    kCTFontUIFontDesignMonospaced.as_ref(),
                ],
            )
        } else {
            CFDictionary::from_slices(&[kCTFontWeightTrait], &[weight_num.as_ref() as &CFType])
        }
    };
    let attrs = unsafe {
        CFDictionary::from_slices(
            &[kCTFontTraitsAttribute],
            &[traits_dict.as_ref() as &CFType],
        )
    };
    let desc = unsafe { CTFontDescriptor::with_attributes(attrs.as_opaque()) };
    let styled = unsafe { base.copy_with_attributes(size, null(), Some(&desc)) };
    if italic {
        let mask = CTFontSymbolicTraits::TraitItalic;
        return unsafe { styled.copy_with_symbolic_traits(size, null(), mask, mask) }
            .unwrap_or(styled);
    }
    styled
}

fn measure_cap_height(font: &CTFont) -> f32 {
    let ch: [u16; 1] = [b'H' as u16];
    let mut glyph: [CGGlyph; 1] = [0];
    if unsafe { font.glyphs_for_characters(NonNull::from(&ch[0]), NonNull::from(&mut glyph[0]), 1) }
        && glyph[0] != 0
    {
        let mut rect = CGRect::default();
        unsafe {
            font.bounding_rects_for_glyphs(
                CTFontOrientation::Default,
                NonNull::from(&glyph[0]),
                &mut rect,
                1,
            )
        };
        let max_y = (rect.origin.y + rect.size.height) as f32;
        if max_y.is_finite() && max_y > 0.0 {
            return max_y;
        }
    }
    unsafe { font.cap_height() as f32 }
}

fn build_line(text: &str, font: &CTFont, kern_px: f32) -> Option<CFRetained<CTLine>> {
    let cf_text = CFString::from_str(text);
    let kern_num = (kern_px != 0.0).then(|| CFNumber::new_f64(f64::from(kern_px)));
    let attrs = unsafe {
        if let Some(ref kern) = kern_num {
            CFDictionary::from_slices(
                &[kCTFontAttributeName, kCTKernAttributeName],
                &[font.as_ref() as &CFType, kern.as_ref()],
            )
        } else {
            CFDictionary::from_slices(&[kCTFontAttributeName], &[font.as_ref() as &CFType])
        }
    };
    let attr = unsafe { CFAttributedString::new(None, Some(&cf_text), Some(attrs.as_opaque())) }?;
    Some(unsafe { CTLine::with_attributed_string(&attr) })
}

#[derive(Default)]
struct CoreTextState {
    fonts: HashMap<FontKey, CachedFont>,
    widths: HashMap<FontKey, HashMap<Box<str>, f32>>,
    width_count: usize,
    shaped: HashMap<FontKey, HashMap<Box<str>, Rc<ShapedLine>>>,
    shaped_count: usize,
}

/// CoreText-backed measurer and shaper sharing one attributed-string builder.
#[derive(Default)]
pub struct CoreTextMeasurer {
    state: RefCell<CoreTextState>,
}

impl CoreTextMeasurer {
    pub fn new() -> Self {
        Self::default()
    }

    fn font_entry(&self, size_px: f32, mono: bool, weight: FontWeight, italic: bool) -> CachedFont {
        let key = FontKey {
            size_q100: size_key(size_px),
            mono,
            weight: weight as u16,
            italic,
        };
        let mut state = self.state.borrow_mut();
        if let Some(entry) = state.fonts.get(&key) {
            return entry.clone();
        }
        let font = create_font(size_px, mono, weight, italic);
        let entry = CachedFont {
            cap_height: measure_cap_height(&font),
            font,
        };
        state.fonts.insert(key, entry.clone());
        entry
    }

    /// Returns the measured `'H'` cap height for a font face.
    pub fn cap_height(&self, size_px: f32, mono: bool, weight: FontWeight, italic: bool) -> f32 {
        self.font_entry(size_px, mono, weight, italic).cap_height
    }

    /// Measures text with optional italic styling using the same `CTLine` path as shaping.
    pub fn measure_styled(
        &self,
        text: &str,
        size_px: f32,
        mono: bool,
        weight: FontWeight,
        italic: bool,
    ) -> f32 {
        if text.is_empty() {
            return 0.0;
        }
        let key = FontKey {
            size_q100: size_key(size_px),
            mono,
            weight: weight as u16,
            italic,
        };
        if let Some(w) = self
            .state
            .borrow()
            .widths
            .get(&key)
            .and_then(|m| m.get(text))
            .copied()
        {
            return w;
        }
        let entry = self.font_entry(size_px, mono, weight, italic);
        let width = build_line(text, &entry.font, tracking_px(size_px, mono, weight))
            .map(|line| unsafe {
                line.typographic_bounds(null_mut(), null_mut(), null_mut()) as f32
            })
            .filter(|w| w.is_finite() && *w >= 0.0)
            .unwrap_or(0.0);
        let mut state = self.state.borrow_mut();
        if state.width_count >= MAX_WIDTH_CACHE {
            state.widths.clear();
            state.width_count = 0;
        }
        if state
            .widths
            .entry(key)
            .or_default()
            .insert(Box::from(text), width)
            .is_none()
        {
            state.width_count += 1;
        }
        width
    }

    /// Shapes one line with caching so steady-state frames avoid rebuilding `CTLine` objects.
    pub fn shape_line_cached(
        &self,
        text: &str,
        size_px: f32,
        mono: bool,
        weight: FontWeight,
        italic: bool,
    ) -> Rc<ShapedLine> {
        let key = FontKey {
            size_q100: size_key(size_px),
            mono,
            weight: weight as u16,
            italic,
        };
        if let Some(hit) = self
            .state
            .borrow()
            .shaped
            .get(&key)
            .and_then(|m| m.get(text))
            .cloned()
        {
            return hit;
        }
        let line = Rc::new(self.shape_line(text, size_px, mono, weight, italic));
        let mut state = self.state.borrow_mut();
        if state.shaped_count >= MAX_SHAPED_CACHE {
            state.shaped.clear();
            state.shaped_count = 0;
        }
        if state
            .shaped
            .entry(key)
            .or_default()
            .insert(Box::from(text), Rc::clone(&line))
            .is_none()
        {
            state.shaped_count += 1;
        }
        line
    }

    /// Shapes one line into positioned `CTRun` glyphs with exact width parity.
    pub fn shape_line(
        &self,
        text: &str,
        size_px: f32,
        mono: bool,
        weight: FontWeight,
        italic: bool,
    ) -> ShapedLine {
        let entry = self.font_entry(size_px, mono, weight, italic);
        let Some(line) = (!text.is_empty())
            .then(|| build_line(text, &entry.font, tracking_px(size_px, mono, weight)))
            .flatten()
        else {
            return ShapedLine {
                width: 0.0,
                cap_height: entry.cap_height,
                glyphs: Vec::new(),
            };
        };
        let width =
            unsafe { line.typographic_bounds(null_mut(), null_mut(), null_mut()) as f32 }.max(0.0);
        let runs = unsafe { line.glyph_runs() };
        let mut out = Vec::new();
        for idx in 0..runs.count() {
            let Some(run_nn) = NonNull::new(
                unsafe { runs.value_at_index(idx) }
                    .cast::<CTRun>()
                    .cast_mut(),
            ) else {
                continue;
            };
            let run: &CTRun = unsafe { run_nn.as_ref() };
            let count = unsafe { run.glyph_count() };
            if count <= 0 {
                continue;
            }
            let run_font = run_ct_font(run).unwrap_or_else(|| entry.font.clone());
            let is_color = unsafe { run_font.symbolic_traits() }
                .contains(CTFontSymbolicTraits::TraitColorGlyphs);
            let (mut glyphs, mut positions) = (
                vec![0 as CGGlyph; count as usize],
                vec![CGPoint::default(); count as usize],
            );
            if let (Some(g), Some(p)) = (glyphs.first_mut(), positions.first_mut()) {
                unsafe {
                    run.glyphs(CFRange::new(0, count), NonNull::from(g));
                    run.positions(CFRange::new(0, count), NonNull::from(p));
                }
            }
            out.extend(
                glyphs
                    .into_iter()
                    .zip(positions)
                    .map(|(glyph, pos)| ShapedGlyph {
                        font: run_font.clone(),
                        glyph,
                        x: pos.x as f32,
                        y: pos.y as f32,
                        is_color,
                    }),
            );
        }
        ShapedLine {
            width,
            cap_height: entry.cap_height,
            glyphs: out,
        }
    }

    /// Fits `text` inside `max_width` with a `+0.5px` overflow tolerance and `"…"` truncation.
    pub fn fit_text(
        &self,
        text: &str,
        max_width: f32,
        size_px: f32,
        mono: bool,
        weight: FontWeight,
        italic: bool,
    ) -> String {
        if self.measure_styled(text, size_px, mono, weight, italic) <= max_width + 0.5 {
            return text.to_owned();
        }
        let boundaries: Vec<usize> = text
            .char_indices()
            .map(|(i, _)| i)
            .chain(std::iter::once(text.len()))
            .collect();
        let candidate = |count: usize| {
            let end = boundaries.get(count).copied().unwrap_or(0);
            format!("{}\u{2026}", text.get(..end).unwrap_or("").trim_end())
        };
        let width_of =
            |count: usize| self.measure_styled(&candidate(count), size_px, mono, weight, italic);
        let (mut low, mut high) = (0usize, boundaries.len().saturating_sub(2));
        while low < high {
            let mid = (low + high).div_ceil(2);
            if width_of(mid) <= max_width {
                low = mid;
            } else {
                high = mid - 1;
            }
        }
        if width_of(low) <= max_width {
            candidate(low)
        } else {
            String::new()
        }
    }
}

fn run_ct_font(run: &CTRun) -> Option<CFRetained<CTFont>> {
    let attrs = unsafe { run.attributes() };
    let key: *const CFString = unsafe { kCTFontAttributeName };
    let nn = NonNull::new(unsafe { attrs.value(key.cast()) }.cast_mut())?.cast::<CTFont>();
    Some(unsafe { CFRetained::retain(nn) })
}

impl TextMeasurer for CoreTextMeasurer {
    fn measure_weighted(&self, text: &str, size_px: f32, mono: bool, weight: FontWeight) -> f32 {
        self.measure_styled(text, size_px, mono, weight, false)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::rc::Rc;

    use vf_gpui::scene::FontWeight;
    use vf_gpui::text::TextMeasurer;
    use vf_gpui::theme::ThemeMode;
    use vf_web::app::VfWebApp;

    use super::{CoreTextMeasurer, build_line};

    #[test]
    fn measure_and_shape_line_match_across_weights_and_scripts() {
        let measurer = CoreTextMeasurer::new();
        let samples = [
            ("Vesperforge 2026", 14.0, false),
            ("fn main() -> usize", 12.5, true),
            ("直、骨、置：Qwen3.8。", 14.0, false),
            ("🚀 ✅", 14.0, false),
        ];
        for weight in [
            FontWeight::Regular,
            FontWeight::Medium,
            FontWeight::Semibold,
        ] {
            for (text, size, mono) in samples {
                let measured = measurer.measure_weighted(text, size, mono, weight);
                let shaped = measurer.shape_line(text, size, mono, weight, false);
                assert!(measured > 0.0, "empty width for {text}");
                assert_eq!(
                    measured, shaped.width,
                    "parity mismatch for {text} w={weight:?}"
                );
                assert!(!shaped.glyphs.is_empty(), "no glyphs for {text}");
            }
        }
    }

    #[test]
    fn mono_font_is_truly_monospaced_and_weights_differ() {
        let measurer = CoreTextMeasurer::new();
        let mut ps_names = HashSet::new();
        for weight in [
            FontWeight::Regular,
            FontWeight::Medium,
            FontWeight::Semibold,
        ] {
            let narrow = measurer.measure_weighted("iiiiiiii", 13.0, true, weight);
            let wide = measurer.measure_weighted("WWWWWWWW", 13.0, true, weight);
            assert!(
                (narrow - wide).abs() < 1e-3,
                "mono mismatch w={weight:?}: i={narrow} W={wide}"
            );
            let entry = measurer.font_entry(13.0, true, weight, false);
            let ps = unsafe { entry.font.post_script_name() }.to_string();
            assert!(ps.contains("Monospaced"), "unexpected mono font {ps}");
            assert!(!ps.contains("Helvetica"), "fell back to Helvetica: {ps}");
            ps_names.insert(ps);
        }
        assert_eq!(
            ps_names.len(),
            3,
            "expected 3 distinct mono weights, got {ps_names:?}"
        );

        let sans_i = measurer.measure_weighted("iiiiiiii", 14.0, false, FontWeight::Regular);
        let sans_w = measurer.measure_weighted("WWWWWWWW", 14.0, false, FontWeight::Regular);
        assert!(
            sans_w > 2.0 * sans_i,
            "sans not proportional: i={sans_i} W={sans_w}"
        );
        let reg = measurer.measure_weighted("Vesperforge", 14.0, false, FontWeight::Regular);
        let med = measurer.measure_weighted("Vesperforge", 14.0, false, FontWeight::Medium);
        let semi = measurer.measure_weighted("Vesperforge", 14.0, false, FontWeight::Semibold);
        assert!(
            reg < med && med < semi,
            "weights not strictly increasing: {reg} {med} {semi}"
        );
    }

    #[test]
    fn large_semibold_sans_applies_negative_tracking() {
        let measurer = CoreTextMeasurer::new();
        let text = "Vesperforge Desktop";
        let with_kern = measurer.measure_weighted(text, 20.0, false, FontWeight::Semibold);
        let entry = measurer.font_entry(20.0, false, FontWeight::Semibold, false);
        let without_kern = build_line(text, &entry.font, 0.0)
            .map(|line| unsafe {
                line.typographic_bounds(
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                ) as f32
            })
            .unwrap_or(0.0);
        assert!(
            with_kern < without_kern,
            "with={with_kern} without={without_kern}"
        );
        let pairs = (text.chars().count().saturating_sub(1)) as f32;
        let expected_delta = -0.20 * pairs;
        let actual_delta = with_kern - without_kern;
        assert!(
            (actual_delta - expected_delta).abs() <= 0.25,
            "delta={actual_delta}, expected~={expected_delta}"
        );
    }

    #[test]
    fn cap_height_stays_within_physical_bounds() {
        let measurer = CoreTextMeasurer::new();
        for size in 11..=24 {
            let s = size as f32;
            let cap = measurer.cap_height(s, false, FontWeight::Regular, false);
            assert!(
                cap >= 0.68 * s && cap <= 0.76 * s,
                "size={s} cap={cap} ratio={}",
                cap / s
            );
        }
    }

    #[test]
    fn fit_text_honors_half_pixel_tolerance_and_ellipsis_trim() {
        let measurer = CoreTextMeasurer::new();
        let text = "Hello world   example";
        let full = measurer.measure_weighted(text, 13.0, false, FontWeight::Regular);
        assert_eq!(
            measurer.fit_text(text, full - 0.4, 13.0, false, FontWeight::Regular, false),
            text
        );
        let tight = measurer.fit_text(text, full * 0.5, 13.0, false, FontWeight::Regular, false);
        assert!(tight.ends_with('\u{2026}'), "got {tight:?}");
        assert!(
            !tight.ends_with(" \u{2026}"),
            "trailing space before ellipsis: {tight:?}"
        );
        assert!(measurer.measure_weighted(&tight, 13.0, false, FontWeight::Regular) <= full * 0.5);
        assert_eq!(
            measurer.fit_text(text, 1.0, 13.0, false, FontWeight::Regular, false),
            ""
        );
    }

    #[test]
    fn injects_into_vf_web_app_and_renders_non_empty_frame() {
        let mut app = VfWebApp::new(ThemeMode::Dark, false);
        app.measurer.set_backend(Rc::new(CoreTextMeasurer::new()));
        app.set_native_text_input(false);
        let frame = app.render_frame(1440.0, 900.0, 2.0);
        assert!(!frame.scene.commands.is_empty());
    }

    #[cfg(feature = "visual-fixture")]
    #[test]
    fn visual_fixture_exposes_all_demo_images_and_renders_team_scene() {
        assert_eq!(vf_web::demo::all_demo_images().count(), 31);
        let mut app = VfWebApp::new(ThemeMode::Dark, false);
        app.measurer.set_backend(Rc::new(CoreTextMeasurer::new()));
        app.load_demo_state("team");
        app.set_native_text_input(false);
        let frame = app.render_frame(1440.0, 900.0, 2.0);
        assert!(!frame.scene.commands.is_empty());
    }
}
