use vf_gpui::layout::Rect;
use vf_gpui::scene::FontWeight;
use vf_gpui::text::TypeMetrics;
use vf_gpui::theme::{Color, ThemeMode};

/// Convenience edge accessors for `vf_gpui::layout::Rect`.
pub trait RectExt {
    fn right(self) -> f32;
    fn bottom(self) -> f32;
}

impl RectExt for Rect {
    fn right(self) -> f32 {
        self.x + self.w
    }

    fn bottom(self) -> f32 {
        self.y + self.h
    }
}

/// 2026 shape-as-role corner radii (logical px).
pub const R_CHIP: f32 = 6.0;
pub const R_DECK_BTN: f32 = 8.0;
pub const R_CARD: f32 = 10.0;
pub const R_DECK: f32 = 14.0;
pub const R_PILL: f32 = 999.0;
pub const HAIRLINE: f32 = 0.5;
pub(crate) const DOT_STROKE: f32 = 1.0;
pub(crate) const TREE_GUIDE_STROKE: f32 = 1.0;
pub(crate) const MARKER_RADIUS: f32 = 0.5;

/// Offset and blur in logical pixels.
pub(crate) const SHADOW_XS: (f32, f32) = (1.0, 3.0);
pub(crate) const SHADOW_MENU: (f32, f32) = (2.0, 8.0);
pub(crate) const SHADOW_PANEL: (f32, f32) = (6.0, 20.0);

pub(crate) const fn capsule_radius(thickness: f32) -> f32 {
    thickness * 0.5
}

/// Layout constants for the 2026 single-axis workbench (1440x900 baseline).
pub const RAIL_WIDTH: f32 = 232.0;
pub const RAIL_ROW_H: f32 = 32.0;
pub const TOPBAR_H: f32 = 40.0;
pub const TOPBAR_H_NARROW: f32 = 44.0;
pub const NARROW_BREAKPOINT: f32 = 900.0;
pub(crate) const PHONE_BREAKPOINT: f32 = 480.0;
pub(crate) const TOUCH_TARGET: f32 = 44.0;

pub(crate) fn pointer_size(size: f32, coarse: bool) -> f32 {
    if coarse { size.max(TOUCH_TARGET) } else { size }
}
pub const AXIS_MAX_W: f32 = 760.0;
pub const AXIS_MARGIN_SUM: f32 = 88.0;
pub const PROSE_MAX_W: f32 = 680.0;
pub const SPINE_OFFSET_X: f32 = 18.0;
pub const SPINE_W: f32 = 2.0;
pub const STICKY_HEADER_H: f32 = 36.0;
pub const PULSE_BAR_H: f32 = 28.0;
pub const DECK_BOTTOM_GAP: f32 = 16.0;
pub const DECK_BOTTOM_GAP_NARROW: f32 = 10.0;
pub const DECK_FADE_H: f32 = 150.0;
pub const INSPECTOR_DEFAULT_W: f32 = 420.0;
pub const INSPECTOR_MIN_W: f32 = 360.0;
pub const INSPECTOR_MAX_W: f32 = 560.0;
pub const PALETTE_W: f32 = 560.0;
pub const PALETTE_TOP: f32 = 96.0;
pub const LAUNCHPAD_TRANSITION_MS: u64 = 240;

/// Motion duration constants (milliseconds).
pub use vf_gpui::input::{M_HOVER, M_PRESS};
pub const M_EXIT: u64 = 100;
pub const M_ENTER: u64 = 160;
/// The image viewer's grow from a thumbnail.
pub const M_MOVE: u64 = 200;
pub const M_DRAWER: u64 = 240;

/// The image viewer's scrim, the same in both themes.
pub const VIEWER_SCRIM: Color = Color::rgba(0, 0, 0, 184);

/// Exact 2026 color palette aligned with `r2-fable-unified.md` §4.3 and `proto/index.html`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Palette2026 {
    pub bg0: Color,
    pub bg1: Color,
    pub bg2: Color,
    pub pause_card: Color,
    pub code_bg: Color,
    pub card_well: Color,
    pub well: Color,
    pub control_well: Color,
    pub page_segmented_well: Color,
    pub raised: Color,
    pub line: Color,
    pub line2: Color,
    pub line3: Color,
    pub fg1: Color,
    pub fg2: Color,
    pub fg3: Color,
    pub hover: Color,
    pub sel: Color,
    pub accent: Color,
    pub accent_bg: Color,
    /// The wash a primary button lays over `accent_bg` on hover and on press.
    pub accent_bg_hover: Color,
    pub accent_bg_press: Color,
    pub accent_ink: Color,
    pub active: Color,
    pub accent_soft: Color,
    pub progress: Color,
    pub activity: Color,
    pub marker: Color,
    pub link: Color,
    pub selection_wash: Color,
    pub amber: Color,
    pub amber_dot: Color,
    pub amber_bg: Color,
    pub red: Color,
    pub red_bg: Color,
    pub red_line: Color,
    pub green: Color,
    pub add_bg: Color,
    pub del_bg: Color,
    pub scrim: Color,
    pub shadow_deck: Color,
    pub shadow_float: Color,
    pub glass_fill: Color,
    pub float: Color,
    pub float_2: Color,
    pub glass_border_top: Color,
    pub syntax_k: Color,
    pub syntax_f: Color,
    pub syntax_n: Color,
    pub syntax_t: Color,
    pub syntax_s: Color,
    pub syntax_c: Color,
    pub syntax_o: Color,
    pub syntax_p: Color,
}

impl Palette2026 {
    /// The opaque stop for a fade over a well. Match the Canvas alpha precision.
    pub fn well_on(self, surface: Color) -> Color {
        let alpha = (f32::from(self.well.a) * 100.0 / 255.0).round() / 100.0;
        self.well.mix(surface, alpha)
    }
    pub const fn for_mode(mode: ThemeMode) -> Self {
        match mode {
            ThemeMode::Light => Self::light(),
            ThemeMode::Dark => Self::dark(),
        }
    }

    pub const fn light() -> Self {
        let line2 = Color::rgba(0, 0, 0, 36);
        let control_well = Color::rgba(0, 0, 0, 13);
        let fg1 = Color::rgb(0x1B, 0x1B, 0x1A);
        let fg2 = Color::rgb(0x5F, 0x5F, 0x5B);
        let accent = Color::rgb(0x24, 0x63, 0xEB);
        Self {
            bg0: Color::rgb(0xF3, 0xF3, 0xF1),
            bg1: Color::rgb(0xFF, 0xFF, 0xFF),
            bg2: Color::rgb(0xF4, 0xF4, 0xF2),
            pause_card: Color::rgb(0xEB, 0xEB, 0xE8),
            code_bg: Color::rgba(0, 0, 0, 15),
            card_well: Color::rgb(0xF4, 0xF4, 0xF2),
            well: Color::rgba(0, 0, 0, 5),
            control_well,
            page_segmented_well: control_well,
            raised: Color::rgb(0xFF, 0xFF, 0xFF),
            line: Color::rgba(0, 0, 0, 20),
            line2,
            line3: Color::rgba(0, 0, 0, 82),
            fg1,
            fg2,
            fg3: Color::rgb(0x9A, 0x9A, 0x94),
            hover: Color::rgba(0, 0, 0, 10),
            sel: Color::rgba(0, 0, 0, 17),
            accent,
            accent_bg: accent,
            accent_bg_hover: Color::rgba(0, 0, 0, 20),
            accent_bg_press: Color::rgba(0, 0, 0, 41),
            accent_ink: Color::rgb(0x1D, 0x4E, 0xD8),
            active: accent,
            accent_soft: Color::rgba(0x24, 0x63, 0xEB, 26),
            progress: accent,
            activity: accent,
            marker: accent,
            link: Color::rgb(0x24, 0x63, 0xEB),
            selection_wash: Color::rgba(0x24, 0x63, 0xEB, 56),
            amber: Color::rgb(0xB4, 0x53, 0x09),
            amber_dot: Color::rgb(0xD9, 0x77, 0x06),
            amber_bg: Color::rgba(217, 119, 6, 15),
            red: Color::rgb(0xC6, 0x28, 0x28),
            red_bg: Color::rgba(198, 40, 40, 12),
            red_line: Color::rgba(198, 40, 40, 71),
            green: Color::rgb(0x1A, 0x7F, 0x37),
            add_bg: Color::rgba(26, 127, 55, 26),
            del_bg: Color::rgba(198, 40, 40, 20),
            scrim: Color::rgba(0, 0, 0, 18),
            shadow_deck: Color::rgba(0, 0, 0, 36),
            shadow_float: Color::rgba(0, 0, 0, 28),
            glass_fill: Color::rgba(252, 252, 251, 250),
            float: Color::rgb(252, 252, 251),
            float_2: Color::rgb(252, 252, 251),
            glass_border_top: line2,
            syntax_k: Color::rgb(0x7A, 0x3F, 0xC4),
            syntax_f: Color::rgb(0x1F, 0x5F, 0xBF),
            syntax_n: Color::rgb(0xA2, 0x5B, 0x00),
            syntax_t: Color::rgb(0x0F, 0x76, 0x6E),
            syntax_s: Color::rgb(0x1A, 0x7F, 0x37),
            syntax_c: Color::rgb(0x9A, 0x9A, 0x94),
            syntax_o: Color::rgb(0x5F, 0x5F, 0x5B),
            syntax_p: Color::rgb(0x1B, 0x1B, 0x1A),
        }
    }

    pub const fn dark() -> Self {
        let fg1 = Color::rgb(0xEC, 0xEC, 0xEA);
        let fg2 = Color::rgb(0xA3, 0xA4, 0xA0);
        let accent = Color::rgb(0x6B, 0x9D, 0xFF);
        Self {
            bg0: Color::rgb(0x0E, 0x0F, 0x11),
            bg1: Color::rgb(0x15, 0x16, 0x18),
            bg2: Color::rgb(0x1D, 0x1E, 0x21),
            pause_card: Color::rgb(0x27, 0x29, 0x2D),
            code_bg: Color::rgba(255, 255, 255, 18),
            card_well: Color::rgb(0x1F, 0x21, 0x24),
            well: Color::rgba(0, 0, 0, 41),
            control_well: Color::rgba(0, 0, 0, 41),
            page_segmented_well: Color::rgba(0, 0, 0, 166),
            raised: Color::rgb(0x23, 0x25, 0x28),
            line: Color::rgba(255, 255, 255, 20),
            line2: Color::rgba(255, 255, 255, 36),
            line3: Color::rgba(255, 255, 255, 92),
            fg1,
            fg2,
            fg3: Color::rgb(0x6E, 0x6F, 0x6C),
            hover: Color::rgba(255, 255, 255, 13),
            sel: Color::rgba(255, 255, 255, 22),
            accent,
            accent_bg: Color::rgb(0x34, 0x68, 0xDA),
            accent_bg_hover: Color::rgba(255, 255, 255, 13),
            accent_bg_press: Color::rgba(0, 0, 0, 26),
            accent_ink: Color::rgb(0x8F, 0xB4, 0xFF),
            active: accent,
            accent_soft: Color::rgba(0x6B, 0x9D, 0xFF, 41),
            progress: accent,
            activity: accent,
            marker: accent,
            link: Color::rgb(0x6B, 0x9D, 0xFF),
            selection_wash: Color::rgba(0x6B, 0x9D, 0xFF, 56),
            amber: Color::rgb(0xE3, 0xB3, 0x41),
            amber_dot: Color::rgb(0xE3, 0xB3, 0x41),
            amber_bg: Color::rgba(227, 179, 65, 18),
            red: Color::rgb(0xF4, 0x70, 0x67),
            red_bg: Color::rgba(244, 112, 103, 18),
            red_line: Color::rgba(244, 112, 103, 82),
            green: Color::rgb(0x57, 0xAB, 0x5A),
            add_bg: Color::rgba(87, 171, 90, 41),
            del_bg: Color::rgba(244, 112, 103, 36),
            scrim: Color::rgba(0, 0, 0, 82),
            shadow_deck: Color::rgba(0, 0, 0, 150),
            shadow_float: Color::rgba(0, 0, 0, 180),
            glass_fill: Color::rgba(50, 52, 56, 235),
            float: Color::rgb(46, 48, 52),
            float_2: Color::rgb(58, 60, 64),
            glass_border_top: Color::rgba(255, 255, 255, 56),
            syntax_k: Color::rgb(0xC2, 0x97, 0xFF),
            syntax_f: Color::rgb(0x8A, 0xB4, 0xFF),
            syntax_n: Color::rgb(0xE3, 0xB3, 0x41),
            syntax_t: Color::rgb(0x5E, 0xC4, 0xB6),
            syntax_s: Color::rgb(0x57, 0xAB, 0x5A),
            syntax_c: Color::rgb(0x6E, 0x6F, 0x6C),
            syntax_o: Color::rgb(0xA3, 0xA4, 0xA0),
            syntax_p: Color::rgb(0xEC, 0xEC, 0xEA),
        }
    }
}

/// Text roles for the workbench.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TypeRole {
    /// Group labels, metadata, turn receipts, kbd badges: 11 / 16.
    Meta,
    /// Monospace paths, commands, numbers, code: 12 / 20.
    Mono,
    /// Default UI text: 13 / 18.
    Ui,
    /// Prompt block & composer input: 14.5 / 22.
    Prompt,
    /// Prose body: 15 / 24.
    Prose,
    /// Card and dialog titles and second level Markdown headings.
    Title,
    /// First level Markdown headings.
    Heading,
    /// Empty-state workspace title: 20 / 28.
    WorkspaceTitle,
}

impl TypeRole {
    pub const fn metrics(self) -> TypeMetrics {
        match self {
            Self::Meta => TypeMetrics {
                size: 11.0,
                line_height: 16.0,
                mono: false,
            },
            Self::Mono => TypeMetrics {
                size: 12.0,
                line_height: 20.0,
                mono: true,
            },
            Self::Ui => TypeMetrics {
                size: 13.0,
                line_height: 18.0,
                mono: false,
            },
            Self::Prompt => TypeMetrics {
                size: 14.5,
                line_height: 22.0,
                mono: false,
            },
            Self::Prose => TypeMetrics {
                size: 15.0,
                line_height: 24.0,
                mono: false,
            },
            Self::Title => TypeMetrics {
                size: 16.0,
                line_height: 24.0,
                mono: false,
            },
            Self::Heading => TypeMetrics {
                size: 18.0,
                line_height: 26.0,
                mono: false,
            },
            Self::WorkspaceTitle => TypeMetrics {
                size: 20.0,
                line_height: 28.0,
                mono: false,
            },
        }
    }

    pub const fn mono_meta() -> TypeMetrics {
        TypeMetrics {
            mono: true,
            ..Self::Meta.metrics()
        }
    }

    pub const fn default_weight(self) -> FontWeight {
        match self {
            Self::WorkspaceTitle => FontWeight::Semibold,
            _ => FontWeight::Regular,
        }
    }
}

/// Computes the single-axis stage column `(axis_x, axis_w)` given stage bounds.
pub fn single_axis_bounds(stage_x: f32, stage_w: f32, narrow: bool) -> (f32, f32) {
    if narrow {
        let x = stage_x + 30.0;
        let w = (stage_w - 44.0).max(200.0);
        (x, w)
    } else {
        let w = AXIS_MAX_W.min((stage_w - AXIS_MARGIN_SUM).max(320.0));
        let x = stage_x + ((stage_w - w) * 0.5).max(16.0);
        (x, w)
    }
}

/// A count and its noun: `1 call`, `2 calls`.
pub fn counted(n: usize, noun: &str) -> String {
    format!("{n} {noun}{}", if n == 1 { "" } else { "s" })
}

/// Truncates `text` at the end with an ellipsis so it fits within `max_w`.
pub fn truncate_end(
    measurer: &dyn vf_gpui::text::TextMeasurer,
    text: &str,
    size: f32,
    mono: bool,
    max_w: f32,
) -> String {
    if max_w <= 0.0 {
        return String::new();
    }
    if measurer.measure_width(text, size, mono) <= max_w {
        return text.to_owned();
    }
    let mut out = String::new();
    for ch in text.chars() {
        out.push(ch);
        let probe = format!("{out}…");
        if measurer.measure_width(&probe, size, mono) > max_w {
            out.pop();
            break;
        }
    }
    out.push('…');
    out
}

/// Formats a compact timestamp (`2h`, `Thu`, `Dec 9`) from `updated_ms` and `now_ms`.
pub fn format_relative_time(updated_ms: i64, now_ms: u64) -> String {
    if updated_ms <= 0 || now_ms == 0 {
        return String::new();
    }
    let diff_s = (now_ms as i64).saturating_sub(updated_ms).max(0) / 1000;
    if diff_s < 60 {
        "now".to_owned()
    } else if diff_s < 3600 {
        format!("{}m", diff_s / 60)
    } else if diff_s < 86_400 {
        format!("{}h", diff_s / 3600)
    } else if diff_s < 7 * 86_400 {
        let days = updated_ms.div_euclid(86_400_000);
        // 1970-01-01 was Thursday (index 4 when Sun=0)
        let wday = (days + 4).rem_euclid(7) as usize;
        const DAYS: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
        DAYS[wday].to_owned()
    } else {
        format_month_day(updated_ms as u64)
    }
}

pub(crate) fn format_month_day(ms: u64) -> String {
    const MONTHS: [&str; 12] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    let (month, day) = month_day_from_unix_days((ms / 86_400_000) as i64);
    format!("{} {day}", MONTHS[(month - 1) as usize])
}

fn month_day_from_unix_days(z: i64) -> (u32, u32) {
    // Howard Hinnant's civil_from_days algorithm (UTC)
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u32;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (m, d)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEXT_MIN: f64 = 4.5;

    /// `wash` laid over the opaque `base` at its own alpha.
    fn over(wash: Color, base: Color) -> Color {
        Color::rgb(wash.r, wash.g, wash.b).mix(base, f32::from(wash.a) / 255.0)
    }

    #[test]
    fn blue_text_and_primary_button_labels_meet_text_contrast() {
        let white = Color::rgb(255, 255, 255);
        for mode in [ThemeMode::Light, ThemeMode::Dark] {
            let pal = Palette2026::for_mode(mode);
            let soft = |base| over(pal.accent_soft, base);
            let soft_bases: [(&str, Color); 3] = match mode {
                ThemeMode::Light => [
                    ("accent_ink on soft over bg1", pal.bg1),
                    ("accent_ink on soft over bg0", pal.bg0),
                    ("accent_ink on soft over float", pal.float),
                ],
                ThemeMode::Dark => [
                    ("accent_ink on soft over bg1", pal.bg1),
                    ("accent_ink on soft over raised", pal.raised),
                    ("accent_ink on soft over float", pal.float),
                ],
            };
            let mut cases = vec![
                ("white on primary at rest", white, pal.accent_bg),
                ("white on primary hover", white, over(pal.accent_bg_hover, pal.accent_bg)),
                ("white on primary press", white, over(pal.accent_bg_press, pal.accent_bg)),
                ("link on bg0", pal.link, pal.bg0),
                ("link on bg1", pal.link, pal.bg1),
                ("link on bg2", pal.link, pal.bg2),
                ("link on raised", pal.link, pal.raised),
                ("link on float", pal.link, pal.float),
                ("accent_ink on float_2", pal.accent_ink, pal.float_2),
            ];
            cases.extend(soft_bases.map(|(name, base)| (name, pal.accent_ink, soft(base))));
            for (case, fg, bg) in cases {
                let ratio = fg.contrast_ratio(bg);
                assert!(ratio >= TEXT_MIN, "{mode:?} {case}: {ratio:.2} < {TEXT_MIN}");
            }
        }
    }

    #[test]
    fn primary_button_states_match_the_specified_fills() {
        for (mode, rest, hover, press) in [
            (ThemeMode::Light, "#2463EB", "#215BD9", "#1E53C5"),
            (ThemeMode::Dark, "#3468DA", "#3E70DC", "#2F5DC4"),
        ] {
            let pal = Palette2026::for_mode(mode);
            assert_eq!(
                [pal.accent_bg, over(pal.accent_bg_hover, pal.accent_bg), over(pal.accent_bg_press, pal.accent_bg)]
                    .map(Color::to_hex),
                [rest, hover, press],
                "{mode:?}",
            );
        }
    }
}
