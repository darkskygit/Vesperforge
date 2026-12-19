//! The choice row of a question card: a label and an optional detail. A detail that does not fit
//! beside its label wraps across full lines below the label, and the row grows to hold every line.
//! Measuring and drawing share `OptionText::layout`, so a row wraps once and draws those exact lines.

use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, SceneBuilder, TextAlign};
use vf_gpui::text::TextMeasurer;

use crate::tokens::{Palette2026, TypeRole, truncate_end};

/// Clear space between a label and the detail beside it.
const DETAIL_GAP: f32 = 8.0;
/// Clear space between the label line and the first detail line of a wrapped row.
const LINE_GAP: f32 = 2.0;
/// Clear space between two option rows of a card.
pub(crate) const OPTION_GAP: f32 = 2.0;

/// Height of a one line row.
pub(crate) const fn single_line_height(touch: bool) -> f32 {
    if touch { 44.0 } else { 32.0 }
}

/// Height of a two line row with one wrapped detail line. Both lines center in it.
pub(crate) const fn two_line_height(touch: bool) -> f32 {
    if touch { 56.0 } else { 50.0 }
}

/// The words of one row. An empty or blank detail counts as none.
#[derive(Clone, Copy)]
pub(crate) struct OptionText<'a> {
    pub label: &'a str,
    pub detail: Option<&'a str>,
}

/// Where a row's text goes, from `OptionText::layout`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct OptionLayout {
    pub detail_lines: Vec<String>,
    pub height: f32,
}

impl OptionLayout {
    pub(crate) fn wraps(&self) -> bool {
        !self.detail_lines.is_empty()
    }
}

impl<'a> OptionText<'a> {
    pub(crate) fn new(label: &'a str, detail: Option<&'a str>) -> Self {
        Self { label, detail: detail.map(str::trim).filter(|d| !d.is_empty()) }
    }

    /// Measures whether the detail wraps below the label within `avail`, stores the wrapped lines,
    /// and returns the resulting row height.
    pub(crate) fn layout(&self, measurer: &dyn TextMeasurer, avail: f32, touch: bool) -> OptionLayout {
        let (ui, meta) = (TypeRole::Ui.metrics(), TypeRole::Meta.metrics());
        let detail_lines = match self.detail {
            Some(detail)
                if detail.contains('\n')
                    || measurer.measure_width(self.label, ui.size, ui.mono, FontWeight::Regular)
                        + DETAIL_GAP
                        + measurer.measure_width(detail, meta.size, meta.mono, FontWeight::Regular)
                        > avail =>
            {
                let lines = measurer.wrap_lines(detail, avail, meta.size, meta.mono, FontWeight::Regular);
                if lines.is_empty() { vec![detail.to_owned()] } else { lines }
            }
            _ => Vec::new(),
        };
        let height = if detail_lines.is_empty() {
            single_line_height(touch)
        } else {
            two_line_height(touch) + (detail_lines.len() - 1) as f32 * meta.line_height
        };
        OptionLayout { detail_lines, height }
    }

    /// Draws the text of a row laid out by `layout` from `tx`, `avail` wide, and returns the center
    /// of the label line, where a badge beside it centers.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draw(&self, scene: &mut SceneBuilder, pal: &Palette2026, measurer: &dyn TextMeasurer,
        row: Rect, tx: f32, avail: f32, layout: &OptionLayout) -> f32 {
        let (ui, meta) = (TypeRole::Ui.metrics(), TypeRole::Meta.metrics());
        let label_top = if layout.wraps() {
            let text_h = ui.line_height + LINE_GAP + layout.detail_lines.len() as f32 * meta.line_height;
            row.y + (row.h - text_h) * 0.5
        } else {
            row.y + (row.h - ui.line_height) * 0.5
        };
        let label = truncate_end(measurer, self.label, ui.size, ui.mono, FontWeight::Regular, avail);
        let label_w = measurer.measure_width(&label, ui.size, ui.mono, FontWeight::Regular);
        super::label_in(scene, Rect::new(tx, label_top, avail, ui.line_height), label, pal.fg1, ui,
            FontWeight::Regular, TextAlign::Left);
        let label_cy = label_top + ui.line_height * 0.5;
        if layout.wraps() {
            if avail > 0.0 {
                let detail_top = label_top + ui.line_height + LINE_GAP;
                for (idx, line) in layout.detail_lines.iter().enumerate() {
                    let rect = Rect::new(tx, detail_top + idx as f32 * meta.line_height, avail, meta.line_height);
                    super::label_in(scene, rect, line.as_str(), pal.fg2, meta, FontWeight::Regular, TextAlign::Left);
                }
            }
        } else if let Some(detail) = self.detail {
            let dx = tx + label_w + DETAIL_GAP;
            let line = Rect::new(dx, label_cy - meta.line_height * 0.5, (tx + avail - dx).max(0.0), meta.line_height);
            if line.w > 0.0 {
                let detail = truncate_end(measurer, detail, meta.size, meta.mono, FontWeight::Regular, line.w);
                super::label_in(scene, line, detail, pal.fg2, meta, FontWeight::Regular, TextAlign::Left);
            }
        }
        label_cy
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vf_gpui::scene::DrawCommand;
    use vf_gpui::text::CachedTextMeasurer;
    use vf_gpui::theme::ThemeMode;
    use crate::tokens::RectExt;

    #[test]
    fn detail_ink_keeps_4_5_contrast_on_the_question_card_in_both_themes() {
        // Both question cards, the pause card and the team question, paint on `pause_card`.
        for mode in [ThemeMode::Light, ThemeMode::Dark] {
            let pal = Palette2026::for_mode(mode);
            let ratio = pal.fg2.contrast_ratio(pal.pause_card);
            assert!(ratio >= 4.5, "{mode:?}: detail contrast {ratio:.2}");
        }
    }

    #[test]
    fn two_line_row_centers_both_lines_two_apart_and_one_line_row_centers_its_line() {
        let pal = Palette2026::for_mode(ThemeMode::Light);
        let (ui, meta) = (TypeRole::Ui.metrics(), TypeRole::Meta.metrics());
        let mut measurer = CachedTextMeasurer::new();
        measurer.insert_width("Label", ui.size, false, FontWeight::Regular, 60.0);
        measurer.insert_width("Detail", meta.size, false, FontWeight::Regular, 40.0);
        let text = OptionText::new("Label", Some(" Detail "));
        let fits = 60.0 + DETAIL_GAP + 40.0;
        for touch in [false, true] {
            for (avail, wraps) in [(fits, false), (fits - 1.0, true)] {
                let layout = text.layout(&measurer, avail, touch);
                let case = format!("touch={touch} avail={avail}");
                assert_eq!(layout.wraps(), wraps, "{case}");
                let row = Rect::new(10.0, 100.0, 300.0, layout.height);
                let mut scene = SceneBuilder::new(400.0, 300.0, 1.0);
                let label_cy = text.draw(&mut scene, &pal, &measurer, row, 20.0, avail, &layout);
                let frame = scene.finish();
                let rect_of = |needle: &str| frame.all_commands().find_map(|cmd| match cmd {
                    DrawCommand::Text { x, y, text, line_height, max_width, .. } if text == needle =>
                        Some(Rect::new(*x, *y, max_width.unwrap_or_default(), *line_height)),
                    _ => None,
                }).unwrap_or_else(|| panic!("{case}: no {needle}"));
                let (label, detail) = (rect_of("Label"), rect_of("Detail"));
                assert_eq!(label_cy, label.y + ui.line_height * 0.5, "{case}");
                if wraps {
                    assert_eq!(layout.detail_lines, vec!["Detail"]);
                    assert_eq!(layout.height, two_line_height(touch), "{case}");
                    assert_eq!(detail.y - label.bottom(), LINE_GAP, "{case}: line gap");
                    assert_eq!(label.y - row.y, row.bottom() - detail.bottom(), "{case}: both lines center in the row");
                    assert_eq!(detail.x, label.x, "{case}");
                } else {
                    assert_eq!(layout.height, single_line_height(touch), "{case}");
                    assert_eq!(label.y - row.y, row.bottom() - label.bottom(), "{case}: the line centers in the row");
                    assert_eq!((detail.x, detail.y + meta.line_height * 0.5), (label.x + 60.0 + DETAIL_GAP, label_cy), "{case}");
                }
            }
        }
        // A desktop two line row keeps 7 above the label and under the detail.
        let layout = text.layout(&measurer, fits - 1.0, false);
        assert_eq!((layout.height - ui.line_height - LINE_GAP - meta.line_height) * 0.5, 7.0);
        // A blank detail is none, so the row keeps one line.
        assert!(!OptionText::new("Label", Some("  ")).layout(&measurer, 0.0, false).wraps());
    }

    #[test]
    fn wrapped_detail_grows_row_height_draws_every_line_and_keeps_label_center() {
        let pal = Palette2026::for_mode(ThemeMode::Light);
        let (ui, meta) = (TypeRole::Ui.metrics(), TypeRole::Meta.metrics());
        let measurer = CachedTextMeasurer::new();
        let long_detail = "Clears all cached build artifacts across the workspace, rewrites the fixture index from the active branch, runs the full verification pass from scratch, and records a fresh baseline before resuming the paused turn.";
        let text = OptionText::new("Rebuild cache", Some(long_detail));
        let avail = 260.0;
        for touch in [false, true] {
            let layout = text.layout(&measurer, avail, touch);
            let n = layout.detail_lines.len();
            assert!(n >= 3, "touch={touch}: expected at least 3 wrapped lines, got {n}");
            assert_eq!(
                layout.height,
                two_line_height(touch) + (n - 1) as f32 * meta.line_height,
                "touch={touch}: row height formula"
            );
            let row = Rect::new(10.0, 50.0, 320.0, layout.height);
            let mut scene = SceneBuilder::new(400.0, 400.0, 1.0);
            let label_cy = text.draw(&mut scene, &pal, &measurer, row, 24.0, avail, &layout);
            let frame = scene.finish();
            let texts: Vec<(Rect, String)> = frame.all_commands().filter_map(|cmd| match cmd {
                DrawCommand::Text { x, y, text, line_height, max_width, .. } => {
                    Some((Rect::new(*x, *y, max_width.unwrap_or_default(), *line_height), text.clone()))
                }
                _ => None,
            }).collect();
            assert_eq!(texts.len(), 1 + n, "touch={touch}: label plus every wrapped detail line");
            let (label_rect, ref label_text) = texts[0];
            assert_eq!(label_text, "Rebuild cache");
            assert_eq!(label_cy, label_rect.y + ui.line_height * 0.5, "touch={touch}: badge centers on label line");
            let detail_texts: Vec<&str> = texts[1..].iter().map(|(_, s)| s.as_str()).collect();
            let expected_lines: Vec<&str> = layout.detail_lines.iter().map(String::as_str).collect();
            assert_eq!(detail_texts, expected_lines, "touch={touch}: drawn lines match laid out lines");
            for (idx, (rect, line)) in texts[1..].iter().enumerate() {
                assert!(!line.contains('\u{2026}') && !line.contains("..."), "touch={touch}: no truncation on line {idx}");
                assert_eq!(rect.x, label_rect.x, "touch={touch}: line {idx} x aligns with label");
                let want_y = label_rect.bottom() + LINE_GAP + idx as f32 * meta.line_height;
                assert!((rect.y - want_y).abs() < 0.01, "touch={touch}: line {idx} y");
            }
            let last_detail = texts.last().expect("detail lines").0;
            assert!(
                ((label_rect.y - row.y) - (row.bottom() - last_detail.bottom())).abs() < 0.01,
                "touch={touch}: wrapped block centers vertically in row"
            );
        }
    }
}
