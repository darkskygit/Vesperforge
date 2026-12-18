//! The choice row of a question card: a label and an optional detail. A detail that does not fit
//! beside its label takes a second line, and the row grows to hold both lines. Measuring and
//! drawing share `OptionText::layout`, so a row wraps exactly when its drawn text would overflow.

use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, SceneBuilder, TextAlign};
use vf_gpui::text::TextMeasurer;

use crate::tokens::{Palette2026, TypeRole, truncate_end};

/// Clear space between a label and the detail beside it.
const DETAIL_GAP: f32 = 8.0;
/// Clear space between the label line and the detail line of a two line row.
const LINE_GAP: f32 = 2.0;
/// Clear space between two option rows of a card.
pub(crate) const OPTION_GAP: f32 = 2.0;

/// Height of a one line row.
pub(crate) const fn single_line_height(touch: bool) -> f32 {
    if touch { 44.0 } else { 32.0 }
}

/// Height of a two line row. Both lines center in it.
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
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct OptionLayout {
    pub wraps: bool,
    pub height: f32,
}

impl<'a> OptionText<'a> {
    pub(crate) fn new(label: &'a str, detail: Option<&'a str>) -> Self {
        Self { label, detail: detail.map(str::trim).filter(|d| !d.is_empty()) }
    }

    /// Whether the detail takes a second line within `avail`, and the row height that follows.
    pub(crate) fn layout(&self, measurer: &dyn TextMeasurer, avail: f32, touch: bool) -> OptionLayout {
        let (ui, meta) = (TypeRole::Ui.metrics(), TypeRole::Meta.metrics());
        let wraps = self.detail.is_some_and(|detail| {
            measurer.measure_width(self.label, ui.size, ui.mono) + DETAIL_GAP
                + measurer.measure_width(detail, meta.size, meta.mono) > avail
        });
        OptionLayout { wraps, height: if wraps { two_line_height(touch) } else { single_line_height(touch) } }
    }

    /// Draws the text of a row laid out by `layout` from `tx`, `avail` wide, and returns the center
    /// of the label line, where a badge beside it centers.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draw(&self, scene: &mut SceneBuilder, pal: &Palette2026, measurer: &dyn TextMeasurer,
        row: Rect, tx: f32, avail: f32, layout: OptionLayout) -> f32 {
        let (ui, meta) = (TypeRole::Ui.metrics(), TypeRole::Meta.metrics());
        let label_top = if layout.wraps {
            row.y + (row.h - (ui.line_height + LINE_GAP + meta.line_height)) * 0.5
        } else {
            row.y + (row.h - ui.line_height) * 0.5
        };
        let label = truncate_end(measurer, self.label, ui.size, ui.mono, avail);
        let label_w = measurer.measure_width(&label, ui.size, ui.mono);
        super::label_in(scene, Rect::new(tx, label_top, avail, ui.line_height), label, pal.fg1, ui,
            FontWeight::Regular, TextAlign::Left);
        let label_cy = label_top + ui.line_height * 0.5;
        if let Some(detail) = self.detail {
            let line = if layout.wraps {
                Rect::new(tx, label_top + ui.line_height + LINE_GAP, avail, meta.line_height)
            } else {
                let dx = tx + label_w + DETAIL_GAP;
                Rect::new(dx, label_cy - meta.line_height * 0.5, (tx + avail - dx).max(0.0), meta.line_height)
            };
            if line.w > 0.0 {
                let detail = truncate_end(measurer, detail, meta.size, meta.mono, line.w);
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
                assert_eq!(layout.wraps, wraps, "{case}");
                let row = Rect::new(10.0, 100.0, 300.0, layout.height);
                let mut scene = SceneBuilder::new(400.0, 300.0, 1.0);
                let label_cy = text.draw(&mut scene, &pal, &measurer, row, 20.0, avail, layout);
                let frame = scene.finish();
                let rect_of = |needle: &str| frame.all_commands().find_map(|cmd| match cmd {
                    DrawCommand::Text { x, y, text, line_height, max_width, .. } if text == needle =>
                        Some(Rect::new(*x, *y, max_width.unwrap_or_default(), *line_height)),
                    _ => None,
                }).unwrap_or_else(|| panic!("{case}: no {needle}"));
                let (label, detail) = (rect_of("Label"), rect_of("Detail"));
                assert_eq!(label_cy, label.y + ui.line_height * 0.5, "{case}");
                if wraps {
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
        let layout = text.layout(&measurer, 0.0, false);
        assert_eq!((layout.height - ui.line_height - LINE_GAP - meta.line_height) * 0.5, 7.0);
        // A blank detail is none, so the row keeps one line.
        assert!(!OptionText::new("Label", Some("  ")).layout(&measurer, 0.0, false).wraps);
    }
}
