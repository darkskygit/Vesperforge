//! The two dialog tiers. A confirm dialog holds a title, a few sentences or a short list and its
//! buttons. A review dialog holds structured blocks such as notes, key value tables and lists
//! that scroll. Every modal dialog uses one of the two.

use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, SceneBuilder};
use vf_gpui::text::TextMeasurer;
use vf_gpui::theme::Color;

use crate::tokens::{Palette2026, RectExt, TOUCH_TARGET, TypeRole};

use super::button::{ButtonHit, ButtonSize, ButtonSpec};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DialogTier {
    Confirm,
    Review,
}

/// The insets and gaps of a dialog tier.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct DialogMetrics {
    /// Left and right of the text column. Footer buttons end on its right edge.
    pub pad_x: f32,
    pub pad_top: f32,
    pub pad_bottom: f32,
    /// From the title line to the body.
    pub title_gap: f32,
    /// From the body to the first row of buttons.
    pub footer_gap: f32,
    /// Between two buttons in a row.
    pub button_gap: f32,
    /// Between two rows of buttons.
    pub row_gap: f32,
}

impl DialogTier {
    /// Review dialogs scale with the theme space unit `u`. Confirm dialogs keep fixed pixels.
    pub(crate) const fn metrics(self, u: f32) -> DialogMetrics {
        match self {
            Self::Confirm => DialogMetrics {
                pad_x: 20.0,
                pad_top: 16.0,
                pad_bottom: 16.0,
                title_gap: 6.0,
                footer_gap: 16.0,
                button_gap: 8.0,
                row_gap: 8.0,
            },
            Self::Review => DialogMetrics {
                pad_x: 6.0 * u,
                pad_top: 6.0 * u,
                pad_bottom: 6.0 * u,
                title_gap: 3.0 * u,
                footer_gap: 6.0 * u,
                button_gap: 2.0 * u,
                row_gap: 2.0 * u,
            },
        }
    }
}

const CONFIRM: DialogMetrics = DialogTier::Confirm.metrics(0.0);

/// The two widths of a confirm dialog. A body that lists paths or a footer with three buttons
/// takes the wide one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ConfirmWidth {
    Compact,
    Wide,
}

impl ConfirmWidth {
    /// The card keeps this margin to each side of the viewport.
    const MARGIN: f32 = 16.0;
    /// The card never gets narrower than this, even on a smaller viewport.
    const MIN: f32 = 280.0;

    const fn max(self) -> f32 {
        match self {
            Self::Compact => 420.0,
            Self::Wide => 560.0,
        }
    }

    /// Card width on a viewport `viewport_w` wide.
    pub(crate) fn px(self, viewport_w: f32) -> f32 {
        self.max().min((viewport_w - 2.0 * Self::MARGIN).max(Self::MIN))
    }
}

/// Between two lines or list rows of a confirm dialog body.
pub(crate) const CONFIRM_LINE_GAP: f32 = 4.0;

/// Which row each footer button takes, counted from the bottom row. All buttons share one row
/// when they fit. Otherwise the last button, the primary one, takes the bottom row alone and
/// the others fill rows above it from the right. A coarse pointer gets touch sized targets, and
/// its rows sit far enough apart that the targets of two rows keep the row gap between them.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ConfirmFooter {
    widths: Vec<f32>,
    rows: Vec<usize>,
    coarse: bool,
    button_h: f32,
    button_gap: f32,
    row_gap: f32,
    /// Extra height under the buttons, such as a key hint line and its gap.
    below: f32,
}

impl ConfirmFooter {
    /// `widths` lists the buttons from left to right. `avail` is the text column width.
    pub(crate) fn new(widths: Vec<f32>, avail: f32, coarse: bool) -> Self {
        Self::with_metrics(widths, avail, coarse, ButtonSize::Regular.height(), CONFIRM)
    }

    /// Lays out footer buttons using `button_h` and the gaps from `metrics`.
    pub(crate) fn with_metrics(
        widths: Vec<f32>,
        avail: f32,
        coarse: bool,
        button_h: f32,
        metrics: DialogMetrics,
    ) -> Self {
        let gap = metrics.button_gap;
        let total = widths.iter().sum::<f32>() + gap * widths.len().saturating_sub(1) as f32;
        let mut rows = vec![0; widths.len()];
        if total > avail && widths.len() > 1 {
            let mut row = 1;
            let mut used = 0.0;
            for i in (0..widths.len() - 1).rev() {
                let need = if used > 0.0 { used + gap + widths[i] } else { widths[i] };
                if used > 0.0 && need > avail {
                    row += 1;
                    used = widths[i];
                } else {
                    used = need;
                }
                rows[i] = row;
            }
        }
        Self {
            widths,
            rows,
            coarse,
            button_h,
            button_gap: metrics.button_gap,
            row_gap: metrics.row_gap,
            below: 0.0,
        }
    }

    /// Whether buttons of `widths` share one row in `avail`. A primary button shows its keycap
    /// only when the row still fits with it.
    pub(crate) fn fits(widths: &[f32], avail: f32) -> bool {
        !Self::new(widths.to_vec(), avail, false).wraps()
    }

    /// Reserves `h` under the buttons for a line that belongs to the footer.
    pub(crate) fn with_below(self, h: f32) -> Self {
        Self { below: h, ..self }
    }

    fn row_count(&self) -> usize {
        self.rows.iter().copied().max().map_or(0, |top| top + 1)
    }

    pub(crate) fn wraps(&self) -> bool {
        self.row_count() > 1
    }

    /// Distance from the top of one row of buttons to the top of the next.
    fn row_step(&self) -> f32 {
        let row_h = if self.coarse { TOUCH_TARGET.max(self.button_h) } else { self.button_h };
        row_h + self.row_gap
    }

    /// Height of the button rows, without the line under them.
    pub(crate) fn rows_height(&self) -> f32 {
        let above = self.row_count().saturating_sub(1) as f32;
        self.button_h + above * self.row_step()
    }

    pub(crate) fn height(&self) -> f32 {
        self.rows_height() + self.below
    }

    /// Faces of the buttons, left to right, with the bottom row's top at `bottom_row_y` and every
    /// row ending at `right`.
    pub(crate) fn faces(&self, right: f32, bottom_row_y: f32) -> Vec<Rect> {
        let h = self.button_h;
        let mut faces = vec![Rect::new(0.0, 0.0, 0.0, 0.0); self.widths.len()];
        let mut edge: Vec<f32> = vec![right; self.row_count()];
        for i in (0..self.widths.len()).rev() {
            let row = self.rows[i];
            let x = edge[row] - self.widths[i];
            edge[row] = x - self.button_gap;
            faces[i] = Rect::new(x, bottom_row_y - row as f32 * self.row_step(), self.widths[i], h);
        }
        faces
    }

    /// Pointer target of a button drawn at `face`. A coarse pointer gets at least the touch target
    /// size, centered on the face. The footer and pad around a row leave room for it.
    pub(crate) fn target(&self, face: Rect) -> Rect {
        if !self.coarse {
            return face;
        }
        let w = face.w.max(TOUCH_TARGET);
        let h = face.h.max(TOUCH_TARGET);
        Rect::new(face.x - (w - face.w) * 0.5, face.y - (h - face.h) * 0.5, w, h)
    }
}

/// The card and the body of a confirm dialog.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ConfirmLayout {
    pub card: Rect,
    /// Left edge and width of the text column.
    pub x: f32,
    pub w: f32,
    /// Top of the body under the title.
    pub body_y: f32,
    /// Top of the bottom row of buttons.
    pub buttons_y: f32,
}

impl ConfirmLayout {
    /// Centers a card of `width` in `viewport` around a body of `body_h` and `footer`.
    pub(crate) fn new(viewport: Rect, width: f32, body_h: f32, footer: &ConfirmFooter) -> Self {
        let m = CONFIRM;
        let title_h = TypeRole::Title.metrics().line_height;
        let body_block = if body_h > 0.0 { m.title_gap + body_h } else { 0.0 };
        let h = m.pad_top + title_h + body_block + m.footer_gap + footer.height() + m.pad_bottom;
        let card = Rect::new(viewport.x + (viewport.w - width) * 0.5, viewport.y + (viewport.h - h) * 0.5, width, h);
        Self {
            card,
            x: card.x + m.pad_x,
            w: width - 2.0 * m.pad_x,
            body_y: card.y + m.pad_top + title_h + m.title_gap,
            buttons_y: card.bottom() - m.pad_bottom - footer.below - ButtonSize::Regular.height(),
        }
    }

    /// Text column width a card of `width` leaves.
    pub(crate) fn column(width: f32) -> f32 {
        width - 2.0 * CONFIRM.pad_x
    }

    /// Right edge of the text column and of every row of buttons.
    pub(crate) fn right(&self) -> f32 {
        self.x + self.w
    }

    /// Draws the title on one line.
    pub(crate) fn title(&self, scene: &mut SceneBuilder, text: &str, color: Color) {
        super::label(scene, self.x, self.card.y + CONFIRM.pad_top, text, color, TypeRole::Title.metrics(),
            FontWeight::Medium, self.w);
    }
}

/// Lines of `text` wrapped to `w` at the type role `role`.
pub(crate) fn wrapped(measure: &dyn TextMeasurer, text: &str, role: TypeRole, w: f32) -> Vec<String> {
    let tm = role.metrics();
    let lines = measure.wrap_lines(text, w, tm.size, tm.mono, FontWeight::Regular);
    if lines.is_empty() { vec![String::new()] } else { lines }
}

/// Draws `lines` from `y` and returns the bottom of the last line.
pub(crate) fn draw_lines(scene: &mut SceneBuilder, x: f32, y: f32, w: f32, lines: &[String], color: Color,
    role: TypeRole) -> f32 {
    let tm = role.metrics();
    for (i, line) in lines.iter().enumerate() {
        super::label(scene, x, y + i as f32 * tm.line_height, line.as_str(), color, tm, FontWeight::Regular, w);
    }
    y + lines.len() as f32 * tm.line_height
}

/// Draws the footer buttons, left to right, and returns their faces.
pub(crate) fn render_footer(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measure: &dyn TextMeasurer,
    layout: &ConfirmLayout,
    footer: &ConfirmFooter,
    buttons: Vec<(ButtonSpec<'_>, ButtonHit<'_>)>,
) -> Vec<Rect> {
    let faces = footer.faces(layout.right(), layout.buttons_y);
    for ((spec, hit), face) in buttons.into_iter().zip(&faces) {
        let target = footer.target(*face);
        spec.render(scene, pal, measure, *face, Some(ButtonHit { target: Some(target), ..hit }));
    }
    faces
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn confirm_footer_wraps_the_primary_below_and_keeps_the_right_edge() {
        let one = ConfirmFooter::new(vec![60.0, 120.0], 200.0, false);
        assert!(!one.wraps());
        let faces = one.faces(300.0, 100.0);
        assert_eq!(faces[1].right(), 300.0);
        assert_eq!(faces[1].x - faces[0].right(), CONFIRM.button_gap);
        assert_eq!(faces[0].y, faces[1].y);

        let two = ConfirmFooter::new(vec![60.0, 130.0, 150.0], 300.0, false);
        assert!(two.wraps());
        let faces = two.faces(300.0, 100.0);
        assert_eq!(faces[2].right(), 300.0, "primary keeps the right edge");
        assert_eq!(faces[1].right(), 300.0, "the row above starts at the right edge too");
        assert_eq!(faces[2].y - faces[1].bottom(), CONFIRM.row_gap);
        assert_eq!(two.rows_height(), 2.0 * ButtonSize::Regular.height() + CONFIRM.row_gap);
    }

    #[test]
    fn confirm_width_keeps_a_16px_margin_down_to_the_minimum() {
        for (vw, compact, wide) in [(1440.0, 420.0, 560.0), (800.0, 420.0, 560.0), (480.0, 420.0, 448.0),
            (390.0, 358.0, 358.0), (300.0, 280.0, 280.0)] {
            assert_eq!(ConfirmWidth::Compact.px(vw), compact, "compact @{vw}");
            assert_eq!(ConfirmWidth::Wide.px(vw), wide, "wide @{vw}");
        }
    }

    #[test]
    fn coarse_rows_keep_the_row_gap_between_touch_targets() {
        let fine = ConfirmFooter::new(vec![60.0, 130.0, 150.0], 300.0, false);
        let coarse = ConfirmFooter::new(vec![60.0, 130.0, 150.0], 300.0, true);
        let faces = coarse.faces(300.0, 100.0);
        let targets: Vec<_> = faces.iter().map(|face| coarse.target(*face)).collect();
        for (face, target) in faces.iter().zip(&targets) {
            assert!(target.h >= TOUCH_TARGET && target.w >= face.w);
            assert_eq!(target.center_y(), face.center_y());
        }
        assert_eq!(targets[2].y - targets[1].bottom(), CONFIRM.row_gap, "rows of targets");
        assert_eq!(targets[1].x - targets[0].right(), CONFIRM.button_gap, "targets in a row");
        assert_eq!(coarse.rows_height() - fine.rows_height(), TOUCH_TARGET - ButtonSize::Regular.height());
        assert_eq!(fine.target(faces[0]), faces[0]);
    }

    #[test]
    fn review_footer_shares_coarse_row_step_and_target_expansion() {
        let m = DialogTier::Review.metrics(4.0);
        let fine = ConfirmFooter::with_metrics(vec![180.0, 140.0], 300.0, false, 32.0, m);
        let coarse = ConfirmFooter::with_metrics(vec![180.0, 140.0], 300.0, true, 32.0, m);
        assert!(fine.wraps() && coarse.wraps());
        assert_eq!(fine.rows_height(), 72.0);
        assert_eq!(coarse.rows_height(), 84.0);
        let faces = coarse.faces(300.0, 100.0 + coarse.rows_height() - 32.0);
        let targets: Vec<_> = faces.iter().map(|face| coarse.target(*face)).collect();
        assert_eq!(faces[0].h, 32.0);
        assert_eq!(faces[1].h, 32.0);
        assert_eq!(targets[0].h, TOUCH_TARGET);
        assert_eq!(targets[1].h, TOUCH_TARGET);
        assert_eq!(targets[1].y - targets[0].bottom(), m.row_gap);
    }
}
