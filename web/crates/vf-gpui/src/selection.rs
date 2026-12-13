//! Text selection over glyphs painted on the canvas.
//!
//! Each frame, the code that lays out selectable text registers one `TextSpanBox` per painted
//! line fragment, in reading order. The index maps pointer positions to character positions,
//! extends a selection by character, word or line, returns the highlight rectangles and builds
//! the text that `Mod+C` copies.

use crate::layout::Rect;
use crate::scene::FontWeight;
use crate::text::TextMeasurer;

/// What follows a span when the selection is copied.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum SpanBreak {
    /// The next span continues the same run of text, such as the next style on a line.
    #[default]
    None,
    /// The line wrapped at a space that the layout dropped.
    Space,
    /// A hard line break, such as the end of a code line.
    Line,
    /// The end of a paragraph or block.
    Block,
}

impl SpanBreak {
    fn as_str(self) -> &'static str {
        match self {
            Self::None => "",
            Self::Space => " ",
            Self::Line => "\n",
            Self::Block => "\n\n",
        }
    }
}

/// One painted fragment of selectable text.
#[derive(Clone, Debug, PartialEq)]
pub struct TextSpanBox {
    /// Line box of the fragment. Spans of one visual line share `rect.y` and `rect.h`.
    pub rect: Rect,
    pub text: String,
    /// X position of every character boundary, `text.chars().count() + 1` values starting at
    /// `rect.x`.
    pub boundaries: Vec<f32>,
    pub break_after: SpanBreak,
}

impl TextSpanBox {
    /// Builds a span whose boundaries come from per-character advances.
    #[allow(clippy::too_many_arguments)]
    pub fn measured<M: TextMeasurer + ?Sized>(
        rect: Rect,
        text: impl Into<String>,
        measurer: &M,
        size_px: f32,
        mono: bool,
        weight: FontWeight,
        break_after: SpanBreak,
    ) -> Self {
        let text = text.into();
        let mut boundaries = Vec::with_capacity(text.len() + 1);
        let mut x = rect.x;
        boundaries.push(x);
        let mut buf = [0u8; 4];
        for ch in text.chars() {
            x += measurer.measure_weighted(ch.encode_utf8(&mut buf), size_px, mono, weight);
            boundaries.push(x);
        }
        Self {
            rect,
            text,
            boundaries,
            break_after,
        }
    }

    fn char_count(&self) -> usize {
        self.boundaries.len().saturating_sub(1)
    }

    /// Character offset whose boundary is nearest to `x`.
    fn offset_at(&self, x: f32) -> usize {
        let mut best = 0;
        let mut best_dist = f32::INFINITY;
        for (idx, bx) in self.boundaries.iter().enumerate() {
            let dist = (bx - x).abs();
            if dist < best_dist {
                best = idx;
                best_dist = dist;
            }
        }
        best
    }

    fn boundary(&self, offset: usize) -> f32 {
        self.boundaries
            .get(offset.min(self.char_count()))
            .copied()
            .unwrap_or(self.rect.x)
    }

    fn slice(&self, start: usize, end: usize) -> String {
        self.text
            .chars()
            .skip(start)
            .take(end.saturating_sub(start))
            .collect()
    }

    fn same_line(&self, other: &Self) -> bool {
        self.rect.y == other.rect.y && self.rect.h == other.rect.h
    }
}

/// Position between two characters: before character `offset` of span `span`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct TextPos {
    pub span: usize,
    pub offset: usize,
}

/// Selection from where the drag started to where it is now. Either end can come first.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct SelectionRange {
    pub anchor: TextPos,
    pub focus: TextPos,
}

impl SelectionRange {
    pub fn caret(pos: TextPos) -> Self {
        Self {
            anchor: pos,
            focus: pos,
        }
    }

    /// Start and end in reading order.
    pub fn ordered(self) -> (TextPos, TextPos) {
        if self.anchor <= self.focus {
            (self.anchor, self.focus)
        } else {
            (self.focus, self.anchor)
        }
    }

    pub fn is_collapsed(self) -> bool {
        self.anchor == self.focus
    }
}

/// Unit a drag extends by: characters after one click, words after two, lines after three.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum Granularity {
    #[default]
    Char,
    Word,
    Line,
}

/// Selectable text of one frame and the selection over it.
#[derive(Clone, Debug, Default)]
pub struct SelectionIndex {
    spans: Vec<TextSpanBox>,
    range: Option<SelectionRange>,
    /// Range the double or triple click selected. A drag keeps it and extends by `granularity`.
    origin: Option<(TextPos, TextPos)>,
    granularity: Granularity,
    dragging: bool,
}

impl SelectionIndex {
    pub fn new() -> Self {
        Self::default()
    }

    /// Replaces the spans with the ones laid out this frame. Keep the same order and span count
    /// between frames to keep the selection. A selection past the new spans is dropped.
    pub fn set_spans(&mut self, spans: Vec<TextSpanBox>) {
        self.spans = spans;
        let fits = |pos: TextPos, spans: &[TextSpanBox]| {
            spans
                .get(pos.span)
                .is_some_and(|span| pos.offset <= span.char_count())
        };
        if let Some(range) = self.range
            && !(fits(range.anchor, &self.spans) && fits(range.focus, &self.spans))
        {
            self.clear();
        }
    }

    pub fn spans(&self) -> &[TextSpanBox] {
        &self.spans
    }

    pub fn range(&self) -> Option<SelectionRange> {
        self.range
    }

    pub fn is_dragging(&self) -> bool {
        self.dragging
    }

    pub fn has_selection(&self) -> bool {
        self.range.is_some_and(|range| !range.is_collapsed())
    }

    pub fn clear(&mut self) {
        self.range = None;
        self.origin = None;
        self.dragging = false;
        self.granularity = Granularity::Char;
    }

    /// Selects every span.
    pub fn select_all(&mut self) {
        let Some(last) = self.spans.len().checked_sub(1) else {
            return;
        };
        let end = TextPos {
            span: last,
            offset: self.spans.get(last).map_or(0, TextSpanBox::char_count),
        };
        self.range = Some(SelectionRange {
            anchor: TextPos::default(),
            focus: end,
        });
        self.origin = None;
    }

    /// Text position under or nearest to `(x, y)`. A point above or below all text snaps to the
    /// nearest line, and a point beside a line snaps to its nearest end.
    pub fn hit(&self, x: f32, y: f32) -> Option<TextPos> {
        let mut line_dist = f32::INFINITY;
        let mut line_y = None;
        for span in &self.spans {
            let dist = if y < span.rect.y {
                span.rect.y - y
            } else if y > span.rect.y + span.rect.h {
                y - span.rect.y - span.rect.h
            } else {
                0.0
            };
            if dist < line_dist {
                line_dist = dist;
                line_y = Some((span.rect.y, span.rect.h));
            }
        }
        let (ly, lh) = line_y?;
        let mut best: Option<(usize, f32)> = None;
        for (idx, span) in self.spans.iter().enumerate() {
            if span.rect.y != ly || span.rect.h != lh {
                continue;
            }
            let left = span.boundary(0);
            let right = span.boundary(span.char_count());
            let dist = if x < left {
                left - x
            } else if x > right {
                x - right
            } else {
                0.0
            };
            if best.is_none_or(|(_, d)| dist < d) {
                best = Some((idx, dist));
            }
        }
        let (span, _) = best?;
        let offset = self.spans.get(span)?.offset_at(x);
        Some(TextPos { span, offset })
    }

    /// Starts a selection at a press. `clicks` is the click count: 2 selects a word and 3 a
    /// line. With `shift` the press moves the focus of the current selection instead.
    /// Returns `false` when no text is near enough, which leaves the selection cleared.
    pub fn press(&mut self, x: f32, y: f32, clicks: u32, shift: bool) -> bool {
        let Some(pos) = self.hit(x, y) else {
            self.clear();
            return false;
        };
        if shift && let Some(range) = self.range {
            self.range = Some(SelectionRange {
                anchor: range.anchor,
                focus: pos,
            });
            self.dragging = true;
            return true;
        }
        self.granularity = match clicks {
            0 | 1 => Granularity::Char,
            2 => Granularity::Word,
            _ => Granularity::Line,
        };
        let (start, end) = self.unit_at(pos);
        self.origin = (self.granularity != Granularity::Char).then_some((start, end));
        self.range = Some(SelectionRange {
            anchor: start,
            focus: end,
        });
        self.dragging = true;
        true
    }

    /// Moves the focus to the pointer while dragging. Returns `true` when the range changed.
    pub fn drag(&mut self, x: f32, y: f32) -> bool {
        if !self.dragging {
            return false;
        }
        let (Some(pos), Some(range)) = (self.hit(x, y), self.range) else {
            return false;
        };
        let next = match self.origin {
            None => SelectionRange {
                anchor: range.anchor,
                focus: pos,
            },
            Some((start, end)) => {
                let (unit_start, unit_end) = self.unit_at(pos);
                if pos < start {
                    SelectionRange {
                        anchor: end,
                        focus: unit_start,
                    }
                } else {
                    SelectionRange {
                        anchor: start,
                        focus: unit_end.max(end),
                    }
                }
            }
        };
        let changed = Some(next) != self.range;
        self.range = Some(next);
        changed
    }

    /// Ends a drag. A single click that selected nothing clears the selection.
    pub fn release(&mut self) {
        self.dragging = false;
        if self.range.is_some_and(SelectionRange::is_collapsed) {
            self.range = None;
        }
    }

    /// Scroll speed in CSS pixels per frame while a drag holds the pointer past the top or
    /// bottom edge of `bounds`. Negative scrolls up. Zero inside.
    pub fn autoscroll_speed(&self, y: f32, bounds: Rect) -> f32 {
        if !self.dragging {
            return 0.0;
        }
        const EDGE: f32 = 24.0;
        const MAX: f32 = 28.0;
        let top = bounds.y + EDGE;
        let bottom = bounds.y + bounds.h - EDGE;
        if y < top {
            -((top - y) / EDGE * 6.0).min(MAX)
        } else if y > bottom {
            ((y - bottom) / EDGE * 6.0).min(MAX)
        } else {
            0.0
        }
    }

    /// Range covered by the selection unit at `pos` for the current granularity.
    fn unit_at(&self, pos: TextPos) -> (TextPos, TextPos) {
        match self.granularity {
            Granularity::Char => (pos, pos),
            Granularity::Word => self.word_at(pos),
            Granularity::Line => self.line_at(pos),
        }
    }

    fn word_at(&self, pos: TextPos) -> (TextPos, TextPos) {
        let Some(span) = self.spans.get(pos.span) else {
            return (pos, pos);
        };
        let chars: Vec<char> = span.text.chars().collect();
        if chars.is_empty() {
            return (pos, pos);
        }
        // Take the character after the position, or the one before it at the end of the span.
        let at = pos.offset.min(chars.len() - 1);
        let class = chars.get(at).copied().map_or(CharClass::Space, char_class);
        let mut start = at;
        while start > 0
            && chars
                .get(start - 1)
                .is_some_and(|&ch| joins(class, char_class(ch)))
        {
            start -= 1;
        }
        let mut end = at + 1;
        while chars.get(end).is_some_and(|&ch| joins(class, char_class(ch))) {
            end += 1;
        }
        (
            TextPos {
                span: pos.span,
                offset: start,
            },
            TextPos {
                span: pos.span,
                offset: end,
            },
        )
    }

    fn line_at(&self, pos: TextPos) -> (TextPos, TextPos) {
        let Some(span) = self.spans.get(pos.span) else {
            return (pos, pos);
        };
        let mut first = pos.span;
        while first > 0
            && self
                .spans
                .get(first - 1)
                .is_some_and(|prev| prev.same_line(span))
        {
            first -= 1;
        }
        let mut last = pos.span;
        while self
            .spans
            .get(last + 1)
            .is_some_and(|next| next.same_line(span))
        {
            last += 1;
        }
        (
            TextPos {
                span: first,
                offset: 0,
            },
            TextPos {
                span: last,
                offset: self.spans.get(last).map_or(0, TextSpanBox::char_count),
            },
        )
    }

    /// Text of the selection as `Mod+C` copies it, or an empty string.
    pub fn selected_text(&self) -> String {
        let Some(range) = self.range.filter(|range| !range.is_collapsed()) else {
            return String::new();
        };
        let (start, end) = range.ordered();
        let mut out = String::new();
        for idx in start.span..=end.span {
            let Some(span) = self.spans.get(idx) else {
                break;
            };
            let from = if idx == start.span { start.offset } else { 0 };
            let to = if idx == end.span {
                end.offset
            } else {
                span.char_count()
            };
            out.push_str(&span.slice(from, to));
            if idx != end.span {
                out.push_str(span.break_after.as_str());
            }
        }
        out
    }

    /// Highlight rectangles of the selection, one per line, each the full line box height.
    pub fn highlight_rects(&self) -> Vec<Rect> {
        let Some(range) = self.range.filter(|range| !range.is_collapsed()) else {
            return Vec::new();
        };
        let (start, end) = range.ordered();
        let mut rects: Vec<Rect> = Vec::new();
        for idx in start.span..=end.span {
            let Some(span) = self.spans.get(idx) else {
                break;
            };
            let from = if idx == start.span { start.offset } else { 0 };
            let to = if idx == end.span {
                end.offset
            } else {
                span.char_count()
            };
            let x0 = span.boundary(from);
            let mut x1 = span.boundary(to);
            // A selected line break shows as a sliver past the last glyph.
            if idx != end.span && span.break_after != SpanBreak::None && to == span.char_count() {
                x1 += span.rect.h * 0.25;
            }
            if x1 <= x0 {
                continue;
            }
            match rects.last_mut() {
                Some(last)
                    if last.y == span.rect.y
                        && last.h == span.rect.h
                        && (x0 - (last.x + last.w)).abs() < 0.5 =>
                {
                    last.w = x1 - last.x;
                }
                _ => rects.push(Rect::new(x0, span.rect.y, x1 - x0, span.rect.h)),
            }
        }
        rects
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum CharClass {
    Word,
    Ideograph,
    Space,
    Punct,
}

fn char_class(ch: char) -> CharClass {
    if ch.is_whitespace() {
        CharClass::Space
    } else if is_ideograph(ch) {
        CharClass::Ideograph
    } else if ch.is_alphanumeric() || ch == '_' {
        CharClass::Word
    } else {
        CharClass::Punct
    }
}

/// Whether a neighbor of class `next` belongs to the same word as a character of class `class`.
/// Runs of letters, spaces and punctuation join. Each CJK ideograph or kana is its own word,
/// since the canvas has no dictionary to segment them.
fn joins(class: CharClass, next: CharClass) -> bool {
    class == next && class != CharClass::Ideograph
}

fn is_ideograph(ch: char) -> bool {
    matches!(ch as u32,
        0x3040..=0x30FF | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0xAC00..=0xD7AF
        | 0x20000..=0x2FA1F)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Monospaced boundaries, 10 px per character.
    fn span(x: f32, y: f32, text: &str, break_after: SpanBreak) -> TextSpanBox {
        let n = text.chars().count();
        TextSpanBox {
            rect: Rect::new(x, y, n as f32 * 10.0, 20.0),
            text: text.to_owned(),
            boundaries: (0..=n).map(|i| x + i as f32 * 10.0).collect(),
            break_after,
        }
    }

    fn index() -> SelectionIndex {
        let mut index = SelectionIndex::new();
        index.set_spans(vec![
            span(0.0, 0.0, "let value = ", SpanBreak::None),
            span(120.0, 0.0, "compute(x);", SpanBreak::Line),
            span(0.0, 20.0, "wrapped prose", SpanBreak::Space),
            span(0.0, 40.0, "tail", SpanBreak::Block),
            span(0.0, 80.0, "中文选择", SpanBreak::None),
        ]);
        index
    }

    #[test]
    fn drag_across_spans_and_lines_copies_with_breaks() {
        let mut index = index();
        assert!(index.press(45.0, 10.0, 1, false));
        assert!(index.drag(23.0, 50.0));
        index.release();
        assert_eq!(index.selected_text(), "value = compute(x);\nwrapped prose ta");
        assert_eq!(
            index.highlight_rects(),
            vec![
                Rect::new(40.0, 0.0, 195.0, 20.0),
                Rect::new(0.0, 20.0, 135.0, 20.0),
                Rect::new(0.0, 40.0, 20.0, 20.0),
            ]
        );
    }

    #[test]
    fn drag_backwards_selects_the_same_text() {
        let mut index = index();
        index.press(23.0, 50.0, 1, false);
        index.drag(45.0, 10.0);
        assert_eq!(index.selected_text(), "value = compute(x);\nwrapped prose ta");
    }

    #[test]
    fn double_click_selects_word_and_drag_extends_by_words() {
        let mut index = index();
        index.press(133.0, 5.0, 2, false);
        assert_eq!(index.selected_text(), "compute");
        index.drag(52.0, 5.0);
        assert_eq!(index.selected_text(), "value = compute");
        index.release();
        assert!(index.has_selection());
    }

    #[test]
    fn double_click_on_cjk_selects_one_ideograph() {
        let mut index = index();
        index.press(14.0, 85.0, 2, false);
        assert_eq!(index.selected_text(), "文");
    }

    #[test]
    fn triple_click_selects_the_visual_line() {
        let mut index = index();
        index.press(5.0, 5.0, 3, false);
        assert_eq!(index.selected_text(), "let value = compute(x);");
    }

    #[test]
    fn shift_click_extends_the_current_selection() {
        let mut index = index();
        index.press(0.0, 25.0, 1, false);
        index.drag(70.0, 25.0);
        index.release();
        assert_eq!(index.selected_text(), "wrapped");
        index.press(40.0, 45.0, 1, true);
        index.release();
        assert_eq!(index.selected_text(), "wrapped prose tail");
    }

    #[test]
    fn click_without_drag_and_press_far_from_text_clear() {
        let mut index = index();
        index.press(45.0, 10.0, 1, false);
        index.release();
        assert!(!index.has_selection());
        assert_eq!(index.selected_text(), "");
        let mut empty = SelectionIndex::new();
        assert!(!empty.press(10.0, 10.0, 1, false));
    }

    #[test]
    fn points_outside_text_snap_to_nearest_line_and_end() {
        let index = index();
        assert_eq!(index.hit(500.0, 5.0), Some(TextPos { span: 1, offset: 11 }));
        assert_eq!(index.hit(-30.0, -100.0), Some(TextPos { span: 0, offset: 0 }));
        assert_eq!(index.hit(16.0, 500.0), Some(TextPos { span: 4, offset: 2 }));
    }

    #[test]
    fn select_all_and_respanning_keep_or_drop_selection() {
        let mut index = index();
        index.select_all();
        assert!(index.selected_text().ends_with("tail\n\n中文选择"));
        index.set_spans(vec![span(0.0, 0.0, "x", SpanBreak::None)]);
        assert_eq!(index.range(), None);
    }

    #[test]
    fn autoscroll_speeds_up_past_the_edges_only_while_dragging() {
        let mut index = index();
        let bounds = Rect::new(0.0, 100.0, 400.0, 400.0);
        assert_eq!(index.autoscroll_speed(90.0, bounds), 0.0);
        index.press(5.0, 5.0, 1, false);
        assert_eq!(index.autoscroll_speed(300.0, bounds), 0.0);
        assert!(index.autoscroll_speed(110.0, bounds) < 0.0);
        assert_eq!(index.autoscroll_speed(10_000.0, bounds), 28.0);
    }

    #[test]
    fn measured_span_sums_character_advances() {
        struct Fixed;
        impl TextMeasurer for Fixed {
            fn measure_weighted(&self, text: &str, size: f32, _: bool, _: FontWeight) -> f32 {
                text.chars().count() as f32 * size * 0.5
            }
        }
        let span = TextSpanBox::measured(
            Rect::new(5.0, 0.0, 30.0, 20.0),
            "ab中",
            &Fixed,
            10.0,
            false,
            FontWeight::Regular,
            SpanBreak::None,
        );
        assert_eq!(span.boundaries, vec![5.0, 10.0, 15.0, 20.0]);
    }
}
