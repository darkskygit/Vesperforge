//! Text selection over glyphs painted on the canvas.
//!
//! Each frame, the code that lays out selectable text registers one `TextSpanBox` per painted
//! line fragment, in reading order. The index maps pointer positions to character positions,
//! extends a selection by character, word or line, returns the highlight rectangles and builds
//! the text that `Mod+C` copies.

use std::cell::OnceCell;

use crate::layout::Rect;
use crate::scene::FontWeight;
use crate::text::TextMeasurer;

/// What follows a span when the selection is copied.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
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
    /// Original whitespace omitted by wrapping.
    Whitespace(String),
}

impl SpanBreak {
    pub fn from_whitespace(text: &str) -> Self {
        match text {
            "" => Self::None,
            " " => Self::Space,
            "\n" => Self::Line,
            "\n\n" => Self::Block,
            _ => Self::Whitespace(text.to_owned()),
        }
    }

    fn as_str(&self) -> &str {
        match self {
            Self::None => "",
            Self::Space => " ",
            Self::Line => "\n",
            Self::Block => "\n\n",
            Self::Whitespace(text) => text,
        }
    }
}

/// One painted fragment of selectable text.
#[derive(Clone, Debug, PartialEq)]
pub struct TextSpanBox {
    /// Line box of the fragment. Spans of one visual line share `rect.y` and `rect.h`.
    pub rect: Rect,
    pub text: String,
    /// Stable turn and block identifiers, independent of spans in other blocks.
    pub owner: (i64, u32),
    pub break_after: SpanBreak,
    pub clip: Option<Rect>,
    size_px: f32,
    mono: bool,
    weight: FontWeight,
    boundaries: OnceCell<Vec<f32>>,
}

impl TextSpanBox {
    /// Measures the painted run. Individual character positions are only needed on interaction.
    #[allow(clippy::too_many_arguments)]
    pub fn measured<M: TextMeasurer + ?Sized>(
        mut rect: Rect,
        text: impl Into<String>,
        measurer: &M,
        size_px: f32,
        mono: bool,
        weight: FontWeight,
        break_after: SpanBreak,
    ) -> Self {
        let text = text.into();
        rect.w = measurer.measure_weighted(&text, size_px, mono, weight);
        Self {
            rect,
            text,
            owner: (0, 0),
            break_after,
            clip: None,
            size_px,
            mono,
            weight,
            boundaries: OnceCell::new(),
        }
    }

    fn char_count(&self) -> usize {
        self.boundaries.get().map_or_else(|| self.text.chars().count(), |xs| xs.len() - 1)
    }

    fn boundaries(&self, measurer: &dyn TextMeasurer) -> &[f32] {
        self.boundaries.get_or_init(|| {
            let mut boundaries = Vec::with_capacity(self.text.len() + 1);
            let mut advance = 0.0;
            boundaries.push(self.rect.x);
            let mut buf = [0u8; 4];
            for ch in self.text.chars() {
                advance += measurer.measure_weighted(
                    ch.encode_utf8(&mut buf), self.size_px, self.mono, self.weight,
                );
                boundaries.push(self.rect.x + advance);
            }
            // Keep the last boundary at the painted width, including kerning.
            if advance > 0.0 {
                let scale = self.rect.w / advance;
                for boundary in &mut boundaries {
                    *boundary = self.rect.x + (*boundary - self.rect.x) * scale;
                }
            }
            boundaries
        })
    }

    /// Character offset whose boundary is nearest to `x`.
    fn offset_at(&self, x: f32, measurer: &dyn TextMeasurer) -> usize {
        if x <= self.rect.x {
            return 0;
        }
        if x >= self.rect.x + self.rect.w {
            return self.char_count();
        }
        let mut best = 0;
        let mut best_dist = f32::INFINITY;
        for (idx, bx) in self.boundaries(measurer).iter().enumerate() {
            let dist = (bx - x).abs();
            if dist < best_dist {
                best = idx;
                best_dist = dist;
            }
        }
        best
    }

    pub fn boundary(&self, offset: usize, measurer: &dyn TextMeasurer) -> f32 {
        if offset == 0 {
            return self.rect.x;
        }
        if offset >= self.char_count() {
            return self.rect.x + self.rect.w;
        }
        self.boundaries(measurer).get(offset).copied().unwrap_or(self.rect.x)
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
    drag_start: Option<(f32, f32)>,
}

impl SelectionIndex {
    pub fn new() -> Self {
        Self::default()
    }

    /// Replaces the screen geometry and maps endpoints within their own blocks. Earlier
    /// blocks can grow, fold or scroll without changing a later block's selection.
    pub fn set_spans(&mut self, spans: Vec<TextSpanBox>) {
        if let Some(range) = self.range {
            let remap = |pos| self.remap_endpoint(&spans, pos);
            let range = remap(range.anchor).zip(remap(range.focus));
            let origin = self.origin.map(|(a, b)| remap(a).zip(remap(b)));
            if let Some((anchor, focus)) = range
                && !matches!(origin, Some(None))
            {
                self.range = Some(SelectionRange { anchor, focus });
                self.origin = origin.flatten();
            } else {
                self.clear();
            }
        }
        self.spans = spans;
    }

    fn remap_endpoint(&self, spans: &[TextSpanBox], pos: TextPos) -> Option<TextPos> {
        let old = self.spans.get(pos.span)?;
        let old_start = self
            .spans
            .get(..pos.span)?
            .iter()
            .rposition(|span| span.owner != old.owner)
            .map_or(0, |i| i + 1);
        let new_start = spans.iter().position(|span| span.owner == old.owner)?;
        let new = spans.get(new_start..)?;
        let relative = pos.span - old_start;
        let before = self.spans.get(old_start..pos.span)?;
        let endpoint = old.slice(0, pos.offset);
        if let Some((new_end, new_before)) = new.get(..=relative).and_then(|items| items.split_last())
            && new_end.owner == old.owner
            && new_end.text.starts_with(&endpoint)
            && before.iter().zip(new_before).all(|(a, b)| {
                a.owner == b.owner && a.text == b.text && a.break_after == b.break_after
            })
        {
            return Some(TextPos { span: new_start + relative, offset: pos.offset });
        }

        let mut prefix = String::new();
        for span in before {
            prefix.push_str(&span.text);
            prefix.push_str(span.break_after.as_str());
        }
        prefix.push_str(&endpoint);
        let mut rest = prefix.as_str();
        for (span, item) in new.iter().take_while(|span| span.owner == old.owner).enumerate() {
            if item.text.starts_with(rest) {
                return Some(TextPos { span: new_start + span, offset: rest.chars().count() });
            }
            rest = rest.strip_prefix(&item.text)?.strip_prefix(item.break_after.as_str())?;
        }
        None
    }

    /// True only over painted text. A drag can still extend through the gaps between spans.
    pub fn contains(&self, x: f32, y: f32) -> bool {
        self.spans.iter().any(|span| {
            span.rect.w > 0.0 && span.rect.contains(x, y)
                && span.clip.is_none_or(|clip| clip.contains(x, y))
        })
    }

    pub fn spans(&self) -> &[TextSpanBox] {
        &self.spans
    }

    pub fn range(&self) -> Option<SelectionRange> {
        self.range
    }

    /// Bounds of the turn owners needed to keep the current selection and its drag origin.
    pub fn selected_owner_turns(&self) -> Option<(i64, i64)> {
        let SelectionRange { anchor, focus } = self.range?;
        [Some(anchor), Some(focus), self.origin.map(|(a, _)| a), self.origin.map(|(_, b)| b)]
            .into_iter().flatten().filter_map(|pos| self.spans.get(pos.span).map(|span| span.owner.0))
            .fold(None, |bounds, id| Some(bounds.map_or((id, id), |(lo, hi): (i64, i64)| (lo.min(id), hi.max(id)))))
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
        self.drag_start = None;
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
    pub fn hit(&self, x: f32, y: f32, measurer: &dyn TextMeasurer) -> Option<TextPos> {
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
            let left = span.rect.x;
            let right = span.rect.x + span.rect.w;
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
        let offset = self.spans.get(span)?.offset_at(x, measurer);
        Some(TextPos { span, offset })
    }

    /// Starts a selection at a press. `clicks` is the click count: 2 selects a word and 3 a
    /// line. With `shift` the press moves the focus of the current selection instead.
    /// Returns `false` when no text is near enough, which leaves the selection cleared.
    pub fn press(&mut self, x: f32, y: f32, clicks: u32, shift: bool, measurer: &dyn TextMeasurer) -> bool {
        let Some(pos) = self.hit(x, y, measurer) else {
            self.clear();
            return false;
        };
        self.drag_start = None;
        if shift && let Some(range) = self.range {
            self.origin = None;
            self.granularity = Granularity::Char;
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
        if self.granularity == Granularity::Char {
            self.drag_start = Some((x, y));
        }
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
    pub fn drag(&mut self, x: f32, y: f32, measurer: &dyn TextMeasurer, viewport: Option<Rect>) -> bool {
        if !self.dragging {
            return false;
        }
        if let Some((px, py)) = self.drag_start {
            const DRAG_THRESHOLD: f32 = 4.0;
            if (px - x).hypot(py - y) < DRAG_THRESHOLD {
                return false;
            }
            self.drag_start = None;
        }
        let hit_y = viewport.map_or(y, |bounds| y.clamp(bounds.y, bounds.y + bounds.h));
        let (Some(pos), Some(range)) = (self.hit(x, hit_y, measurer), self.range) else {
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
        self.drag_start = None;
        self.origin = None;
        if self.range.is_some_and(SelectionRange::is_collapsed) {
            self.range = None;
        }
    }

    /// Scroll speed in CSS pixels per frame while a drag holds the pointer past the top or
    /// bottom edge of `bounds`. Negative scrolls up. Zero inside.
    pub fn autoscroll_speed(&self, y: f32, bounds: Rect) -> f32 {
        if !self.dragging || self.drag_start.is_some() {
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
    pub fn highlight_rects(&self, measurer: &dyn TextMeasurer) -> Vec<Rect> {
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
            let x0 = span.boundary(from, measurer);
            let mut x1 = span.boundary(to, measurer);
            // A selected line break shows as a sliver past the last glyph.
            if idx != end.span && span.break_after != SpanBreak::None && to == span.char_count() {
                x1 += span.rect.h * 0.25;
            }
            let rect = Rect::new(x0, span.rect.y, x1 - x0, span.rect.h);
            let rect = span.clip.map_or(rect, |clip| rect.intersect(clip));
            if rect.w <= 0.0 || rect.h <= 0.0 {
                continue;
            }
            match rects.last_mut() {
                Some(last)
                    if last.y == rect.y
                        && last.h == rect.h
                        && (rect.x - (last.x + last.w)).abs() < 0.5 =>
                {
                    last.w = rect.x + rect.w - last.x;
                }
                _ => rects.push(rect),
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

    struct Fixed;

    impl TextMeasurer for Fixed {
        fn measure_weighted(&self, text: &str, size: f32, _: bool, _: FontWeight) -> f32 {
            text.chars().count() as f32 * size
        }
    }

    fn span(x: f32, y: f32, text: &str, break_after: SpanBreak) -> TextSpanBox {
        TextSpanBox::measured(
            Rect::new(x, y, 0.0, 20.0), text, &Fixed, 10.0, false, FontWeight::Regular, break_after,
        )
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
        assert!(index.press(45.0, 10.0, 1, false, &Fixed));
        assert!(index.drag(23.0, 50.0, &Fixed, None));
        index.release();
        assert_eq!(index.selected_text(), "value = compute(x);\nwrapped prose ta");
        assert_eq!(
            index.highlight_rects(&Fixed),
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
        index.press(23.0, 50.0, 1, false, &Fixed);
        index.drag(45.0, 10.0, &Fixed, None);
        assert_eq!(index.selected_text(), "value = compute(x);\nwrapped prose ta");
    }

    #[test]
    fn double_click_selects_word_and_drag_extends_by_words() {
        let mut index = index();
        index.press(133.0, 5.0, 2, false, &Fixed);
        assert_eq!(index.selected_text(), "compute");
        index.drag(52.0, 5.0, &Fixed, None);
        assert_eq!(index.selected_text(), "value = compute");
        index.release();
        assert!(index.has_selection());
    }

    #[test]
    fn double_click_on_cjk_selects_one_ideograph() {
        let mut index = index();
        index.press(14.0, 85.0, 2, false, &Fixed);
        assert_eq!(index.selected_text(), "文");
    }

    #[test]
    fn triple_click_selects_the_visual_line() {
        let mut index = index();
        index.press(5.0, 5.0, 3, false, &Fixed);
        assert_eq!(index.selected_text(), "let value = compute(x);");
    }

    #[test]
    fn shift_click_extends_the_current_selection() {
        let mut index = index();
        index.press(0.0, 25.0, 1, false, &Fixed);
        index.drag(70.0, 25.0, &Fixed, None);
        index.release();
        assert_eq!(index.selected_text(), "wrapped");
        index.press(40.0, 45.0, 1, true, &Fixed);
        index.release();
        assert_eq!(index.selected_text(), "wrapped prose tail");
    }

    #[test]
    fn click_without_drag_and_press_far_from_text_clear() {
        let mut index = index();
        index.press(45.0, 10.0, 1, false, &Fixed);
        index.release();
        assert!(!index.has_selection());
        assert_eq!(index.selected_text(), "");
        let mut empty = SelectionIndex::new();
        assert!(!empty.press(10.0, 10.0, 1, false, &Fixed));
    }

    #[test]
    fn points_outside_text_snap_to_nearest_line_and_end() {
        let index = index();
        assert_eq!(index.hit(500.0, 5.0, &Fixed), Some(TextPos { span: 1, offset: 11 }));
        assert_eq!(index.hit(-30.0, -100.0, &Fixed), Some(TextPos { span: 0, offset: 0 }));
        assert_eq!(index.hit(16.0, 500.0, &Fixed), Some(TextPos { span: 4, offset: 2 }));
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
    fn append_can_rewrap_the_active_span_without_moving_utf8_endpoints() {
        let mut index = SelectionIndex::new();
        index.set_spans(vec![span(0.0, 0.0, "one 中文 three", SpanBreak::None)]);
        index.press(40.0, 10.0, 1, false, &Fixed);
        index.drag(120.0, 10.0, &Fixed, None);
        index.release();
        assert_eq!(index.selected_text(), "中文 three");

        index.set_spans(vec![
            span(0.0, 0.0, "one 中文", SpanBreak::Space),
            span(0.0, 20.0, "three 四", SpanBreak::None),
        ]);
        assert_eq!(index.selected_text(), "中文 three");
        index.set_spans(vec![span(0.0, 0.0, "新", SpanBreak::None)]);
        assert!(index.selected_text().is_empty());
    }

    #[test]
    fn selection_word_and_line_remap_during_drag_and_after_release() {
        for clicks in [2, 3] {
            let mut index = SelectionIndex::new();
            index.set_spans(vec![span(0.0, 0.0, "one word", SpanBreak::None)]);
            index.press(50.0, 10.0, clicks, false, &Fixed);
            let selected = if clicks == 2 { "word" } else { "one word" };
            index.set_spans(vec![
                span(0.0, 0.0, "one", SpanBreak::Space),
                span(0.0, 20.0, "word", SpanBreak::None),
            ]);
            assert!(index.is_dragging());
            assert_eq!(index.selected_text(), selected);
            index.drag(10.0, 10.0, &Fixed, None);
            assert_eq!(index.selected_text(), "one word");
            index.release();
            assert!(index.origin.is_none());
            index.set_spans(vec![span(0.0, 0.0, "one word and more", SpanBreak::None)]);
            assert_eq!(index.selected_text(), "one word");
        }
    }

    #[test]
    fn selection_survives_changed_output_in_an_earlier_owner() {
        let owned = |owner, y, text, after| {
            let mut span = span(0.0, y, text, after);
            span.owner = owner;
            span
        };
        let mut index = SelectionIndex::new();
        index.set_spans(vec![
            owned((1, 1), 0.0, "earlier command output", SpanBreak::Block),
            owned((2, 1), 20.0, "later reply", SpanBreak::Block),
            owned((2, 2), 40.0, "tail text", SpanBreak::None),
        ]);
        index.press(60.0, 30.0, 1, false, &Fixed);
        index.drag(40.0, 50.0, &Fixed, None);
        index.release();
        index.set_spans(vec![
            owned((1, 1), 0.0, "tail of running command", SpanBreak::Line),
            owned((1, 1), 20.0, "new output", SpanBreak::Block),
            owned((2, 1), 40.0, "later reply", SpanBreak::Block),
            owned((2, 2), 60.0, "tail text", SpanBreak::None),
        ]);
        assert_eq!(index.selected_text(), "reply\n\ntail");
        assert_eq!(
            index.highlight_rects(&Fixed).first().map(|rect| rect.y),
            Some(40.0)
        );
    }

    #[test]
    fn autoscroll_speeds_up_past_the_edges_only_while_dragging() {
        let mut index = index();
        let bounds = Rect::new(0.0, 100.0, 400.0, 400.0);
        assert_eq!(index.autoscroll_speed(90.0, bounds), 0.0);
        index.press(5.0, 5.0, 1, false, &Fixed);
        assert_eq!(index.autoscroll_speed(90.0, bounds), 0.0);
        index.drag(15.0, 5.0, &Fixed, None);
        assert_eq!(index.autoscroll_speed(300.0, bounds), 0.0);
        assert!(index.autoscroll_speed(110.0, bounds) < 0.0);
        assert_eq!(index.autoscroll_speed(10_000.0, bounds), 28.0);
    }

    #[test]
    fn character_boundaries_are_measured_only_on_demand() {
        use std::cell::Cell;

        struct Counting(Cell<usize>);
        impl TextMeasurer for Counting {
            fn measure_weighted(&self, text: &str, size: f32, _: bool, _: FontWeight) -> f32 {
                self.0.set(self.0.get() + 1);
                text.chars().count() as f32 * size
            }
        }
        let measurer = Counting(Cell::new(0));
        let span = TextSpanBox::measured(
            Rect::new(5.0, 0.0, 30.0, 20.0), "ab中", &measurer, 5.0,
            false, FontWeight::Regular, SpanBreak::None,
        );
        assert_eq!(measurer.0.get(), 1);
        assert_eq!(span.boundary(3, &measurer), 20.0);
        assert_eq!(measurer.0.get(), 1);
        assert_eq!(span.offset_at(14.0, &measurer), 2);
        assert_eq!(span.boundaries(&measurer), &[5.0, 10.0, 15.0, 20.0]);
        assert_eq!(measurer.0.get(), 4);
    }
}
