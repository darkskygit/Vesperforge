//! Pure Rust multi-line text editor with Unicode grapheme and word navigation.

use std::borrow::Cow;
use std::collections::VecDeque;
use std::ops::Range;

use unicode_segmentation::UnicodeSegmentation;
use vf_gpui::scene::FontWeight;
use vf_gpui::text::{TextMeasurer, wrap_text_ranges};

const UNDO_LIMIT: usize = 128;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Preedit {
    pub text: String,
    pub clause: Option<(usize, usize)>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct WrappedLine {
    pub visible: Range<usize>,
    pub range: Range<usize>,
    pub width: f32,
}

#[derive(Clone, Debug)]
struct UndoEntry {
    text: String,
    cursor: usize,
    anchor: usize,
    coalescing: bool,
}

#[derive(Clone, Debug, Default)]
struct UndoStack {
    undo: VecDeque<UndoEntry>,
    redo: Vec<UndoEntry>,
}

impl UndoStack {
    fn clear(&mut self) {
        self.undo.clear();
        self.redo.clear();
    }

    fn push(&mut self, text: &str, cursor: usize, anchor: usize, coalesce: bool) {
        self.redo.clear();
        if coalesce && self.undo.back().is_some_and(|e| e.coalescing) {
            return;
        }
        if self.undo.len() >= UNDO_LIMIT {
            self.undo.pop_front();
        }
        self.undo.push_back(UndoEntry {
            text: text.to_owned(),
            cursor,
            anchor,
            coalescing: coalesce,
        });
    }

    fn break_coalesce(&mut self) {
        if let Some(last) = self.undo.back_mut() {
            last.coalescing = false;
        }
    }

    fn step(&mut self, redo: bool, t: &str, c: usize, a: usize) -> Option<UndoEntry> {
        let cur = UndoEntry {
            text: t.to_owned(),
            cursor: c,
            anchor: a,
            coalescing: false,
        };
        if redo {
            let next = self.redo.pop()?;
            if self.undo.len() >= UNDO_LIMIT {
                self.undo.pop_front();
            }
            self.undo.push_back(cur);
            Some(next)
        } else {
            let prev = self.undo.pop_back()?;
            self.redo.push(cur);
            Some(prev)
        }
    }
}

/// Pure Rust text buffer with grapheme cursor, selection, IME preedit, soft wrap, and undo stack.
#[derive(Clone, Debug)]
pub struct TextEditState {
    pub text: String,
    pub cursor: usize,
    pub anchor: usize,
    pub preedit: Option<Preedit>,
    pub scroll_x: f32,
    pub scroll_y: f32,
    pub multiline: bool,
    pub max_chars: Option<usize>,
    undo: UndoStack,
    preferred_x: Option<f32>,
}

impl TextEditState {
    pub fn new(multiline: bool, max_chars: Option<usize>) -> Self {
        Self {
            text: String::new(),
            cursor: 0,
            anchor: 0,
            preedit: None,
            scroll_x: 0.0,
            scroll_y: 0.0,
            multiline,
            max_chars,
            undo: UndoStack::default(),
            preferred_x: None,
        }
    }

    pub fn is_composing(&self) -> bool {
        self.preedit.is_some()
    }

    pub fn has_selection(&self) -> bool {
        self.cursor != self.anchor
    }

    pub fn selection_range(&self) -> (usize, usize) {
        if self.cursor <= self.anchor {
            (self.cursor, self.anchor)
        } else {
            (self.anchor, self.cursor)
        }
    }

    /// Replaces buffer text without recording undo history (used for initial ephemeral loads).
    pub fn set_text_external(&mut self, text: &str) {
        let norm = self.normalize_input(text);
        self.text = self.truncate_to_max(norm, 0);
        self.cursor = self.text.len();
        self.anchor = self.cursor;
        self.preedit = None;
        self.preferred_x = None;
        if self.text.is_empty() {
            self.scroll_x = 0.0;
            self.scroll_y = 0.0;
        }
        self.undo.break_coalesce();
    }

    /// Resets buffer, undo stack, and scroll offsets when switching to another session or branch.
    pub fn reset_for_session(&mut self, text: &str) {
        self.undo.clear();
        self.scroll_x = 0.0;
        self.scroll_y = 0.0;
        self.set_text_external(text);
    }

    /// Replaces buffer text within the same draft key while preserving prior non-empty text in undo.
    pub fn set_text_external_with_undo(&mut self, text: &str) {
        if !self.text.is_empty() {
            self.undo.push(&self.text, self.cursor, self.anchor, false);
        }
        self.set_text_external(text);
    }

    pub fn display_text(&self) -> Cow<'_, str> {
        let Some(pre) = &self.preedit else {
            return Cow::Borrowed(&self.text);
        };
        let (a, b) = self.selection_range();
        Cow::Owned(format!(
            "{}{}{}",
            self.text.get(..a).unwrap_or(""),
            pre.text,
            self.text.get(b..).unwrap_or("")
        ))
    }

    pub fn preedit_display_range(&self) -> Option<Range<usize>> {
        self.preedit.as_ref().map(|p| {
            let (a, _) = self.selection_range();
            a..a + p.text.len()
        })
    }

    pub fn set_preedit(&mut self, raw: String, clause: Option<(usize, usize)>) {
        self.preedit = (!raw.is_empty()).then(|| Preedit {
            clause: clause.map(|(s, e)| {
                let s = clamp_char(&raw, s.min(raw.len()));
                (s, clamp_char(&raw, e.min(raw.len()).max(s)))
            }),
            text: raw,
        });
        self.preferred_x = None;
    }

    pub fn commit_preedit(&mut self, text: &str) -> bool {
        let had = self.preedit.take().is_some();
        self.insert_text(text) || had
    }

    pub fn select_all(&mut self) {
        self.anchor = 0;
        self.cursor = self.text.len();
        self.preferred_x = None;
    }

    pub fn insert_text(&mut self, raw: &str) -> bool {
        let (a, b) = self.selection_range();
        let kept = self.text.get(..a).unwrap_or("").chars().count()
            + self.text.get(b..).unwrap_or("").chars().count();
        let ins = self.truncate_to_max(self.normalize_input(raw), kept);
        if ins.is_empty() && a == b {
            return false;
        }
        let coalesce = a == b
            && !ins.is_empty()
            && !ins.chars().any(char::is_whitespace)
            && ins.graphemes(true).count() == 1;
        self.undo
            .push(&self.text, self.cursor, self.anchor, coalesce);
        self.text.replace_range(a..b, &ins);
        self.cursor = a + ins.len();
        self.anchor = self.cursor;
        self.preferred_x = None;
        true
    }

    pub fn delete_backward(&mut self) -> bool {
        let (a, b) = self.selection_range();
        self.delete_range(
            if a != b {
                a
            } else {
                prev_grapheme(&self.text, a)
            },
            b,
        )
    }

    pub fn delete_forward(&mut self) -> bool {
        let (a, b) = self.selection_range();
        self.delete_range(
            a,
            if a != b {
                b
            } else {
                next_grapheme(&self.text, b)
            },
        )
    }

    pub fn delete_word_backward(&mut self) -> bool {
        let (a, b) = self.selection_range();
        self.delete_range(if a != b { a } else { prev_word(&self.text, a) }, b)
    }

    pub fn delete_to_line_end(&mut self) -> bool {
        let (a, b) = self.selection_range();
        if a != b {
            return self.delete_range(a, b);
        }
        let end = match self.text.get(a..).unwrap_or("").find('\n') {
            Some(0) => a + 1,
            Some(off) => a + off,
            None => self.text.len(),
        };
        self.delete_range(a, end)
    }

    fn delete_range(&mut self, start: usize, end: usize) -> bool {
        if start >= end || end > self.text.len() {
            return false;
        }
        self.undo.push(&self.text, self.cursor, self.anchor, false);
        self.text.replace_range(start..end, "");
        self.cursor = start;
        self.anchor = start;
        self.preferred_x = None;
        true
    }

    pub fn move_horiz(&mut self, right: bool, extend: bool, by_word: bool) {
        let target = if !extend && self.has_selection() && !by_word {
            if right {
                self.selection_range().1
            } else {
                self.selection_range().0
            }
        } else if by_word {
            if right {
                next_word(&self.text, self.cursor)
            } else {
                prev_word(&self.text, self.cursor)
            }
        } else if right {
            next_grapheme(&self.text, self.cursor)
        } else {
            prev_grapheme(&self.text, self.cursor)
        };
        self.set_cursor(target, extend);
    }

    pub fn move_doc(&mut self, end: bool, extend: bool) {
        self.set_cursor(if end { self.text.len() } else { 0 }, extend);
    }

    pub fn move_line(&mut self, end: bool, extend: bool, lines: &[WrappedLine]) {
        let idx = line_index_for_offset(lines, self.cursor);
        let Some(l) = lines.get(idx) else {
            self.set_cursor(if end { self.text.len() } else { 0 }, extend);
            return;
        };
        let off = if end {
            let shared_soft_end = lines
                .get(idx + 1)
                .is_some_and(|next| next.range.start == l.range.end);
            if shared_soft_end {
                if l.visible.end < l.range.end {
                    l.visible.end
                } else if l.range.end > l.range.start {
                    prev_grapheme(&self.text, l.range.end).max(l.range.start)
                } else {
                    l.range.end
                }
            } else {
                l.range.end
            }
        } else {
            l.range.start
        };
        self.set_cursor(off.min(self.text.len()), extend);
    }

    pub fn visual_line_index(&self, lines: &[WrappedLine]) -> usize {
        line_index_for_offset(lines, self.cursor)
    }

    pub fn move_vertical(
        &mut self,
        down: bool,
        extend: bool,
        lines: &[WrappedLine],
        m: &dyn TextMeasurer,
        fs: f32,
        mono: bool,
    ) {
        if lines.is_empty() {
            return;
        }
        let (idx, cur_x) = self.caret_pos_in_lines(&self.text, self.cursor, lines, m, fs, mono);
        let tx = self.preferred_x.unwrap_or(cur_x);
        let next = if down {
            if idx + 1 >= lines.len() {
                self.set_cursor(self.text.len(), extend);
                return;
            }
            idx + 1
        } else {
            if idx == 0 {
                self.set_cursor(0, extend);
                return;
            }
            idx - 1
        };
        self.cursor =
            hit_test_line(&self.text, lines.get(next), tx, m, fs, mono).min(self.text.len());
        if !extend {
            self.anchor = self.cursor;
        }
        self.preferred_x = Some(tx);
        self.undo.break_coalesce();
    }

    pub fn undo(&mut self) -> bool {
        self.apply_history(false)
    }

    pub fn redo(&mut self) -> bool {
        self.apply_history(true)
    }

    fn apply_history(&mut self, redo: bool) -> bool {
        let Some(e) = self.undo.step(redo, &self.text, self.cursor, self.anchor) else {
            return false;
        };
        self.text = e.text;
        self.cursor = e.cursor.min(self.text.len());
        self.anchor = e.anchor.min(self.text.len());
        self.preedit = None;
        self.preferred_x = None;
        true
    }

    pub fn layout_lines(
        &self,
        m: &dyn TextMeasurer,
        max_w: f32,
        fs: f32,
        mono: bool,
    ) -> Vec<WrappedLine> {
        let display = self.display_text();
        let text = display.as_ref();
        let meas = |s: &str| m.measure_width(s, fs, mono, FontWeight::Regular);
        if !self.multiline {
            return vec![WrappedLine {
                visible: 0..text.len(),
                range: 0..text.len(),
                width: meas(text),
            }];
        }
        wrap_text_ranges(m, text, max_w, fs, mono, FontWeight::Regular)
            .into_iter()
            .map(|r| WrappedLine {
                width: meas(text.get(r.visible.clone()).unwrap_or("")),
                visible: r.visible,
                range: r.full,
            })
            .collect()
    }

    pub fn caret_pos_in_lines(
        &self,
        display: &str,
        off: usize,
        lines: &[WrappedLine],
        m: &dyn TextMeasurer,
        fs: f32,
        mono: bool,
    ) -> (usize, f32) {
        let idx = line_index_for_offset(lines, off);
        let Some(l) = lines.get(idx) else {
            return (0, 0.0);
        };
        let c = clamp_char(display, off.clamp(l.range.start, l.range.end));
        let prefix = display.get(l.range.start..c).unwrap_or("");
        (idx, m.measure_width(prefix, fs, mono, FontWeight::Regular))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn click(
        &mut self,
        x: f32,
        y: f32,
        clicks: u8,
        shift: bool,
        lh: f32,
        lines: &[WrappedLine],
        m: &dyn TextMeasurer,
        fs: f32,
        mono: bool,
    ) {
        let off = {
            let display = self.display_text();
            self.hit_test_point(&display, lines, x, y, lh, m, fs, mono)
        };
        if clicks >= 3 {
            self.anchor = self
                .text
                .get(..off)
                .and_then(|s| s.rfind('\n'))
                .map_or(0, |i| i + 1);
            self.cursor = self
                .text
                .get(off..)
                .and_then(|s| s.find('\n'))
                .map_or(self.text.len(), |i| off + i);
        } else if clicks == 2 {
            (self.anchor, self.cursor) = word_bounds_at(&self.text, off);
        } else {
            self.set_cursor(off, shift);
            return;
        }
        self.preferred_x = None;
        self.undo.break_coalesce();
    }

    #[allow(clippy::too_many_arguments)]
    pub fn drag_to(
        &mut self,
        x: f32,
        y: f32,
        lh: f32,
        lines: &[WrappedLine],
        m: &dyn TextMeasurer,
        fs: f32,
        mono: bool,
    ) {
        let off = {
            let display = self.display_text();
            self.hit_test_point(&display, lines, x, y, lh, m, fs, mono)
        };
        self.set_cursor(off, true);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hit_test_point(
        &self,
        display: &str,
        lines: &[WrappedLine],
        x: f32,
        y: f32,
        lh: f32,
        m: &dyn TextMeasurer,
        fs: f32,
        mono: bool,
    ) -> usize {
        if lines.is_empty() {
            return 0;
        }
        let row = if self.multiline {
            (((y + self.scroll_y).max(0.0)) / lh.max(1.0)).floor() as usize
        } else {
            0
        };
        hit_test_line(
            display,
            lines.get(row.min(lines.len().saturating_sub(1))),
            (x + self.scroll_x).max(0.0),
            m,
            fs,
            mono,
        )
    }

    pub fn ensure_caret_visible(&mut self, cx: f32, line: usize, lh: f32, vw: f32, vh: f32) {
        if self.multiline {
            self.scroll_x = 0.0;
            let (top, bot) = (line as f32 * lh, (line + 1) as f32 * lh);
            if top < self.scroll_y {
                self.scroll_y = top;
            } else if bot > self.scroll_y + vh {
                self.scroll_y = (bot - vh).max(0.0);
            }
        } else {
            self.scroll_y = 0.0;
            if cx < self.scroll_x {
                self.scroll_x = (cx - 6.0).max(0.0);
            } else if cx + 2.0 > self.scroll_x + vw {
                self.scroll_x = (cx + 6.0 - vw).max(0.0);
            }
        }
    }

    pub fn scroll_by(&mut self, dy: f32, ch: f32, vh: f32) -> bool {
        let max_s = (ch - vh).max(0.0);
        if !self.multiline || max_s <= 0.5 {
            return false;
        }
        let next = (self.scroll_y + dy).clamp(0.0, max_s);
        let moved = (next - self.scroll_y).abs() > 0.1;
        self.scroll_y = next;
        moved
    }

    fn set_cursor(&mut self, off: usize, extend: bool) {
        self.cursor = clamp_char(&self.text, off.min(self.text.len()));
        if !extend {
            self.anchor = self.cursor;
        }
        self.preferred_x = None;
        self.undo.break_coalesce();
    }

    fn normalize_input(&self, raw: &str) -> String {
        if self.multiline {
            raw.replace("\r\n", "\n").replace('\r', "\n")
        } else {
            raw.chars().filter(|&c| c != '\n' && c != '\r').collect()
        }
    }

    fn truncate_to_max(&self, s: String, existing: usize) -> String {
        let Some(lim) = self.max_chars else {
            return s;
        };
        s.chars().take(lim.saturating_sub(existing)).collect()
    }
}

fn clamp_char(s: &str, mut off: usize) -> usize {
    off = off.min(s.len());
    while off > 0 && !s.is_char_boundary(off) {
        off -= 1;
    }
    off
}

fn prev_grapheme(s: &str, off: usize) -> usize {
    s.get(..clamp_char(s, off))
        .unwrap_or("")
        .grapheme_indices(true)
        .next_back()
        .map_or(0, |(i, _)| i)
}

fn next_grapheme(s: &str, off: usize) -> usize {
    let o = clamp_char(s, off);
    s.get(o..)
        .unwrap_or("")
        .grapheme_indices(true)
        .next()
        .map_or(s.len(), |(_, g)| o + g.len())
}

fn prev_word(s: &str, off: usize) -> usize {
    s.get(..clamp_char(s, off))
        .unwrap_or("")
        .split_word_bound_indices()
        .rev()
        .find(|(_, seg)| !seg.chars().all(char::is_whitespace))
        .map_or(0, |(i, _)| i)
}

fn next_word(s: &str, off: usize) -> usize {
    let o = clamp_char(s, off);
    s.get(o..)
        .unwrap_or("")
        .split_word_bound_indices()
        .find(|(_, seg)| !seg.chars().all(char::is_whitespace))
        .map_or(s.len(), |(i, seg)| o + i + seg.len())
}

fn word_bounds_at(s: &str, off: usize) -> (usize, usize) {
    let o = clamp_char(s, off);
    s.split_word_bound_indices()
        .find(|(i, seg)| o >= *i && o < *i + seg.len())
        .or_else(|| s.split_word_bound_indices().next_back())
        .map_or((0, 0), |(i, seg)| (i, i + seg.len()))
}

fn line_index_for_offset(lines: &[WrappedLine], off: usize) -> usize {
    for (i, l) in lines.iter().enumerate() {
        if off >= l.range.start && off <= l.range.end {
            if off == l.range.end && lines.get(i + 1).is_some_and(|n| n.range.start == off) {
                return i + 1;
            }
            return i;
        }
    }
    lines.len().saturating_sub(1)
}

fn hit_test_line(
    display: &str,
    line: Option<&WrappedLine>,
    tx: f32,
    m: &dyn TextMeasurer,
    fs: f32,
    mono: bool,
) -> usize {
    let Some(l) = line else {
        return 0;
    };
    let slice = display.get(l.range.start..l.range.end).unwrap_or("");
    let (mut best, mut prev_w) = (l.range.start, 0.0f32);
    for (rel, g) in slice.grapheme_indices(true) {
        let er = rel + g.len();
        let w = m.measure_width(slice.get(..er).unwrap_or(""), fs, mono, FontWeight::Regular);
        if tx < (prev_w + w) * 0.5 {
            return l.range.start + rel;
        }
        best = l.range.start + er;
        prev_w = w;
    }
    best
}

#[cfg(test)]
mod tests {
    use vf_gpui::scene::FontWeight;
    use vf_gpui::text::TextMeasurer;

    use super::TextEditState;

    struct FixedMeasurer(f32);

    impl TextMeasurer for FixedMeasurer {
        fn measure_width(
            &self,
            text: &str,
            _size_px: f32,
            _mono: bool,
            _weight: FontWeight,
        ) -> f32 {
            text.chars().count() as f32 * self.0
        }
    }

    #[test]
    fn grapheme_clusters_never_split_emoji_zwj_or_combining_marks() {
        let mut ed = TextEditState::new(true, None);
        let family = "👨\u{200d}👩\u{200d}👧\u{200d}👦";
        let accent = "e\u{0301}";
        ed.insert_text(&format!("a{family}{accent}b"));
        ed.move_horiz(false, false, false);
        assert_eq!(ed.text.get(ed.cursor..), Some("b"));
        ed.move_horiz(false, false, false);
        assert_eq!(ed.text.get(ed.cursor..), Some(&format!("{accent}b")[..]));
        ed.move_horiz(false, false, false);
        assert_eq!(
            ed.text.get(ed.cursor..),
            Some(&format!("{family}{accent}b")[..])
        );
        assert!(ed.delete_forward());
        assert_eq!(ed.text, format!("a{accent}b"));
        ed.move_horiz(true, false, false);
        assert!(ed.delete_backward());
        assert_eq!(ed.text, "ab");
    }

    #[test]
    fn word_navigation_and_word_delete_honor_unicode_boundaries() {
        let mut ed = TextEditState::new(false, None);
        ed.insert_text("hello world foo");
        ed.move_horiz(false, false, true);
        assert_eq!(ed.text.get(ed.cursor..), Some("foo"));
        assert!(ed.delete_word_backward());
        assert_eq!(ed.text, "hello foo");
        ed.move_horiz(true, false, true);
        assert_eq!(ed.cursor, ed.text.len());
    }

    #[test]
    fn multiline_soft_wrap_and_vertical_cursor_movement() {
        let m = FixedMeasurer(10.0);
        let mut ed = TextEditState::new(true, None);
        ed.insert_text("hello world rust");
        let lines = ed.layout_lines(&m, 65.0, 14.0, false);
        assert_eq!(lines.len(), 3);
        let r0 = lines.first().map(|l| l.range.clone()).unwrap_or(0..0);
        let r1 = lines.get(1).map(|l| l.range.clone()).unwrap_or(0..0);
        let r2 = lines.get(2).map(|l| l.range.clone()).unwrap_or(0..0);
        assert_eq!(ed.text.get(r0), Some("hello "));
        assert_eq!(ed.text.get(r1), Some("world "));
        assert_eq!(ed.text.get(r2), Some("rust"));

        ed.move_doc(false, false);
        ed.move_horiz(true, false, false);
        ed.move_horiz(true, false, false);
        ed.move_vertical(true, false, &lines, &m, 14.0, false);
        assert_eq!(ed.cursor, 8);
        ed.move_vertical(true, false, &lines, &m, 14.0, false);
        assert_eq!(ed.cursor, 14);
        ed.move_vertical(false, false, &lines, &m, 14.0, false);
        assert_eq!(ed.cursor, 8);

        ed.move_line(false, false, &lines);
        assert_eq!(ed.cursor, 6);
        assert_eq!(ed.visual_line_index(&lines), 1);
        ed.move_line(true, false, &lines);
        assert_eq!(ed.cursor, 11);
        assert_eq!(ed.visual_line_index(&lines), 1);
    }

    #[test]
    fn undo_stack_coalesces_words_and_enforces_128_step_cap() {
        let mut ed = TextEditState::new(true, None);
        for ch in ["a", "b", "c"] {
            ed.insert_text(ch);
        }
        assert!(ed.undo());
        assert_eq!(ed.text, "");
        assert!(ed.redo());
        assert_eq!(ed.text, "abc");
        let mut capped = TextEditState::new(false, None);
        for i in 0..140u32 {
            capped.insert_text(&format!("w{i} "));
        }
        let mut steps = 0usize;
        while capped.undo() {
            steps += 1;
        }
        assert_eq!(steps, 128);
    }

    #[test]
    fn selection_replace_and_max_chars_truncation() {
        let mut ed = TextEditState::new(false, Some(5));
        ed.insert_text("abcdefg");
        assert_eq!(ed.text, "abcde");
        ed.select_all();
        ed.insert_text("123456");
        assert_eq!(ed.text, "12345");
        assert!(!ed.delete_to_line_end());
        ed.move_doc(false, false);
        ed.move_horiz(true, false, false);
        assert!(ed.delete_to_line_end());
        assert_eq!(ed.text, "1");
    }

    #[test]
    fn session_reset_clears_undo_and_same_session_external_update_preserves_undo() {
        let mut ed = TextEditState::new(true, None);
        ed.insert_text("draft one");
        ed.scroll_y = 42.0;
        ed.set_text_external_with_undo("recalled");
        assert_eq!(ed.text, "recalled");
        assert!(ed.undo());
        assert_eq!(ed.text, "draft one");

        ed.reset_for_session("other session");
        assert_eq!(ed.text, "other session");
        assert_eq!(ed.scroll_y, 0.0);
        assert!(!ed.undo());
    }

    #[test]
    fn multiline_layout_matches_gpui_wrap_text_lines_across_cjk_and_mixed_cases() {
        let m = FixedMeasurer(10.0);
        let cases = [
            ("中文长句测试，包含标点符号。还有「引号」和（括号）！", 60.0),
            ("甲乙，丙丁。戊己？庚辛！", 30.0),
            ("supercalifragilisticexpialidociouswithoutspaces", 50.0),
            ("hello world   \nnext line   ", 65.0),
            (
                "使用Qwen3.8模型处理HTTP2请求，并验证test_v1-beta.2结果。",
                80.0,
            ),
        ];
        for (sample, max_w) in cases {
            let mut ed = TextEditState::new(true, None);
            ed.insert_text(sample);
            let lines = ed.layout_lines(&m, max_w, 14.0, false);
            let expected =
                vf_gpui::text::wrap_text_lines(&m, sample, max_w, 14.0, false, FontWeight::Regular);
            assert_eq!(
                lines.len(),
                expected.len(),
                "line count mismatch for {sample:?}"
            );
            let visible: Vec<&str> = lines
                .iter()
                .map(|l| ed.text.get(l.visible.clone()).unwrap_or(""))
                .collect();
            assert_eq!(visible, expected, "visible lines mismatch for {sample:?}");
        }
    }

    #[test]
    fn click_and_drag_use_display_text_utf8_boundaries() {
        let m = FixedMeasurer(10.0);
        let mut ed = TextEditState::new(true, None);
        ed.insert_text("你好世界");
        let lines = ed.layout_lines(&m, 200.0, 14.0, false);
        ed.click(20.0, 4.0, 1, false, 20.0, &lines, &m, 14.0, false);
        assert_eq!(ed.text.get(..ed.cursor), Some("你好"));
        ed.drag_to(30.0, 4.0, 20.0, &lines, &m, 14.0, false);
        assert_eq!(ed.selection_range(), (6, 9));
        assert_eq!(ed.text.get(6..9), Some("世"));
    }
}
