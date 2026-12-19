use std::collections::BTreeMap;
use std::ops::Range;

use crate::scene::FontWeight;
use crate::theme::Color;

/// Type scale step. Sizes and line heights are given at the default `text-base` of 13 px and
/// scale with it, so a larger base or font scale grows every step in proportion.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TypeStep {
    /// 11/16, capsules, badges and timestamps.
    Xs,
    /// 12/16, meta lines, sidebars and tool card details.
    Sm,
    /// 13/18, interface labels, buttons and inputs.
    Base,
    /// 14/22, transcript prose.
    Body,
    /// 15/22, titles.
    Lg,
    /// 18/26, empty state titles.
    Xl,
    /// 12.5/19 monospaced, code, paths, commands and hashes.
    Code,
}

/// Pixel size and line height for a type scale step.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TypeMetrics {
    pub size: f32,
    pub line_height: f32,
    pub mono: bool,
}

/// Cap height of the interface fonts as a share of the font size. The host centers a single line
/// on the measured cap height, and rich text lines use this ratio to sit on the same baseline.
pub const CAP_HEIGHT_RATIO: f32 = 0.71;

/// `text-base` the type scale is written for.
const DEFAULT_TEXT_BASE: f32 = 13.0;

/// Computes font size and line height for `step` from `text_base`, which the theme store has
/// already clamped and multiplied by the font scale.
pub fn type_metrics(text_base: f32, step: TypeStep) -> TypeMetrics {
    let scale = if text_base.is_finite() && text_base > 0.0 {
        text_base / DEFAULT_TEXT_BASE
    } else {
        1.0
    };
    let step_metrics = |size: f32, line: f32, mono: bool| TypeMetrics {
        size: size * scale,
        line_height: (line * scale).round(),
        mono,
    };
    match step {
        TypeStep::Xs => step_metrics(11.0, 16.0, false),
        TypeStep::Sm => step_metrics(12.0, 16.0, false),
        TypeStep::Base => step_metrics(13.0, 18.0, false),
        TypeStep::Body => step_metrics(14.0, 22.0, false),
        TypeStep::Lg => step_metrics(15.0, 22.0, false),
        TypeStep::Xl => step_metrics(18.0, 26.0, false),
        TypeStep::Code => step_metrics(12.5, 19.0, true),
    }
}

/// Trait implemented by host deterministic estimators and browser canvas text measurement caches.
pub trait TextMeasurer {
    /// Changes when a measurement can return a different width.
    fn measurement_revision(&self) -> u64 {
        0
    }

    fn measure_width(&self, text: &str, size_px: f32, mono: bool, weight: FontWeight) -> f32;

    fn wrap_lines(
        &self,
        text: &str,
        max_width: f32,
        size_px: f32,
        mono: bool,
        weight: FontWeight,
    ) -> Vec<String> {
        wrap_text_lines(self, text, max_width, size_px, mono, weight)
    }
}

const MAX_CACHED_WIDTHS: usize = 2048;
/// Stand in for every CJK, kana, Hangul and fullwidth character missing from a face table.
const WIDE_SAMPLE: char = '\u{4E2D}';
/// Stand in for every emoji missing from a face table.
const EMOJI_SAMPLE: char = '\u{1F600}';

/// Advance widths of one font family and weight at `size_px`.
#[derive(Clone, Debug, PartialEq)]
struct FaceTable {
    size_px: f32,
    advances: BTreeMap<char, f32>,
}

/// Invalid text measurements.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MeasurementError {
    LengthMismatch { chars: usize, advances: usize },
    InvalidSize,
    InvalidAdvance(char),
    InvalidWidth(String),
    UnsupportedWeight(u16),
}

impl std::fmt::Display for MeasurementError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::LengthMismatch { chars, advances } => {
                write!(f, "{chars} characters but {advances} advances")
            }
            Self::InvalidSize => write!(f, "size_px must be a positive number"),
            Self::InvalidAdvance(ch) => write!(f, "advance of {ch:?} must be a nonnegative number"),
            Self::InvalidWidth(text) => write!(f, "width of {text:?} must be a nonnegative number"),
            Self::UnsupportedWeight(weight) => write!(f, "unsupported font weight {weight}"),
        }
    }
}

fn css_weight(weight: u16) -> Result<FontWeight, MeasurementError> {
    match weight {
        400 => Ok(FontWeight::Regular),
        500 => Ok(FontWeight::Medium),
        600 => Ok(FontWeight::Semibold),
        _ => Err(MeasurementError::UnsupportedWeight(weight)),
    }
}

impl FaceTable {
    fn new(size_px: f32, chars: &str, advances: &[f32]) -> Result<Self, MeasurementError> {
        let count = chars.chars().count();
        if count != advances.len() {
            return Err(MeasurementError::LengthMismatch {
                chars: count,
                advances: advances.len(),
            });
        }
        if !size_px.is_finite() || size_px <= 0.0 {
            return Err(MeasurementError::InvalidSize);
        }
        let mut table = BTreeMap::new();
        for (ch, advance) in chars.chars().zip(advances.iter().copied()) {
            if !advance.is_finite() || advance < 0.0 {
                return Err(MeasurementError::InvalidAdvance(ch));
            }
            table.insert(ch, advance);
        }
        Ok(Self {
            size_px,
            advances: table,
        })
    }
}

/// Measures text using cached string widths, per-character face advances, then a deterministic
/// estimate.
#[derive(Clone, Default)]
pub struct CachedTextMeasurer {
    exact_widths: BTreeMap<(String, u32, bool, u16), f32>,
    faces: BTreeMap<(bool, u16, u32), FaceTable>,
    measurement_revision: u64,
    backend: Option<std::rc::Rc<dyn TextMeasurer>>,
}

impl std::fmt::Debug for CachedTextMeasurer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CachedTextMeasurer")
            .field("exact_widths", &self.exact_widths)
            .field("faces", &self.faces)
            .field("measurement_revision", &self.measurement_revision)
            .finish()
    }
}

/// Cache key of a font size, in hundredths of a CSS pixel.
fn size_key(size_px: f32) -> u32 {
    (size_px * 100.0).round().clamp(1.0, 100_000.0) as u32
}

impl CachedTextMeasurer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_backend(&mut self, backend: std::rc::Rc<dyn TextMeasurer>) {
        self.backend = Some(backend);
        self.exact_widths.clear();
        self.measurement_revision = self.measurement_revision.wrapping_add(1);
    }

    pub fn len(&self) -> usize {
        self.exact_widths.len()
    }

    pub fn is_empty(&self) -> bool {
        self.exact_widths.is_empty()
    }

    pub fn insert_width(
        &mut self,
        text: impl Into<String>,
        size_px: f32,
        mono: bool,
        weight: FontWeight,
        width: f32,
    ) {
        if !width.is_finite() || width < 0.0 {
            return;
        }
        let key = (text.into(), size_key(size_px), mono, weight as u16);
        let previous = self
            .exact_widths
            .get(&key)
            .copied()
            .unwrap_or_else(|| {
                estimate_width(&key.0, size_px, mono, self.face_for(mono, weight, size_px))
            });
        let mut changed = previous != width;
        if !self.exact_widths.contains_key(&key)
            && self.exact_widths.len() >= MAX_CACHED_WIDTHS
            && let Some(oldest) = self.exact_widths.keys().next().cloned()
            && let Some(old_width) = self.exact_widths.remove(&oldest)
        {
            let (text, size, mono, weight) = oldest;
            let size_f = size as f32 / 100.0;
            let face = css_weight(weight)
                .ok()
                .and_then(|weight| self.face_for(mono, weight, size_f));
            changed |= old_width != estimate_width(&text, size_f, mono, face);
        }
        self.exact_widths.insert(key, width);
        self.measurement_revision += u64::from(changed);
    }

    /// Replaces the advance table of one face. `advances` follows `chars` by code point.
    /// Exact widths cached for that face are dropped, since the font they came from changed.
    pub fn insert_face(
        &mut self,
        mono: bool,
        weight: FontWeight,
        size_px: f32,
        chars: &str,
        advances: &[f32],
    ) -> Result<(), MeasurementError> {
        let table = FaceTable::new(size_px, chars, advances)?;
        let sk = size_key(table.size_px);
        let key = (mono, weight as u16, sk);
        let previous = self.face_for(mono, weight, table.size_px);
        let face_changed = previous != Some(&table)
            && table
                .advances
                .keys()
                .chain(previous.into_iter().flat_map(|face| face.advances.keys()))
                .chain([&'\u{200d}'])
                .any(|&ch| {
                    advance(ch, table.size_px, mono, previous)
                        != advance(ch, table.size_px, mono, Some(&table))
                });
        let mut changed = face_changed;
        self.exact_widths
            .retain(|(text, size, key_mono, key_weight), width| {
                let retain = (*key_mono, *key_weight) != (mono, weight as u16);
                if !retain {
                    changed |=
                        *width != estimate_width(text, *size as f32 / 100.0, mono, Some(&table));
                }
                retain
            });
        self.faces.insert(key, table);
        self.measurement_revision += u64::from(changed);
        Ok(())
    }

    fn face_for(&self, mono: bool, weight: FontWeight, size_px: f32) -> Option<&FaceTable> {
        let sk = size_key(size_px);
        if let Some(exact) = self.faces.get(&(mono, weight as u16, sk)) {
            return Some(exact);
        }
        let find_closest = |w: u16| {
            self.faces
                .iter()
                .filter(|&(&(m, fw, _), _)| m == mono && fw == w)
                .min_by_key(|&(&(_, _, k), _)| k.abs_diff(sk))
                .map(|(_, tbl)| tbl)
        };
        find_closest(weight as u16).or_else(|| find_closest(FontWeight::Regular as u16))
    }
}

/// Code points that join or modify the previous character and take no advance of their own.
fn is_zero_width(ch: char) -> bool {
    matches!(ch, '\u{200D}' | '\u{FE00}'..='\u{FE0F}' | '\u{20E3}' | '\u{1F3FB}'..='\u{1F3FF}')
}

fn is_wide(ch: char) -> bool {
    matches!(ch,
        '\u{1100}'..='\u{115F}'
        | '\u{2E80}'..='\u{A4CF}'
        | '\u{AC00}'..='\u{D7A3}'
        | '\u{F900}'..='\u{FAFF}'
        | '\u{FE30}'..='\u{FE4F}'
        | '\u{FF00}'..='\u{FF60}'
        | '\u{FFE0}'..='\u{FFE6}'
        | '\u{20000}'..='\u{3FFFD}')
}

fn is_emoji(ch: char) -> bool {
    matches!(ch, '\u{2600}'..='\u{27BF}' | '\u{1F000}'..='\u{1FAFF}')
}

/// Width of one character as a fraction of the font size, for text no table covers.
fn estimated_em(ch: char, mono: bool) -> f32 {
    if mono {
        0.60
    } else if ch.is_ascii() {
        match ch {
            'i' | 'l' | '!' | '.' | ',' | ':' | ';' | '\'' | '|' => 0.30,
            'm' | 'w' | 'M' | 'W' => 0.78,
            ' ' => 0.28,
            _ if ch.is_ascii_uppercase() => 0.64,
            _ => 0.54,
        }
    } else {
        0.95
    }
}

fn advance(ch: char, size_px: f32, mono: bool, face: Option<&FaceTable>) -> f32 {
    let Some(face) = face else {
        return size_px * estimated_em(ch, mono);
    };
    if is_zero_width(ch) {
        return 0.0;
    }
    let scale = size_px / face.size_px;
    let sample = |ch: char| face.advances.get(&ch).map(|advance| advance * scale);
    sample(ch)
        .or_else(|| is_wide(ch).then(|| sample(WIDE_SAMPLE)).flatten())
        .or_else(|| is_emoji(ch).then(|| sample(EMOJI_SAMPLE)).flatten())
        .unwrap_or_else(|| size_px * estimated_em(ch, mono))
}

fn estimate_width(text: &str, size_px: f32, mono: bool, face: Option<&FaceTable>) -> f32 {
    text.chars()
        .map(|ch| advance(ch, size_px, mono, face))
        .sum()
}

impl TextMeasurer for CachedTextMeasurer {
    fn measurement_revision(&self) -> u64 {
        let backend_rev = self
            .backend
            .as_ref()
            .map_or(0, |backend| backend.measurement_revision());
        self.measurement_revision.wrapping_add(backend_rev)
    }

    fn measure_width(&self, text: &str, size_px: f32, mono: bool, weight: FontWeight) -> f32 {
        if !self.exact_widths.is_empty()
            && let Some(width) = self
                .exact_widths
                .get(&(text.to_owned(), size_key(size_px), mono, weight as u16))
                .copied()
        {
            return width;
        }
        if let Some(backend) = &self.backend {
            let width = backend.measure_width(text, size_px, mono, weight);
            if width.is_finite() && width >= 0.0 {
                return width;
            }
        }
        estimate_width(text, size_px, mono, self.face_for(mono, weight, size_px))
    }
}

/// One styled span of a paragraph. Resolve foreground and background colors from the theme.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TextRun<'a> {
    pub text: &'a str,
    pub metrics: TypeMetrics,
    pub weight: FontWeight,
    pub color: Color,
    pub background: Option<Color>,
}

pub(crate) const INLINE_CODE_PADDING: f32 = 2.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeasuredTextRun<'a> {
    pub run: TextRun<'a>,
    /// Advance including the inset on each side of a background.
    pub width: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TextRunLine<'a> {
    pub runs: Vec<MeasuredTextRun<'a>>,
    pub height: f32,
    /// Baseline offset from the top of the line box.
    pub baseline: f32,
    /// Byte range in the concatenation of the original runs.
    pub source: Range<usize>,
}

/// Wraps a paragraph without breaking at style boundaries that fall inside a word.
pub fn wrap_text_runs<'a, M: TextMeasurer + ?Sized>(
    measurer: &M,
    runs: &[TextRun<'a>],
    max_width: f32,
) -> Vec<TextRunLine<'a>> {
    let mut text = String::new();
    let mut spans = Vec::new();
    for run in runs.iter().filter(|run| !run.text.is_empty()) {
        let start = text.len();
        text.push_str(run.text);
        spans.push((start..text.len(), *run));
    }
    let fragments = |range: Range<usize>| {
        let first = spans.partition_point(|(span, _)| span.end <= range.start);
        spans
            .iter()
            .skip(first)
            .take_while(move |(span, _)| span.start < range.end)
            .map(move |(span, run)| {
                let start = range.start.max(span.start) - span.start;
                let end = range.end.min(span.end) - span.start;
                let text = slice_text(run.text, start..end);
                let width =
                    measurer.measure_width(text, run.metrics.size, run.metrics.mono, run.weight);
                let inset = if run.background.is_some() {
                    INLINE_CODE_PADDING
                } else {
                    0.0
                };
                MeasuredTextRun {
                    run: TextRun { text, ..*run },
                    width: width + 2.0 * inset,
                }
            })
    };
    let min_width = runs.iter().map(|run| run.metrics.size).fold(12.0, f32::max);
    let measure = |range| fragments(range).map(|run| run.width).sum::<f32>();
    wrap_ranges(&text, max_width.max(min_width), measure)
        .into_iter()
        .map(|range| {
            let runs_on_line: Vec<_> = fragments(range.clone())
                .filter(|span| !span.run.text.is_empty())
                .collect();
            let line_metrics = |metrics: TypeMetrics| {
                let baseline = (metrics.line_height + metrics.size * CAP_HEIGHT_RATIO) * 0.5;
                (baseline, metrics.line_height - baseline)
            };
            let (baseline, below) = runs_on_line
                .iter()
                .map(|span| line_metrics(span.run.metrics))
                .reduce(|(a, b), (c, d)| (a.max(c), b.max(d)))
                .or_else(|| runs.first().map(|run| line_metrics(run.metrics)))
                .unwrap_or_default();
            TextRunLine {
                runs: runs_on_line,
                height: baseline + below,
                baseline,
                source: range,
            }
        })
        .collect()
}

/// Byte ranges of one wrapped line in the source string.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WrappedLineRange {
    /// Painted slice with trailing soft-break spaces trimmed.
    pub visible: Range<usize>,
    /// Full logical slice up to the next line start, excluding any line break.
    pub full: Range<usize>,
}

/// Wraps `text` into byte ranges fitting `max_width` using `measurer` at `weight`.
pub fn wrap_text_ranges<M: TextMeasurer + ?Sized>(
    measurer: &M,
    text: &str,
    max_width: f32,
    size_px: f32,
    mono: bool,
    weight: FontWeight,
) -> Vec<WrappedLineRange> {
    let ranges = wrap_ranges(text, max_width.max(size_px.max(12.0)), |range| {
        measurer.measure_width(slice_text(text, range), size_px, mono, weight)
    });
    let bytes = text.as_bytes();
    ranges
        .iter()
        .enumerate()
        .map(|(i, vis)| {
            let next_start = ranges.get(i + 1).map_or(text.len(), |r| r.start);
            let full_end = if next_start > vis.end && bytes[next_start - 1] == b'\n' {
                next_start - 1
            } else {
                next_start
            };
            WrappedLineRange {
                visible: vis.clone(),
                full: vis.start..full_end,
            }
        })
        .collect()
}

/// Wraps `text` into lines fitting `max_width` using `measurer` at `weight`.
pub fn wrap_text_lines<M: TextMeasurer + ?Sized>(
    measurer: &M,
    text: &str,
    max_width: f32,
    size_px: f32,
    mono: bool,
    weight: FontWeight,
) -> Vec<String> {
    wrap_text_lines_with_breaks(measurer, text, max_width, size_px, mono, weight)
        .map(|(line, _)| line.to_owned())
        .collect()
}

/// Wraps plain text and returns each painted line with the original whitespace after it.
pub fn wrap_text_lines_with_breaks<'a, M: TextMeasurer + ?Sized>(
    measurer: &M,
    text: &'a str,
    max_width: f32,
    size_px: f32,
    mono: bool,
    weight: FontWeight,
) -> impl Iterator<Item = (&'a str, &'a str)> {
    let mut ranges = wrap_ranges(text, max_width.max(size_px.max(12.0)), |range| {
        measurer.measure_width(slice_text(text, range), size_px, mono, weight)
    })
    .into_iter()
    .peekable();
    std::iter::from_fn(move || {
        let range = ranges.next()?;
        let end = range.end;
        let next = ranges.peek().map_or(text.len(), |r| r.start);
        Some((slice_text(text, range), slice_text(text, end..next)))
    })
}

fn slice_text(text: &str, range: Range<usize>) -> &str {
    text.get(range)
        .unwrap_or_else(|| unreachable!("line breaks use character boundaries"))
}

const NO_LINE_START: &str = "，。、；：？！）」』》】”’…—";
const NO_LINE_END: &str = "（「『《【“‘";

fn wrap_cjk(
    raw: &str,
    offset: usize,
    limit: f32,
    measure: &impl Fn(Range<usize>) -> f32,
    lines: &mut Vec<Range<usize>>,
) {
    let mut start = 0;
    let mut last_break = 0;
    let mut previous = '\0';
    let mut ascii_end = 0;
    let mut split_word = false;
    for (i, ch) in raw.char_indices().chain([(raw.len(), '\0')]) {
        // Check the visible neighbors of a break even when spaces separate them.
        if ch == ' ' {
            continue;
        }
        let inside_word = i < ascii_end;
        if ch.is_ascii_graphic() && !inside_word {
            ascii_end = i + raw[i..].bytes().take_while(u8::is_ascii_graphic).count();
            split_word = measure(offset + i..offset + ascii_end) > limit;
        }
        if i < raw.len()
            && (inside_word && !split_word || NO_LINE_START.contains(ch) || NO_LINE_END.contains(previous))
        {
            previous = ch;
            continue;
        }
        let end = start + raw[start..i].trim_end().len();
        if last_break > start && measure(offset + start..offset + end) > limit {
            let end = start + raw[start..last_break].trim_end().len();
            lines.push(offset + start..offset + end);
            start = last_break;
        }
        last_break = i;
        previous = ch;
    }
    lines.push(offset + start..offset + start + raw[start..].trim_end().len());
}

// The ranges keep the original whitespace rules for plain text and let the caller
// use the same word and character breaks with styled spans.
fn wrap_ranges(text: &str, limit: f32, measure: impl Fn(Range<usize>) -> f32) -> Vec<Range<usize>> {
    let trimmed = |start, end| {
        let slice = slice_text(text, start..end);
        start..start + slice.trim_end().len()
    };
    let mut lines = Vec::new();
    let mut line_start = 0;
    for raw in text.split('\n') {
        let line_end = line_start + raw.len();
        let mut start = line_start;
        let mut token_start = line_start;
        line_start = line_end + 1;
        if raw.is_empty() || measure(start..line_end) <= limit {
            lines.push(start..line_end);
            continue;
        }
        if raw.chars().any(is_wide) {
            wrap_cjk(raw, start, limit, &measure, &mut lines);
            continue;
        }
        for token in raw.split_inclusive(' ') {
            let token_end = token_start + token.len();
            let next_start = token_start;
            token_start = token_end;
            if measure(start..token_end) <= limit {
                continue;
            }
            // Tokens containing emoji can fill the rest of the line. Other words move whole
            // when they fit on the next line.
            let between_chars = token.chars().any(|ch| ch >= '\u{2E80}');
            if !between_chars {
                if start < next_start {
                    lines.push(trimmed(start, next_start));
                }
                start = next_start;
                if measure(start..token_end) <= limit {
                    continue;
                }
            }
            for (offset, ch) in token.char_indices() {
                let next = next_start + offset;
                if start < next && measure(start..next + ch.len_utf8()) > limit {
                    lines.push(start..next);
                    start = next;
                }
            }
        }
        if start < line_end {
            lines.push(trimmed(start, line_end));
        }
    }
    lines
}

/// Truncates a long file path or command in the middle while keeping both ends readable.
pub fn truncate_middle(text: &str, max_chars: usize) -> String {
    let total = text.chars().count();
    if total <= max_chars || max_chars < 5 {
        return text.to_owned();
    }
    let keep = max_chars - 3;
    let head = keep / 2;
    let tail = keep - head;
    let prefix: String = text.chars().take(head).collect();
    let suffix: String = text.chars().skip(total - tail).collect();
    format!("{prefix}...{suffix}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_wrap(text: &str, limit: usize) -> Vec<&str> {
        wrap_ranges(text, limit as f32, |r| text[r].chars().count() as f32)
            .into_iter()
            .map(|range| &text[range])
            .collect()
    }

    #[test]
    fn mixed_text_keeps_ascii_words_whole_when_they_fit() {
        for word in ["Qwen3.8", "HTTP2", "42", "test_v1-beta.2"] {
            let text = format!("使用{word}模型");
            assert_eq!(unit_wrap(&text, word.len()), ["使用", word, "模型"]);
        }
        assert_eq!(unit_wrap("使用Qwen3.8模型", 4), ["使用Qw", "en3.", "8模型"]);
    }

    #[test]
    fn mixed_text_keeps_punctuation_with_its_visible_neighbor() {
        for ch in "，。、；：？！）」』》】”’…—".chars() {
            let text = format!("甲乙{ch}丙");
            let pair = format!("乙{ch}");
            assert_eq!(unit_wrap(&text, 2), ["甲", &pair, "丙"]);
        }
        for ch in "（「『《【“‘".chars() {
            let text = format!("甲{ch}乙丙");
            let pair = format!("{ch}乙");
            assert_eq!(unit_wrap(&text, 2), ["甲", &pair, "丙"]);
        }
        assert_eq!(unit_wrap("甲乙 ，丙", 3), ["甲", "乙 ，", "丙"]);
        assert_eq!(unit_wrap("甲（ 乙丙", 3), ["甲", "（ 乙", "丙"]);
        assert_eq!(unit_wrap("甲（乙）。丙", 2), ["甲", "（乙）。", "丙"]);
        assert_eq!(unit_wrap("甲乙……丙", 3), ["甲", "乙……", "丙"]);
        assert_eq!(unit_wrap("甲乙——丙", 3), ["甲", "乙——", "丙"]);
    }

    #[test]
    fn english_wrapping_keeps_word_space_and_forced_break_behavior() {
        for (text, width, expected) in [
            ("one two", 4, &["one", "two"][..]),
            ("aa  bb \n\nxyz", 4, &["aa", "bb", "", "xyz"]),
            ("go abcdefg", 4, &["go", "abcd", "efg"]),
            ("abc ", 4, &["abc "]),
        ] {
            assert_eq!(unit_wrap(text, width), expected);
        }
    }

    #[test]
    fn type_scale_matches_design_steps() {
        let at = |base: f32, step| {
            let tm = type_metrics(base, step);
            (tm.size, tm.line_height, tm.mono)
        };
        assert_eq!(at(13.0, TypeStep::Xs), (11.0, 16.0, false));
        assert_eq!(at(13.0, TypeStep::Sm), (12.0, 16.0, false));
        assert_eq!(at(13.0, TypeStep::Base), (13.0, 18.0, false));
        assert_eq!(at(13.0, TypeStep::Body), (14.0, 22.0, false));
        assert_eq!(at(13.0, TypeStep::Lg), (15.0, 22.0, false));
        assert_eq!(at(13.0, TypeStep::Xl), (18.0, 26.0, false));
        assert_eq!(at(13.0, TypeStep::Code), (12.5, 19.0, true));
        // A 1.3 font scale passes the 16 px override cap and grows every step.
        let body = type_metrics(13.0 * 1.3, TypeStep::Body);
        assert!((body.size - 18.2).abs() < 1e-4);
        assert_eq!(body.line_height, 29.0);
    }

    #[test]
    fn wrap_and_middle_truncate_preserve_bounds() {
        let measurer = CachedTextMeasurer::new();
        let wrapped = wrap_text_lines(
            &measurer,
            "hello world this is a long line",
            70.0,
            13.0,
            false,
            FontWeight::Regular,
        );
        assert!(wrapped.len() >= 2);
        let truncated = truncate_middle("crates/vf-harness-proto/src/events.rs", 18);
        assert_eq!(truncated.chars().count(), 18);
        assert!(truncated.contains("..."));
    }

    #[test]
    fn rich_runs_wrap_preserving_style() -> Result<(), Box<dyn std::error::Error>> {
        use crate::scene::SceneBuilder;

        let mut measurer = CachedTextMeasurer::new();
        let regular = FontWeight::Regular;
        let bold = FontWeight::Semibold;
        let chars = " gonw.cmd中😀e";
        assert!(
            measurer
                .insert_face(false, regular, 10.0, chars, &[5.0; 12])
                .is_ok()
        );
        assert!(
            measurer
                .insert_face(false, bold, 10.0, chars, &[8.0; 12])
                .is_ok()
        );
        assert!(
            measurer
                .insert_face(true, regular, 10.0, chars, &[6.0; 12])
                .is_ok()
        );
        measurer.insert_width("now", 10.0, false, bold, 22.0);
        let metrics = TypeMetrics {
            size: 10.0,
            line_height: 16.0,
            mono: false,
        };
        let ink = Color::rgb(20, 40, 60);
        let syntax = Color::rgb(100, 80, 90);
        let well = Color::rgb(224, 224, 224);
        let plain = TextRun {
            text: "go ",
            metrics,
            weight: regular,
            color: ink,
            background: None,
        };
        let runs = [
            plain,
            TextRun {
                text: "now",
                weight: bold,
                ..plain
            },
            TextRun {
                text: ".cmd",
                metrics: TypeMetrics {
                    mono: true,
                    ..metrics
                },
                color: syntax,
                background: Some(well),
                ..plain
            },
            TextRun {
                text: "\n中😀",
                ..plain
            },
        ];
        let lines = wrap_text_runs(&measurer, &runs, 56.0);
        let [first, mixed, last] = lines.as_slice() else {
            panic!("expected three lines, got {lines:?}");
        };
        let [first] = first.runs.as_slice() else {
            panic!("expected one plain span");
        };
        assert_eq!(first.run.text, "go");
        let [strong, code] = mixed.runs.as_slice() else {
            panic!("expected the whole mixed word");
        };
        assert_eq!(
            (strong.run.text, strong.run.weight, strong.width),
            ("now", bold, 22.0)
        );
        assert_eq!(
            (code.run.text, code.run.color, code.width),
            (".cmd", syntax, 28.0)
        );
        assert_eq!(last.runs.first().map(|span| span.run.text), Some("中😀"));
        for line in &lines {
            assert_eq!(line.baseline, (16.0 + 10.0 * CAP_HEIGHT_RATIO) * 0.5);
            assert_eq!(line.height, 16.0);
        }

        let mut scene = SceneBuilder::new(80.0, 32.0, 2.0);
        scene.text_run_line(4.0, 2.0, mixed);
        let baseline = 2.0 + (16.0 + 10.0 * CAP_HEIGHT_RATIO) * 0.5;
        let commands = serde_json::to_value(scene.finish().commands)?;
        assert_eq!(
            commands,
            serde_json::json!([
                {"op":"text_run", "x":4.0, "baseline":baseline, "text":"now",
                 "color":ink.to_css(), "size":10.0, "mono":false, "weight":600, "background":null},
                {"op":"text_run", "x":28.0, "baseline":baseline, "text":".cmd",
                 "color":syntax.to_css(), "size":10.0, "mono":true, "weight":400,
                 "background":{"rect":{"x":26.0,"y":2.0,"w":28.0,"h":16.0}, "color":well.to_css()}},
            ])
        );
        for text in ["", "a  bc de ", "   \nwide😀字符", "longunbrokenword\n"] {
            let rich = wrap_text_runs(&measurer, &[TextRun { text, ..plain }], 19.0);
            let rich: Vec<String> = rich
                .iter()
                .map(|line| line.runs.iter().map(|span| span.run.text).collect())
                .collect();
            assert_eq!(
                rich,
                wrap_text_lines(&measurer, text, 19.0, metrics.size, false, FontWeight::Regular)
            );
        }
        // `VF_TEXT_RUN_SAMPLE_DIR` writes the light and dark frames for the browser `rich-text` scene.
        if let Some(directory) = std::env::var_os("VF_TEXT_RUN_SAMPLE_DIR") {
            write_text_run_samples(std::path::Path::new(&directory))?;
        }
        Ok(())
    }

    fn write_text_run_samples(
        directory: &std::path::Path,
    ) -> Result<(), Box<dyn std::error::Error>> {
        use crate::layout::Rect;
        use crate::scene::SceneBuilder;
        use crate::theme::{ThemeMode, ThemeTokenStore};

        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Face {
            mono: bool,
            weight: u16,
            size_px: f32,
            chars: String,
            advances: Vec<f32>,
        }

        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Width {
            text: String,
            size_px: f32,
            mono: bool,
            weight: u16,
            width: f32,
        }

        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct WidthsFile {
            #[serde(default)]
            faces: Vec<Face>,
            #[serde(default)]
            strings: Vec<Width>,
        }

        let theme = ThemeTokenStore::from_embedded();
        let mut measurer = CachedTextMeasurer::new();
        let measurements = std::fs::File::open(directory.join("widths.json"))?;
        let WidthsFile { faces, strings } = serde_json::from_reader(measurements)?;
        for face in faces {
            let weight = css_weight(face.weight).map_err(|error| error.to_string())?;
            measurer
                .insert_face(face.mono, weight, face.size_px, &face.chars, &face.advances)
                .map_err(|error| error.to_string())?;
        }
        for entry in strings {
            let weight = css_weight(entry.weight).map_err(|error| error.to_string())?;
            if !entry.width.is_finite() || entry.width < 0.0 {
                return Err(MeasurementError::InvalidWidth(entry.text).to_string().into());
            }
            measurer.insert_width(entry.text, entry.size_px, entry.mono, weight, entry.width);
        }
        let body = type_metrics(theme.geometry().text_base, TypeStep::Body);
        let code = type_metrics(theme.geometry().text_base, TypeStep::Code);
        for (name, mode) in [("light", ThemeMode::Light), ("dark", ThemeMode::Dark)] {
            let color = |token| theme.color(mode, token);
            let syntax = |role| theme.syntax_color(mode, role);
            let plain = TextRun {
                text: "The ",
                metrics: body,
                weight: FontWeight::Regular,
                color: color("ink"),
                background: None,
            };
            let prose = [
                plain,
                TextRun {
                    text: "storage index",
                    weight: FontWeight::Semibold,
                    ..plain
                },
                TextRun {
                    text: " is ready. Run ",
                    ..plain
                },
                TextRun {
                    text: "verify --all",
                    metrics: code,
                    background: Some(color("card")),
                    ..plain
                },
                TextRun {
                    text: " to check that the stored revision matches the snapshot.",
                    ..plain
                },
            ];
            let code_run = TextRun {
                text: "",
                metrics: code,
                ..plain
            };
            let example = [
                TextRun {
                    text: "let ",
                    color: syntax("keyword"),
                    ..code_run
                },
                TextRun {
                    text: "status",
                    color: syntax("property"),
                    ..code_run
                },
                TextRun {
                    text: " = ",
                    color: syntax("punctuation"),
                    ..code_run
                },
                TextRun {
                    text: "verify",
                    color: syntax("function"),
                    ..code_run
                },
                TextRun {
                    text: "(",
                    color: syntax("punctuation"),
                    ..code_run
                },
                TextRun {
                    text: "\"current\"",
                    color: syntax("string"),
                    ..code_run
                },
                TextRun {
                    text: ");",
                    color: syntax("punctuation"),
                    ..code_run
                },
            ];
            let mut scene = SceneBuilder::new(640.0, 240.0, 2.0);
            scene.fill_rect(Rect::new(0.0, 0.0, 640.0, 240.0), color("canvas"), 0.0);
            scene.fill_rect(Rect::new(32.0, 32.0, 576.0, 176.0), color("paper"), 16.0);
            let title = TextRun {
                text: "Verify the snapshot",
                metrics: type_metrics(theme.geometry().text_base, TypeStep::Lg),
                weight: FontWeight::Semibold,
                ..plain
            };
            let mut y = 54.0;
            for line in wrap_text_runs(&measurer, &[title], 520.0) {
                scene.text_run_line(56.0, y, &line);
                y += line.height;
            }
            y += 8.0;
            for line in wrap_text_runs(&measurer, &prose, 354.0) {
                scene.text_run_line(56.0, y, &line);
                y += line.height;
            }
            y += 10.0;
            scene.fill_rect(Rect::new(56.0, y, 528.0, 36.0), color("card"), 8.0);
            for line in wrap_text_runs(&measurer, &example, 504.0) {
                scene.text_run_line(68.0, y + 8.0, &line);
            }
            std::fs::write(
                directory.join(format!("rich-text-{name}.json")),
                serde_json::to_vec(&scene.finish())?,
            )?;
        }
        Ok(())
    }

    #[test]
    fn first_frame_width_table() {
        let mut measurer = CachedTextMeasurer::new();
        let estimate = measurer.measure_width("/tree", 13.0, false, FontWeight::Regular);
        // Before any browser data the deterministic estimate stays as it was.
        assert!((estimate - 13.0 * 0.54 * 5.0).abs() < 1e-4);

        let chars = "/ert\u{4E2D}\u{1F600}";
        let regular = [40.0, 60.0, 50.0, 30.0, 100.0, 120.0];
        assert!(
            measurer
                .insert_face(false, FontWeight::Regular, 100.0, chars, &regular)
                .is_ok()
        );
        // Advances scale with the size. A weight without its own table reads the regular one.
        let tree = 0.13 * (40.0 + 30.0 + 50.0 + 60.0 + 60.0);
        assert!((measurer.measure_width("/tree", 13.0, false, FontWeight::Regular) - tree).abs() < 1e-4);
        assert!(
            (measurer.measure_width("/tree", 13.0, false, FontWeight::Medium) - tree).abs()
                < 1e-4
        );
        let medium = [44.0, 64.0, 54.0, 34.0, 100.0, 120.0];
        assert!(
            measurer
                .insert_face(false, FontWeight::Medium, 100.0, chars, &medium)
                .is_ok()
        );
        let medium_tree = 0.13 * (44.0 + 34.0 + 54.0 + 64.0 + 64.0);
        assert!(
            (measurer.measure_width("/tree", 13.0, false, FontWeight::Medium) - medium_tree)
                .abs()
                < 1e-4
        );
        // CJK and emoji outside the table take their sample width. Joiners and modifiers add
        // nothing. A character with no sample keeps the estimate. Mono has no table yet.
        assert!((measurer.measure_width("\u{56FD}\u{AC00}", 10.0, false, FontWeight::Regular) - 20.0).abs() < 1e-4);
        let family = "\u{1F468}\u{200D}\u{1F469}\u{FE0F}\u{1F3FD}";
        assert!((measurer.measure_width(family, 10.0, false, FontWeight::Regular) - 24.0).abs() < 1e-4);
        assert!((measurer.measure_width("\u{3A9}", 10.0, false, FontWeight::Regular) - 9.5).abs() < 1e-4);
        assert!((measurer.measure_width("/tree", 10.0, true, FontWeight::Regular) - 30.0).abs() < 1e-4);

        // An exact width wins, keyed by size to a hundredth of a pixel and by weight.
        measurer.insert_width("/tree", 12.5, false, FontWeight::Regular, 31.0);
        assert_eq!(measurer.measure_width("/tree", 12.5, false, FontWeight::Regular), 31.0);
        assert!((measurer.measure_width("/tree", 13.0, false, FontWeight::Regular) - tree).abs() < 1e-4);
        assert!(
            (measurer.measure_width("/tree", 12.5, false, FontWeight::Medium)
                - 0.125 * (44.0 + 34.0 + 54.0 + 64.0 + 64.0))
                .abs()
                < 1e-4
        );
        // A new table for a face drops the exact widths measured with the old font.
        assert!(
            measurer
                .insert_face(false, FontWeight::Regular, 100.0, chars, &regular)
                .is_ok()
        );
        assert!(measurer.is_empty());

        assert_eq!(
            measurer.insert_face(false, FontWeight::Regular, 100.0, chars, &regular[..5]),
            Err(MeasurementError::LengthMismatch {
                chars: 6,
                advances: 5
            })
        );
        assert_eq!(
            measurer.insert_face(true, FontWeight::Regular, 0.0, "a", &[1.0]),
            Err(MeasurementError::InvalidSize)
        );
        assert_eq!(
            measurer.insert_face(true, FontWeight::Regular, 100.0, "a", &[f32::NAN]),
            Err(MeasurementError::InvalidAdvance('a'))
        );
    }

    #[test]
    fn measurement_revision_changes_only_when_widths_change() {
        let mut measurer = CachedTextMeasurer::new();
        let weight = FontWeight::Regular;
        let estimated = measurer.measure_width("abc", 10.0, false, weight);
        let first = measurer.measurement_revision();
        measurer.insert_width("abc", 10.0, false, weight, estimated);
        assert_eq!(measurer.measurement_revision(), first);
        measurer.insert_width("abc", 10.0, false, weight, 20.0);
        assert_ne!(measurer.measurement_revision(), first);
        let corrected = measurer.measurement_revision();
        measurer.insert_width("abc", 10.0, false, weight, 20.0);
        assert_eq!(measurer.measurement_revision(), corrected);
        assert!(
            measurer.insert_face(false, weight, 10.0, "abc", &[5.0; 3]).is_ok()
        );
        assert_eq!(measurer.measure_width("abc", 10.0, false, weight), 15.0);
        assert_ne!(measurer.measurement_revision(), corrected);
        let with_face = measurer.measurement_revision();
        measurer.insert_width("abc", 10.0, false, weight, 15.0);
        assert!(
            measurer.insert_face(false, weight, 10.0, "abc", &[5.0; 3]).is_ok()
        );
        assert_eq!(measurer.measurement_revision(), with_face);
    }

    #[test]
    fn text_width_cache_caps_at_2048_entries() {
        let mut measurer = CachedTextMeasurer::new();
        for i in 0..2500 {
            measurer.insert_width(format!("token-{i}"), 13.0, false, FontWeight::Regular, 42.0);
        }
        assert_eq!(measurer.len(), 2048);
    }

    #[test]
    fn wrap_text_ranges_matches_wrap_text_lines_and_separates_visible_from_full() {
        struct Fixed(f32);
        impl TextMeasurer for Fixed {
            fn measure_width(&self, text: &str, _: f32, _: bool, _: FontWeight) -> f32 {
                text.chars().count() as f32 * self.0
            }
        }
        let m = Fixed(10.0);
        let samples = [
            ("hello world rust", 65.0),
            ("aa  bb \n\nxyz", 40.0),
            ("甲乙，丙丁。戊己？", 30.0),
            ("使用Qwen3.8模型处理HTTP2请求", 60.0),
            ("unbrokenlongwordwithoutspaces", 50.0),
        ];
        for (text, max_w) in samples {
            let ranges = wrap_text_ranges(&m, text, max_w, 14.0, false, FontWeight::Regular);
            let lines = wrap_text_lines(&m, text, max_w, 14.0, false, FontWeight::Regular);
            assert_eq!(ranges.len(), lines.len(), "count mismatch for {text:?}");
            for (r, line) in ranges.iter().zip(lines.iter()) {
                assert_eq!(&text[r.visible.clone()], line.as_str());
                assert!(r.visible.start == r.full.start && r.visible.end <= r.full.end);
                assert!(!text[r.full.clone()].contains('\n'));
            }
        }
        let r = wrap_text_ranges(&m, "hello world\nnext", 65.0, 14.0, false, FontWeight::Regular);
        assert_eq!(&"hello world\nnext"[r[0].visible.clone()], "hello");
        assert_eq!(&"hello world\nnext"[r[0].full.clone()], "hello ");
        assert_eq!(&"hello world\nnext"[r[1].visible.clone()], "world");
        assert_eq!(&"hello world\nnext"[r[1].full.clone()], "world");
        assert_eq!(&"hello world\nnext"[r[2].visible.clone()], "next");
        assert_eq!(&"hello world\nnext"[r[2].full.clone()], "next");
    }
}
