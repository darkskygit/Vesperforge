//! Markdown for agent replies in the work stream: GFM tables, headings, lists, quotes, fenced
//! code and rules, with bold, italic, strike, inline code and links inside every block, table
//! cells included. Every source line break is a hard break, so replies that put one thought per
//! line keep their shape. Text without spaces, such as Chinese, wraps between characters.
//!
//! Layouts depend on the text, width, surface and measurement revision. They keep colors as
//! roles so a theme switch or a hover can reuse them.

use std::cell::RefCell;
use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::ops::Range;
use std::rc::Rc;

use vf_gpui::layout::Rect;
use vf_gpui::scene::{ContextKind, FontWeight, ICON_STROKE, IconId, SceneBuilder};
use vf_gpui::selection::SpanBreak;
use vf_gpui::text::{TextMeasurer, TextRun, TypeMetrics, wrap_text_runs};
use vf_gpui::theme::Color;

use crate::syntax::{SyntaxKind, highlight_line, lang_from_path, syntax_color};
use crate::tokens::{HAIRLINE, Palette2026, R_CHIP, RectExt, TypeRole};
use crate::ui::hit;

const CODE_LINE_H: f32 = TypeRole::Mono.metrics().line_height;
const CODE_PAD_Y: f32 = 10.0;
const CODE_HEAD_H: f32 = 26.0;
const BLOCK_GAP: f32 = 10.0;
const ITEM_GAP: f32 = 4.0;
const LIST_INDENT: f32 = 22.0;
const QUOTE_INDENT: f32 = 14.0;
const CELL_PAD_X: f32 = 10.0;
const CELL_PAD_Y: f32 = 6.0;
/// Inline code background inset that `wrap_text_runs` adds on each side.
const CODE_INSET: f32 = 2.0;

/// Palette slot a laid-out item paints with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    Fg1,
    Fg2,
    Fg3,
    Accent,
    Line,
    Line2,
    Bg2,
    CodeBg,
}

impl Role {
    fn color(self, pal: &Palette2026) -> Color {
        match self {
            Self::Fg1 => pal.fg1,
            Self::Fg2 => pal.fg2,
            Self::Fg3 => pal.fg3,
            Self::Accent => pal.link,
            Self::Line => pal.line,
            Self::Line2 => pal.line2,
            Self::Bg2 => pal.bg2,
            Self::CodeBg => pal.code_bg,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Style {
    bold: bool,
    italic: bool,
    strike: bool,
    code: bool,
    mention: bool,
}

#[derive(Clone, Copy, Debug, Default)]
struct InlineOpts { mentions: bool, leading_cmd: bool }

/// One run of inline text with one style.
#[derive(Clone, Debug, PartialEq)]
struct Piece {
    text: String,
    style: Style,
    link: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
struct Span {
    text: String,
    dx: f32,
    width: f32,
    text_width: f32,
    trimmed_width: f32,
    size: f32,
    mono: bool,
    weight: FontWeight,
    style: Style,
    role: Role,
    link: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
struct CodeSegment {
    text: String,
    width: f32,
    kind: SyntaxKind,
}

#[derive(Clone, Debug, PartialEq)]
enum Item {
    Text {
        x: f32,
        y: f32,
        h: f32,
        spans: Vec<Span>,
        after: SpanBreak,
    },
    Fill {
        rect: Rect,
        role: Role,
        radius: f32,
    },
    Stroke {
        rect: Rect,
        role: Role,
        radius: f32,
    },
    Code {
        rect: Rect,
        lang: String,
        source: String,
        segments: Vec<Vec<CodeSegment>>,
    },
    Check {
        rect: Rect,
        checked: bool,
    },
}

/// A reply laid out from `(0, 0)` at one width.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ProseLayout {
    pub height: f32,
    items: Vec<Item>,
    /// End of the last text line, for the streaming caret: `(x, y, line height)`.
    caret: Option<(f32, f32, f32)>,
    /// Each table's box and its Markdown source, for `Copy table`.
    tables: Vec<(Rect, String)>,
}

// ----- inline -----

fn is_punct(c: char) -> bool {
    c.is_ascii_punctuation()
}

/// Byte length of the run of `c` at the start of `s`.
fn run_len(s: &str, c: char) -> usize {
    s.len() - s.trim_start_matches(c).len()
}

/// Finds the end of a code span opened by `ticks` backticks in `rest`.
fn code_close(rest: &str, ticks: usize) -> Option<usize> {
    let mut i = 0;
    while let Some(off) = rest[i..].find('`') {
        let at = i + off;
        let n = run_len(&rest[at..], '`');
        if n == ticks {
            return Some(at);
        }
        i = at + n;
    }
    None
}

/// Finds the closing delimiter `delim` for an emphasis opened just before `rest`. A closer
/// follows a non-space, skips code spans and, for `_`, is not followed by a letter or digit.
fn emphasis_close(rest: &str, delim: &str) -> Option<usize> {
    let underscore = delim.starts_with('_');
    let mut i = 0;
    while i < rest.len() {
        let c = rest[i..].chars().next()?;
        if c == '\\' {
            i += 1 + rest[i + 1..].chars().next().map_or(0, char::len_utf8);
            continue;
        }
        if c == '`' {
            let n = run_len(&rest[i..], '`');
            match code_close(&rest[i + n..], n) {
                Some(end) => i += n + end + n,
                None => i += n,
            }
            continue;
        }
        if rest[i..].starts_with(delim) && i > 0 {
            let before = rest[..i].chars().next_back().unwrap_or(' ');
            let after_text = &rest[i + delim.len()..];
            let after = after_text.chars().next();
            let same_run = after == delim.chars().next() && delim.len() < 3 && run_len(&rest[i..], c) > delim.len();
            if !before.is_whitespace() && !same_run && !(underscore && after.is_some_and(char::is_alphanumeric)) {
                return Some(i);
            }
        }
        i += c.len_utf8();
    }
    None
}

fn push_piece(out: &mut Vec<Piece>, text: &str, style: Style, link: Option<&str>) {
    if text.is_empty() {
        return;
    }
    if let Some(last) = out.last_mut()
        && last.style == style
        && last.link.as_deref() == link
    {
        last.text.push_str(text);
        return;
    }
    out.push(Piece {
        text: text.to_owned(),
        style,
        link: link.map(ToOwned::to_owned),
    });
}

/// Length of a bare web address at the start of `s`, without trailing punctuation.
fn autolink_len(s: &str) -> usize {
    if !(s.starts_with("https://") || s.starts_with("http://")) {
        return 0;
    }
    let end = s
        .char_indices()
        .find(|(_, c)| c.is_whitespace() || matches!(c, '<' | '>' | '"' | '`') || !c.is_ascii())
        .map_or(s.len(), |(i, _)| i);
    let trimmed = s[..end].trim_end_matches(['.', ',', ';', ':', '!', '?', ')', ']', '\'']);
    if trimmed.len() > "https://".len() { trimmed.len() } else { 0 }
}

fn inline_into(src: &str, style: Style, link: Option<&str>, opts: InlineOpts, out: &mut Vec<Piece>) {
    let mut plain_start = 0;
    let mut i = 0;
    let flush = |out: &mut Vec<Piece>, from: usize, to: usize| push_piece(out, &src[from..to], style, link);
    while i < src.len() {
        let rest = &src[i..];
        let c = rest.chars().next().unwrap_or(' ');
        let prev = src[..i].chars().next_back();
        match c {
            '\\' => {
                if let Some(next) = rest[1..].chars().next().filter(|n| is_punct(*n)) {
                    flush(out, plain_start, i);
                    push_piece(out, &rest[1..1 + next.len_utf8()], style, link);
                    i += 1 + next.len_utf8();
                    plain_start = i;
                    continue;
                }
            }
            '`' => {
                let n = run_len(rest, '`');
                if let Some(end) = code_close(&rest[n..], n) {
                    flush(out, plain_start, i);
                    let body = &rest[n..n + end];
                    let body = if body.len() > 2 && body.starts_with(' ') && body.ends_with(' ') {
                        &body[1..body.len() - 1]
                    } else {
                        body
                    };
                    push_piece(out, body, Style { code: true, ..style }, link);
                    i += n + end + n;
                    plain_start = i;
                    continue;
                }
                i += n;
                continue;
            }
            '[' if link.is_none() => {
                if let Some((label, target, used)) = link_at(rest) {
                    flush(out, plain_start, i);
                    inline_into(label, style, Some(target), InlineOpts::default(), out);
                    i += used;
                    plain_start = i;
                    continue;
                }
            }
            'h' if link.is_none() && !prev.is_some_and(char::is_alphanumeric) => {
                let n = autolink_len(rest);
                if n > 0 {
                    flush(out, plain_start, i);
                    push_piece(out, &rest[..n], style, Some(&rest[..n]));
                    i += n;
                    plain_start = i;
                    continue;
                }
            }
            '@' if opts.mentions && link.is_none() && !style.code && prev.is_none_or(char::is_whitespace) => {
                let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
                if end > 1 {
                    flush(out, plain_start, i);
                    push_piece(out, &rest[..end], Style { mention: true, ..style }, None);
                    i += end;
                    plain_start = i;
                    continue;
                }
            }
            '/' if opts.mentions && opts.leading_cmd && i == 0 && link.is_none() && !style.code => {
                let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
                if end > 1 && !rest[1..end].contains('/') {
                    flush(out, plain_start, i);
                    push_piece(out, &rest[..end], Style { mention: true, ..style }, None);
                    i += end;
                    plain_start = i;
                    continue;
                }
            }
            '*' | '_' | '~' => {
                let n = run_len(rest, c);
                let opens = rest[n..].chars().next().is_some_and(|next| !next.is_whitespace())
                    && !(c == '_' && prev.is_some_and(char::is_alphanumeric));
                let width = if c == '~' { (n == 2).then_some(2) } else { Some(n.min(3)) };
                if let (true, Some(width)) = (opens, width) {
                    let delim = &rest[..width];
                    if let Some(end) = emphasis_close(&rest[width..], delim) {
                        flush(out, plain_start, i);
                        let inner = &rest[width..width + end];
                        let next = match (c, width) {
                            ('~', _) => Style { strike: true, ..style },
                            (_, 1) => Style { italic: true, ..style },
                            (_, 2) => Style { bold: true, ..style },
                            _ => Style { bold: true, italic: true, ..style },
                        };
                        inline_into(inner, next, link, InlineOpts { mentions: opts.mentions, leading_cmd: false }, out);
                        i += width + end + width;
                        plain_start = i;
                        continue;
                    }
                }
                i += n;
                continue;
            }
            _ => {}
        }
        i += c.len_utf8();
    }
    flush(out, plain_start, src.len());
}

/// Parses `[label](target)` at the start of `s`.
fn link_at(s: &str) -> Option<(&str, &str, usize)> {
    let mut depth = 0usize;
    let mut close = None;
    for (i, c) in s.char_indices() {
        match c {
            '[' => depth += 1,
            ']' => {
                depth -= 1;
                if depth == 0 {
                    close = Some(i);
                    break;
                }
            }
            _ => {}
        }
    }
    let close = close?;
    let tail = s[close + 1..].strip_prefix('(')?;
    let end = tail.find(')')?;
    let target = tail[..end].trim();
    let target = target.split_whitespace().next().unwrap_or("");
    if target.is_empty() {
        return None;
    }
    Some((&s[1..close], target, close + 1 + 1 + end + 1))
}

fn parse_inline_opts(src: &str, opts: InlineOpts) -> Vec<Piece> {
    let mut out = Vec::new();
    inline_into(src, Style::default(), None, opts, &mut out);
    out
}

fn parse_inline(src: &str) -> Vec<Piece> {
    parse_inline_opts(src, InlineOpts::default())
}

// ----- blocks -----

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Align {
    Left,
    Center,
    Right,
}

#[derive(Clone, Debug, PartialEq)]
enum Marker {
    Bullet,
    Number(String),
    Task(bool),
}

#[derive(Clone, Debug, PartialEq)]
enum Block {
    Para(Vec<String>),
    Heading(usize, String),
    Item {
        level: usize,
        marker: Marker,
        lines: Vec<String>,
    },
    Quote(String),
    Code {
        lang: String,
        lines: Vec<String>,
    },
    Table {
        header: Vec<String>,
        align: Vec<Align>,
        rows: Vec<Vec<String>>,
    },
    Rule,
}

fn indent_of(line: &str) -> usize {
    line.chars()
        .take_while(|c| *c == ' ' || *c == '\t')
        .map(|c| if c == '\t' { 4 } else { 1 })
        .sum()
}

fn heading(line: &str) -> Option<(usize, &str)> {
    let t = line.trim_start();
    let level = run_len(t, '#');
    if !(1..=6).contains(&level) {
        return None;
    }
    let rest = &t[level..];
    if !rest.is_empty() && !rest.starts_with(' ') {
        return None;
    }
    Some((level, rest.trim().trim_end_matches('#').trim_end()))
}

fn is_rule(line: &str) -> bool {
    let t: String = line.chars().filter(|c| !c.is_whitespace()).collect();
    t.len() >= 3
        && ['-', '*', '_']
            .iter()
            .any(|m| t.chars().all(|c| c == *m))
}

/// `(indent, marker, text, content column)` of a list item line.
fn list_item(line: &str) -> Option<(usize, Marker, &str, usize)> {
    let indent = indent_of(line);
    let t = line.trim_start();
    let lead = line.len() - t.len();
    let (marker, rest) = if let Some(rest) = t
        .strip_prefix("- ")
        .or_else(|| t.strip_prefix("* "))
        .or_else(|| t.strip_prefix("+ "))
    {
        (Marker::Bullet, rest)
    } else {
        let digits = t.chars().take_while(char::is_ascii_digit).count();
        if digits == 0 || digits > 9 {
            return None;
        }
        let after = &t[digits..];
        let rest = after
            .strip_prefix(". ")
            .or_else(|| after.strip_prefix(") "))?;
        (Marker::Number(format!("{}.", &t[..digits])), rest)
    };
    let column = lead + (t.len() - rest.len());
    let (marker, rest) = match marker {
        Marker::Bullet => {
            if let Some(r) = rest.strip_prefix("[ ] ") {
                (Marker::Task(false), r)
            } else if let Some(r) = rest
                .strip_prefix("[x] ")
                .or_else(|| rest.strip_prefix("[X] "))
            {
                (Marker::Task(true), r)
            } else {
                (Marker::Bullet, rest)
            }
        }
        other => (other, rest),
    };
    Some((indent, marker, rest, column))
}

fn opening_fence(line: &str) -> Option<(String, &str)> {
    let t = line.trim_start();
    let c = t.chars().next().filter(|c| *c == '`' || *c == '~')?;
    let n = run_len(t, c);
    if n < 3 {
        return None;
    }
    let info = t[n..].trim();
    if c == '`' && info.contains('`') {
        return None;
    }
    Some((t[..n].to_owned(), info.split_whitespace().next().unwrap_or("")))
}

/// Splits a table row into trimmed cells. A `|` inside a code span or after `\` stays text.
fn table_cells(line: &str) -> Option<Vec<String>> {
    let t = line.trim();
    if !t.contains('|') {
        return None;
    }
    let t = t.strip_prefix('|').unwrap_or(t);
    let t = t.strip_suffix('|').filter(|s| !s.ends_with('\\')).unwrap_or(t);
    let mut cells = Vec::new();
    let mut cur = String::new();
    let mut in_code = 0usize;
    let mut chars = t.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\\' if chars.peek() == Some(&'|') => {
                cur.push('|');
                chars.next();
            }
            '`' => {
                let mut n = 1;
                while chars.peek() == Some(&'`') {
                    chars.next();
                    n += 1;
                }
                if in_code == 0 {
                    in_code = n;
                } else if in_code == n {
                    in_code = 0;
                }
                cur.push_str(&"`".repeat(n));
            }
            '|' if in_code == 0 => cells.push(std::mem::take(&mut cur).trim().to_owned()),
            _ => cur.push(c),
        }
    }
    cells.push(cur.trim().to_owned());
    Some(cells)
}

fn table_align(line: &str) -> Option<Vec<Align>> {
    let cells = table_cells(line)?;
    cells
        .iter()
        .map(|cell| {
            let left = cell.starts_with(':');
            let right = cell.ends_with(':');
            let dashes = cell.trim_matches(':');
            (!dashes.is_empty() && dashes.chars().all(|c| c == '-')).then_some(match (left, right) {
                (true, true) => Align::Center,
                (false, true) => Align::Right,
                _ => Align::Left,
            })
        })
        .collect()
}

fn parse_blocks(text: &str) -> Vec<Block> {
    let lines: Vec<&str> = text.split('\n').map(|l| l.trim_end_matches('\r')).collect();
    let mut blocks = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i];
        if line.trim().is_empty() {
            i += 1;
            continue;
        }
        if let Some((fence, lang)) = opening_fence(line) {
            let lang = lang.to_owned();
            let mut body = Vec::new();
            i += 1;
            while i < lines.len() {
                let t = lines[i].trim_start();
                if t.starts_with(fence.as_str()) && t.trim_start_matches(fence.chars().next().unwrap_or('`')).trim().is_empty() {
                    i += 1;
                    break;
                }
                body.push(lines[i].replace('\t', "    "));
                i += 1;
            }
            blocks.push(Block::Code { lang, lines: body });
            continue;
        }
        if let Some((level, title)) = heading(line) {
            blocks.push(Block::Heading(level, title.to_owned()));
            i += 1;
            continue;
        }
        if let (Some(header), Some(align)) = (
            table_cells(line),
            lines.get(i + 1).and_then(|next| table_align(next)),
        ) && header.len() == align.len()
        {
            let mut rows = Vec::new();
            i += 2;
            while i < lines.len() && !lines[i].trim().is_empty() {
                let Some(mut cells) = table_cells(lines[i]) else {
                    break;
                };
                cells.resize(header.len(), String::new());
                rows.push(cells);
                i += 1;
            }
            blocks.push(Block::Table { header, align, rows });
            continue;
        }
        if is_rule(line) {
            blocks.push(Block::Rule);
            i += 1;
            continue;
        }
        if line.trim_start().starts_with('>') {
            let mut inner = Vec::new();
            while i < lines.len() {
                let t = lines[i].trim_start();
                let Some(rest) = t.strip_prefix('>') else {
                    break;
                };
                inner.push(rest.strip_prefix(' ').unwrap_or(rest));
                i += 1;
            }
            blocks.push(Block::Quote(inner.join("\n")));
            continue;
        }
        if let Some((indent, marker, rest, column)) = list_item(line) {
            let mut item_lines = vec![rest.to_owned()];
            i += 1;
            // Lines indented to the item's text continue the item.
            while i < lines.len() {
                let next = lines[i];
                if next.trim().is_empty() || list_item(next).is_some() || indent_of(next) < column.min(indent + 2) {
                    break;
                }
                item_lines.push(next.trim().to_owned());
                i += 1;
            }
            blocks.push(Block::Item {
                level: indent / 2,
                marker,
                lines: item_lines,
            });
            continue;
        }
        // The first line always joins, so a line no other block takes cannot stall the loop.
        let mut para = vec![line.trim().to_owned()];
        i += 1;
        while i < lines.len() {
            let next = lines[i];
            if next.trim().is_empty()
                || opening_fence(next).is_some()
                || heading(next).is_some()
                || is_rule(next)
                || next.trim_start().starts_with('>')
                || list_item(next).is_some()
                || (table_cells(next).is_some()
                    && lines.get(i + 1).and_then(|n| table_align(n)).is_some())
            {
                break;
            }
            para.push(next.trim().to_owned());
            i += 1;
        }
        blocks.push(Block::Para(para));
    }
    blocks
}

// ----- layout -----

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Surface { Stream, Card, Prompt, Thought }

impl Surface {
    pub(crate) fn body(self) -> TypeMetrics {
        match self {
            Self::Stream | Self::Card => TypeRole::Prose.metrics(),
            Self::Prompt => TypeRole::Prompt.metrics(),
            Self::Thought => TypeRole::Ui.metrics(),
        }
    }
    fn base_role(self) -> Role { if self == Self::Thought { Role::Fg2 } else { Role::Fg1 } }
    fn block_gap(self) -> f32 { if self == Self::Prompt { 6.0 } else { BLOCK_GAP } }
    fn heading(self, level: usize) -> (TypeMetrics, FontWeight, bool) {
        match (self, level) {
            (Self::Stream, 1) => (TypeRole::Heading.metrics(), FontWeight::Semibold, true),
            (Self::Stream, 2) | (Self::Card, 1) => (TypeRole::Title.metrics(), FontWeight::Semibold, true),
            (Self::Card, 2) => (TypeRole::Prose.metrics(), FontWeight::Semibold, true),
            (Self::Prompt, _) => (TypeRole::Prompt.metrics(), FontWeight::Semibold, false),
            (Self::Thought, 1) => (TypeMetrics { size: 14.0, line_height: 20.0, mono: false }, FontWeight::Medium, false),
            (Self::Thought, _) => (TypeRole::Ui.metrics(), FontWeight::Medium, false),
            _ => (TypeRole::Prose.metrics(), FontWeight::Semibold, false),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum BlockKind { #[default] None, Item, Heading, OpenPara, Other }
impl BlockKind {
    fn of(b: &Block) -> Self { match b { Block::Item { .. } => Self::Item, Block::Heading(..) => Self::Heading, _ => Self::Other } }
}

struct Ctx<'a> {
    measurer: &'a dyn TextMeasurer,
    surface: Surface,
    out: ProseLayout,
    block_spans: Vec<(f32, f32, Range<usize>)>,
}

impl Ctx<'_> {
    /// Lays out one line of inline markdown, wrapped to `width`. Returns its height.
    #[allow(clippy::too_many_arguments)]
    fn inline(
        &mut self,
        src: &str,
        x: f32,
        y: f32,
        width: f32,
        base: TypeMetrics,
        weight: FontWeight,
        role: Role,
        leading_cmd: bool,
    ) -> f32 {
        let pieces = parse_inline_opts(src, InlineOpts { mentions: self.surface == Surface::Prompt, leading_cmd });
        self.pieces(&pieces, x, y, width, base, weight, role)
    }

    #[allow(clippy::too_many_arguments)]
    fn pieces(
        &mut self,
        pieces: &[Piece],
        x: f32,
        y: f32,
        width: f32,
        base: TypeMetrics,
        weight: FontWeight,
        role: Role,
    ) -> f32 {
        if pieces.is_empty() {
            return base.line_height;
        }
        let code_metrics = TypeRole::Mono.metrics();
        let runs: Vec<TextRun<'_>> = pieces
            .iter()
            .map(|p| TextRun {
                text: &p.text,
                metrics: if p.style.code || p.style.mention { code_metrics } else { base },
                weight: if p.style.bold && !p.style.code && !p.style.mention { FontWeight::Semibold } else { weight },
                color: Color::rgb(0, 0, 0),
                background: (p.style.code || p.style.mention).then_some(Color::rgb(0, 0, 0)),
            })
            .collect();
        let owner = |ptr: usize| {
            pieces.iter().position(|p| {
                let start = p.text.as_ptr() as usize;
                ptr >= start && ptr < start + p.text.len().max(1)
            })
        };
        let mut cy = y;
        let source: String = pieces.iter().map(|piece| piece.text.as_str()).collect();
        let mut lines = wrap_text_runs(self.measurer, &runs, width).into_iter().peekable();
        while let Some(line) = lines.next() {
            let after = lines.peek().map_or(SpanBreak::Line, |next| {
                SpanBreak::from_whitespace(&source[line.source.end..next.source.start])
            });
            let h = line.height.max(base.line_height);
            let mut dx = 0.0;
            let spans: Vec<Span> = line
                .runs
                .iter()
                .map(|m| {
                    let piece = owner(m.run.text.as_ptr() as usize).map(|i| &pieces[i]);
                    let style = piece.map(|p| p.style).unwrap_or_default();
                    let link = piece.and_then(|p| p.link.clone());
                    let pill = style.code || style.mention;
                    let span = Span {
                        text: m.run.text.to_owned(),
                        dx,
                        width: m.width,
                        text_width: if pill {
                            self.measurer.measure_width(m.run.text, m.run.metrics.size, true, FontWeight::Regular)
                        } else { m.width },
                        trimmed_width: if pill || (!style.strike && link.is_none()) {
                            m.width
                        } else {
                            self.measurer.measure_width(m.run.text.trim_end(), m.run.metrics.size, m.run.metrics.mono, m.run.weight)
                        },
                        size: m.run.metrics.size,
                        mono: m.run.metrics.mono,
                        weight: m.run.weight,
                        style,
                        role: if link.is_some() { Role::Accent } else if self.surface == Surface::Thought && (style.bold || style.code) { Role::Fg1 } else { role },
                        link,
                    };
                    dx += m.width;
                    span
                })
                .collect();
            self.out.caret = Some((x + dx, cy, h));
            self.out.items.push(Item::Text { x, y: cy, h, spans, after });
            cy += h;
        }
        cy - y
    }

    /// Lays out `blocks` from `y` and returns the bottom.
    fn blocks(&mut self, blocks: &[Block], x: f32, y: f32, width: f32, role: Role) -> f32 {
        self.blocks_from(blocks, x, y, width, role, BlockKind::None, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn blocks_from(&mut self, blocks: &[Block], x: f32, mut y: f32, width: f32, role: Role, mut prev: BlockKind, spans: bool) -> f32 {
        let body = self.surface.body();
        let allow_cmd = prev == BlockKind::None && x == 0.0;
        for (index, block) in blocks.iter().enumerate() {
            y += match (prev, block) {
                (BlockKind::None, _) | (BlockKind::OpenPara, Block::Para(_)) => 0.0,
                (BlockKind::Item, Block::Item { .. }) => ITEM_GAP,
                (_, Block::Heading(level, _)) => if *level <= 2 { 18.0 } else { 14.0 },
                (BlockKind::Heading, _) => 6.0,
                _ => self.surface.block_gap(),
            };
            prev = BlockKind::of(block);
            let block_top = y;
            let start = self.out.items.len();
            match block {
                Block::Para(lines) => {
                    for (li, line) in lines.iter().enumerate() {
                        let (lt, ls) = (y, self.out.items.len());
                        y += self.inline(line, x, y, width, body, FontWeight::Regular, role, allow_cmd && index == 0 && li == 0);
                        if spans { self.block_spans.push((lt, y, ls..self.out.items.len())); }
                    }
                }
                Block::Heading(level, text) => {
                    let (m, weight, draw_rule) = self.surface.heading(*level);
                    let r = if self.surface == Surface::Thought { Role::Fg1 } else if *level == 6 { Role::Fg2 } else { role };
                    y += self.inline(text, x, y, width, m, weight, r, false);
                    if draw_rule {
                        y += 6.0;
                        self.out.items.push(Item::Fill {
                            rect: Rect::new(x, y, width, 1.0),
                            role: Role::Line,
                            radius: 0.0,
                        });
                        y += 1.0;
                    }
                }
                Block::Item { level, marker, lines } => {
                    let ix = x + (*level as f32 * LIST_INDENT).min(width * 0.4);
                    let gutter = match marker {
                        Marker::Number(n) => {
                            self.measurer.measure_width(n, body.size, false, FontWeight::Regular).max(14.0) + 8.0
                        }
                        _ => 20.0,
                    };
                    let text_x = ix + gutter;
                    let text_w = (width - (text_x - x)).max(40.0);
                    let cy = y + body.line_height * 0.5;
                    match marker {
                        Marker::Bullet => {
                            let r = if *level == 0 { 2.5 } else { 2.25 };
                            let dot = Rect::new(ix + 5.0 - r, cy - r, r * 2.0, r * 2.0);
                            if *level % 2 == 1 {
                                self.out.items.push(Item::Stroke { rect: dot, role: Role::Fg2, radius: r });
                            } else {
                                self.out.items.push(Item::Fill { rect: dot, role: Role::Fg2, radius: r });
                            }
                        }
                        Marker::Number(n) => {
                            let w = self.measurer.measure_width(n, body.size, false, FontWeight::Regular);
                            self.out.items.push(Item::Text {
                                x: text_x - 6.0 - w,
                                y,
                                h: body.line_height,
                                after: SpanBreak::Space,
                                spans: vec![Span {
                                    text: n.clone(),
                                    dx: 0.0,
                                    width: w,
                                    text_width: w,
                                    trimmed_width: w,
                                    size: body.size,
                                    mono: false,
                                    weight: FontWeight::Regular,
                                    style: Style::default(),
                                    role: Role::Fg2,
                                    link: None,
                                }],
                            });
                        }
                        Marker::Task(checked) => {
                            self.out.items.push(Item::Check {
                                rect: Rect::new(ix, cy - 6.5, 13.0, 13.0),
                                checked: *checked,
                            });
                        }
                    }
                    let text_role = if matches!(marker, Marker::Task(true)) { Role::Fg3 } else { role };
                    for line in lines {
                        y += self.inline(line, text_x, y, text_w, body, FontWeight::Regular, text_role, false);
                    }
                }
                Block::Quote(inner) => {
                    let top = y;
                    let nested = parse_blocks(inner);
                    y = self.blocks(&nested, x + QUOTE_INDENT, y, (width - QUOTE_INDENT).max(40.0), Role::Fg2);
                    self.out.items.push(Item::Fill {
                        rect: Rect::new(x, top + 2.0, 3.0, (y - top - 4.0).max(4.0)),
                        role: Role::Line2,
                        radius: 1.5,
                    });
                }
                Block::Code { lang, lines } => {
                    let h = CODE_HEAD_H + CODE_PAD_Y + (lines.len().max(1) as f32) * CODE_LINE_H;
                    let language = lang_from_path(&format!("x.{lang}"));
                    let segments = lines.iter().map(|line| highlight_code_line(self.measurer, language, line)).collect();
                    self.out.items.push(Item::Code {
                        rect: Rect::new(x, y, width, h), lang: lang.clone(), source: lines.join("\n"), segments,
                    });
                    self.out.caret = None;
                    y += h;
                }
                Block::Table { header, align, rows } => {
                    let top = y;
                    y = self.table(header, align, rows, x, y, width, role);
                    self.out.tables.push((Rect::new(x, top, width, y - top), table_markdown(header, align, rows)));
                }
                Block::Rule => {
                    y += 6.0;
                    self.out.items.push(Item::Fill {
                        rect: Rect::new(x, y, width, 1.0),
                        role: Role::Line2,
                        radius: 0.0,
                    });
                    y += 7.0;
                }
            }
            if let Some(Item::Text { after, .. }) =
                self.out.items[start..].iter_mut().rfind(|item| matches!(item, Item::Text { .. } | Item::Code { .. }))
            {
                *after = match (block, blocks.get(index + 1)) {
                    (Block::Item { .. }, Some(Block::Item { .. })) => SpanBreak::Line,
                    _ => SpanBreak::Block,
                };
            }
            if spans && !matches!(block, Block::Para(_)) { self.block_spans.push((block_top, y, start..self.out.items.len())); }
        }
        y
    }

    /// Widest unbreakable part of a cell: a word, or one character of text without spaces.
    fn cell_widths(&self, pieces: &[Piece], body: TypeMetrics) -> (f32, f32) {
        let mut natural = 0.0;
        let mut minimum: f32 = 0.0;
        for p in pieces {
            let metrics = if p.style.code { TypeRole::Mono.metrics() } else { body };
            let (size, mono) = (metrics.size, metrics.mono);
            let weight = if p.style.bold && !p.style.code { FontWeight::Semibold } else { FontWeight::Regular };
            let w = self.measurer.measure_width(&p.text, size, mono, weight);
            natural += w + if p.style.code { 2.0 * CODE_INSET } else { 0.0 };
            for word in p.text.split_whitespace() {
                let ww = if word.is_ascii() {
                    self.measurer.measure_width(word, size, mono, weight)
                } else {
                    word.chars()
                        .map(|c| self.measurer.measure_width(c.encode_utf8(&mut [0; 4]), size, mono, weight))
                        .fold(0.0, f32::max)
                };
                minimum = minimum.max(ww.min(140.0));
            }
        }
        (natural, minimum)
    }

    #[allow(clippy::too_many_arguments)]
    fn table(
        &mut self,
        header: &[String],
        align: &[Align],
        rows: &[Vec<String>],
        x: f32,
        y: f32,
        width: f32,
        role: Role,
    ) -> f32 {
        let body = self.surface.body();
        let cols = header.len().max(1);
        let parsed: Vec<Vec<Vec<Piece>>> = std::iter::once(header)
            .chain(rows.iter().map(Vec::as_slice))
            .map(|row| row.iter().map(|cell| parse_inline(cell)).collect())
            .collect();
        let mut natural = vec![0.0f32; cols];
        let mut minimum = vec![0.0f32; cols];
        for (r, row) in parsed.iter().enumerate() {
            for (c, cell) in row.iter().enumerate().take(cols) {
                let mut pieces = cell.clone();
                if r == 0 {
                    for p in &mut pieces {
                        p.style.bold = true;
                    }
                }
                let (n, m) = self.cell_widths(&pieces, body);
                natural[c] = natural[c].max(n + 2.0 * CELL_PAD_X + 1.0);
                minimum[c] = minimum[c].max(m + 2.0 * CELL_PAD_X + 1.0);
            }
        }
        let widths = column_widths(&natural, &minimum, width);
        let table_w: f32 = widths.iter().sum();
        let top = y;
        let mut cy = y;
        let mut row_lines = Vec::new();
        for (r, row) in parsed.iter().enumerate() {
            let start = self.out.items.len();
            let mut row_h: f32 = 0.0;
            let mut cx = x;
            let mut cell_ranges = Vec::new();
            for (c, w) in widths.iter().enumerate() {
                let cell_start = self.out.items.len();
                let pieces = row.get(c).cloned().unwrap_or_default();
                let inner_w = (w - 2.0 * CELL_PAD_X).max(12.0);
                let h = if r == 0 {
                    let bold: Vec<Piece> = pieces
                        .into_iter()
                        .map(|mut p| {
                            p.style.bold = true;
                            p
                        })
                        .collect();
                    self.pieces(&bold, cx + CELL_PAD_X, cy + CELL_PAD_Y, inner_w, body, FontWeight::Semibold, role)
                } else {
                    self.pieces(&pieces, cx + CELL_PAD_X, cy + CELL_PAD_Y, inner_w, body, FontWeight::Regular, role)
                };
                row_h = row_h.max(h);
                if self.out.items.len() == cell_start {
                    self.out.items.push(Item::Text {
                        x: cx + CELL_PAD_X,
                        y: cy + CELL_PAD_Y,
                        h: body.line_height,
                        spans: Vec::new(),
                        after: SpanBreak::None,
                    });
                }
                if let Some(Item::Text { after, .. }) = self.out.items.last_mut() {
                    *after = if c + 1 < cols {
                        SpanBreak::from_whitespace("\t")
                    } else {
                        SpanBreak::Line
                    };
                }
                cell_ranges.push((cell_start, self.out.items.len(), inner_w));
                cx += w;
            }
            // Aligned columns move each line inside its cell.
            for (c, (from, to, inner_w)) in cell_ranges.into_iter().enumerate() {
                let a = align.get(c).copied().unwrap_or(Align::Left);
                if a == Align::Left {
                    continue;
                }
                for item in &mut self.out.items[from..to] {
                    if let Item::Text { x, spans, .. } = item {
                        let used: f32 = spans.iter().map(|s| s.width).sum();
                        let slack = (inner_w - used).max(0.0);
                        *x += if a == Align::Center { slack * 0.5 } else { slack };
                    }
                }
            }
            let _ = start;
            let row_h = row_h + 2.0 * CELL_PAD_Y;
            if r == 0 {
                self.out.items.insert(
                    start,
                    Item::Fill {
                        rect: Rect::new(x, cy, table_w, row_h),
                        role: Role::Bg2,
                        radius: R_CHIP,
                    },
                );
                // Square the header's lower corners.
                self.out.items.insert(
                    start + 1,
                    Item::Fill {
                        rect: Rect::new(x, cy + row_h * 0.5, table_w, row_h * 0.5),
                        role: Role::Bg2,
                        radius: 0.0,
                    },
                );
            }
            cy += row_h;
            row_lines.push(cy);
        }
        row_lines.pop();
        for ly in row_lines {
            self.out.items.push(Item::Fill {
                rect: Rect::new(x, ly, table_w, 1.0),
                role: Role::Line,
                radius: 0.0,
            });
        }
        let mut vx = x;
        for w in widths.iter().take(widths.len().saturating_sub(1)) {
            vx += w;
            self.out.items.push(Item::Fill {
                rect: Rect::new(vx, top, 1.0, cy - top),
                role: Role::Line,
                radius: 0.0,
            });
        }
        self.out.items.push(Item::Stroke {
            rect: Rect::new(x + 0.5, top + 0.5, table_w - 1.0, cy - top - 1.0),
            role: Role::Line2,
            radius: R_CHIP,
        });
        self.out.caret = None;
        cy
    }
}

/// Fits columns into `available`: natural widths when they fit. Otherwise a column that fits
/// in an equal share of what is left keeps its natural width, and the wide columns share the
/// rest by how much they want, never below their widest word.
fn column_widths(natural: &[f32], minimum: &[f32], available: f32) -> Vec<f32> {
    let total: f32 = natural.iter().sum();
    if total <= available {
        return natural.to_vec();
    }
    let floor: Vec<f32> = natural.iter().zip(minimum).map(|(n, m)| m.min(*n)).collect();
    let floor_sum: f32 = floor.iter().sum();
    if floor_sum >= available {
        let scale = available / floor_sum.max(1.0);
        return floor.iter().map(|w| w * scale).collect();
    }
    let mut widths = vec![0.0f32; natural.len()];
    let mut open: Vec<usize> = (0..natural.len()).collect();
    let mut left = available;
    loop {
        let share = left / open.len().max(1) as f32;
        let (narrow, wide): (Vec<usize>, Vec<usize>) = open.iter().partition(|&&c| natural[c] <= share);
        if narrow.is_empty() {
            break;
        }
        for c in narrow {
            widths[c] = natural[c];
            left -= natural[c];
        }
        open = wide;
        if open.is_empty() {
            return widths;
        }
    }
    let floor_open: f32 = open.iter().map(|&c| floor[c]).sum();
    let want: f32 = open.iter().map(|&c| natural[c] - floor[c]).sum();
    let spare = (left - floor_open).max(0.0);
    for &c in &open {
        widths[c] = floor[c] + if want > 0.0 { (natural[c] - floor[c]) / want * spare } else { 0.0 };
    }
    widths
}

/// The GFM source of a parsed table.
fn table_markdown(header: &[String], align: &[Align], rows: &[Vec<String>]) -> String {
    let line = |cells: &[String]| format!("| {} |", cells.iter().map(|cell| cell.replace('|', "\\|")).collect::<Vec<_>>().join(" | "));
    let rule: Vec<String> = (0..header.len()).map(|c| match align.get(c) {
        Some(Align::Center) => ":---:",
        Some(Align::Right) => "---:",
        _ => "---",
    }.to_owned()).collect();
    std::iter::once(line(header)).chain(std::iter::once(line(&rule))).chain(rows.iter().map(|row| line(row)))
        .collect::<Vec<_>>().join("\n")
}

fn highlight_code_line(measurer: &dyn TextMeasurer, language: &str, line: &str) -> Vec<CodeSegment> {
    highlight_line(language, line).into_iter().filter_map(|span| {
        let text = line.get(span.start..span.end).filter(|text| !text.is_empty())?;
        let width = measurer.measure_width(text, TypeRole::Mono.metrics().size, true, FontWeight::Regular);
        Some(CodeSegment { text: text.to_owned(), width, kind: span.kind })
    }).collect()
}

/// Lays out `text` at `width`.
pub(crate) fn layout(measurer: &dyn TextMeasurer, text: &str, width: f32, surface: Surface) -> ProseLayout {
    let blocks = parse_blocks(text);
    let mut ctx = Ctx { measurer, surface, out: ProseLayout::default(), block_spans: Vec::new() };
    let bottom = ctx.blocks(&blocks, 0.0, 0.0, width, surface.base_role());
    ctx.out.height = bottom.max(if blocks.is_empty() { 0.0 } else { 1.0 });
    ctx.out
}

type LayoutKey = (u64, u32, u64, Surface);
type Layouts = HashMap<LayoutKey, Rc<ProseLayout>>;
const LAYOUT_GENERATION_CAPACITY: usize = 512;

thread_local! {
    static LAYOUTS: RefCell<(Layouts, Layouts)> = RefCell::new(Default::default());
}

fn layout_key(text: &str, width: f32, revision: u64, surface: Surface) -> LayoutKey {
    let mut hasher = DefaultHasher::new();
    text.hash(&mut hasher);
    (hasher.finish(), width.to_bits(), revision, surface)
}

fn insert_layout(hot: &mut Layouts, cold: &mut Layouts, key: LayoutKey, value: Rc<ProseLayout>) {
    if hot.len() >= LAYOUT_GENERATION_CAPACITY {
        *cold = std::mem::take(hot);
    }
    hot.insert(key, value);
}

fn promote_layout(key: LayoutKey) -> Option<Rc<ProseLayout>> {
    LAYOUTS.with_borrow_mut(|(hot, cold)| {
        if let Some(found) = hot.get(&key) {
            return Some(Rc::clone(found));
        }
        let found = cold.remove(&key)?;
        insert_layout(hot, cold, key, Rc::clone(&found));
        Some(found)
    })
}

pub(crate) fn keep_stream_layout(text: &str, width: f32, revision: u64, surface: Surface) {
    promote_layout(layout_key(text, width, revision, surface));
}

pub(crate) fn cached_layout(measurer: &dyn TextMeasurer, text: &str, width: f32, surface: Surface) -> Rc<ProseLayout> {
    let key = layout_key(text, width, measurer.measurement_revision(), surface);
    promote_layout(key).unwrap_or_else(|| {
        let built = Rc::new(layout(measurer, text, width, surface));
        LAYOUTS.with_borrow_mut(|(hot, cold)| insert_layout(hot, cold, key, Rc::clone(&built)));
        built
    })
}

struct LayoutWidth(f32);

impl TextMeasurer for LayoutWidth {
    fn measure_width(&self, _: &str, _: f32, _: bool, _: FontWeight) -> f32 { self.0 }
}

/// Paints a reply at `(x, y)` and returns its bottom. `caret` is the streaming caret alpha.
#[allow(clippy::too_many_arguments)]
pub(crate) fn render(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    text: &str,
    x: f32,
    y: f32,
    width: f32,
    caret: Option<f32>,
    surface: Surface,
) -> f32 {
    let layout = cached_layout(measurer, text, width, surface);
    paint(scene, pal, &layout, x, y);
    if let Some(alpha) = caret {
        let line_height = surface.body().line_height;
        let (cx, cy, h) = layout
            .caret
            .unwrap_or((0.0, layout.height.max(1.0) - line_height, line_height));
        scene.fill_rect(Rect::new(x + cx + 1.0, y + cy + (h - 17.0) * 0.5, 2.0, 17.0), pal.progress.faded(alpha), crate::tokens::capsule_radius(2.0));
    }
    y + layout.height
}

fn paint(scene: &mut SceneBuilder, pal: &Palette2026, layout: &ProseLayout, ox: f32, oy: f32) {
    paint_items(scene, pal, &layout.items, &layout.tables, ox, oy, None);
}

fn paint_items(scene: &mut SceneBuilder, pal: &Palette2026, items: &[Item], tables: &[(Rect, String)], ox: f32, oy: f32, window: Option<(f32, f32)>) {
    let mono = TypeRole::Mono.metrics();
    for (rect, source) in tables {
        if let Some((t, b)) = window && (rect.bottom() < t || rect.y > b) { continue; }
        let z = scene.hit_count();
        scene.push_context(Rect::new(rect.x + ox, rect.y + oy, rect.w, rect.h), ContextKind::Table, source.as_str(), z);
    }
    for item in items {
        if let Some((t, b)) = window {
            let (it, ib) = match item {
                Item::Text { y, h, .. } => (*y, y + h),
                Item::Fill { rect, .. } | Item::Stroke { rect, .. } | Item::Code { rect, .. } | Item::Check { rect, .. } => (rect.y, rect.bottom()),
            };
            if ib < t || it > b { continue; }
        }
        match item {
            Item::Fill { rect, role, radius } => {
                scene.fill_rect(Rect::new(rect.x + ox, rect.y + oy, rect.w, rect.h), role.color(pal), *radius);
            }
            Item::Stroke { rect, role, radius } => {
                scene.stroke_rect(Rect::new(rect.x + ox, rect.y + oy, rect.w, rect.h), role.color(pal), HAIRLINE, *radius, false);
            }
            Item::Check { rect, checked } => {
                let r = Rect::new(rect.x + ox, rect.y + oy, rect.w, rect.h);
                if *checked {
                    scene.fill_rect(r, pal.active, crate::tokens::R_CHIP - 3.0);
                    scene.icon(IconId::Check, Rect::new(r.x + 1.5, r.y + 1.5, r.w - 3.0, r.h - 3.0), vf_gpui::theme::Color::rgb(255, 255, 255), 1.8);
                } else {
                    scene.stroke_rect(r, pal.line3, 1.2, crate::tokens::R_CHIP - 3.0, false);
                }
            }
            Item::Text { x, y, h, spans, after } => {
                let start = scene.selectable_len();
                let lx = x + ox;
                let ly = y + oy;
                if spans.is_empty() {
                    scene.record_selectable_text(
                        Rect::new(lx, ly, 0.0, *h), "", &LayoutWidth(0.0), TypeRole::Prose.metrics(), FontWeight::Regular,
                    );
                }
                for span in spans {
                    let sx = lx + span.dx;
                    let color = span.role.color(pal);
                    let (offset, ink, weight) = if span.style.mention {
                        let bh = 20.0_f32.min(*h);
                        let pill_r = Rect::new(sx, ly + (h - bh) * 0.5, span.width, bh);
                        scene.fill_rect(pill_r, pal.sel, R_CHIP - 2.0);
                        if let Some(rest) = span.text.strip_prefix('@') && rest != "diff" {
                            let target = rest.split(":L").next().unwrap_or(rest);
                            if !target.is_empty() { hit(scene, pill_r, "topbar:changes", target.to_owned()); }
                        }
                        (CODE_INSET, pal.fg1, FontWeight::Regular)
                    } else if span.style.code {
                        let bh = (span.size + 6.0).min(*h);
                        scene.fill_rect(Rect::new(sx, ly + (h - bh) * 0.5, span.width, bh), Role::CodeBg.color(pal), R_CHIP - 2.0);
                        (CODE_INSET, pal.fg1, FontWeight::Regular)
                    } else {
                        (0.0, color, span.weight)
                    };
                    let metrics = TypeMetrics { size: span.size, line_height: *h, mono: span.mono };
                    scene.selectable_text(Rect::new(sx + offset, ly, 0.0, *h), &span.text, ink,
                        &LayoutWidth(span.text_width), metrics, weight, span.style.italic && !span.style.code && !span.style.mention, None);
                    let text_w = span.trimmed_width;
                    if span.style.strike {
                        let sy = ly + h * 0.5 + 0.5;
                        scene.line(sx, sy, sx + text_w, sy, color, HAIRLINE);
                    }
                    if let Some(url) = &span.link {
                        let uy = ly + h * 0.5 + span.size * 0.5;
                        scene.line(sx, uy, sx + text_w, uy, color.faded(0.45), HAIRLINE);
                        hit(scene, Rect::new(sx, ly, span.width, *h), "prose:link", url.as_str());
                    }
                }
                scene.selectable_break(start, after.clone());
            }
            Item::Code { rect, lang, source, segments } => {
                let card = Rect::new(rect.x + ox, rect.y + oy, rect.w, rect.h);
                let z = scene.hit_count();
                scene.push_context(card, ContextKind::Code, source.as_str(), z);
                scene.fill_rect(card, pal.well, R_CHIP);
                scene.stroke_rect(card, pal.line, HAIRLINE, R_CHIP, false);
                let meta = TypeRole::mono_meta();
                if !lang.is_empty() {
                    scene.text(card.x + 12.0, card.y + 5.0, lang.as_str(), pal.fg3, meta.size, meta.line_height, true, FontWeight::Regular, false, None);
                }
                let copy = Rect::new(card.right() - 30.0, card.y + 3.0, 24.0, 20.0);
                scene.icon(IconId::Copy, Rect::new(copy.x + 5.0, copy.y + 3.0, 14.0, 14.0), pal.fg3, ICON_STROKE);
                hit(scene, copy, "prose:copy_code", source.as_str());
                scene.push_clip(Rect::new(card.x + 1.0, card.y + CODE_HEAD_H, card.w - 2.0, card.h - CODE_HEAD_H - 1.0));
                let (lo, hi) = if let Some((t, b)) = window {
                    let lo = ((t - rect.y - CODE_HEAD_H) / CODE_LINE_H).floor().max(0.0) as usize;
                    let hi = ((b - rect.y - CODE_HEAD_H) / CODE_LINE_H).ceil().max(0.0) as usize;
                    (lo.min(segments.len()), hi.min(segments.len()))
                } else { (0, segments.len()) };
                for (idx, line) in segments.iter().enumerate().take(hi).skip(lo) {
                    let ly = card.y + CODE_HEAD_H + (idx as f32) * CODE_LINE_H;
                    let mut tx = card.x + 12.0;
                    let start = scene.selectable_len();
                    for seg in line {
                        scene.selectable_text(Rect::new(tx, ly, 0.0, CODE_LINE_H), &seg.text,
                            syntax_color(seg.kind, pal), &LayoutWidth(seg.width), mono, FontWeight::Regular, false, None);
                        tx += seg.width;
                    }
                    if line.is_empty() {
                        scene.record_selectable_text(Rect::new(tx, ly, 0.0, CODE_LINE_H), "", &LayoutWidth(0.0), mono, FontWeight::Regular);
                    }
                    scene.selectable_break(start, if idx + 1 == segments.len() { SpanBreak::Block } else { SpanBreak::Line });
                }
                scene.pop_clip();
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ProseClip { pub height: f32, pub hidden_lines: usize }

fn clip_metrics(layout: &ProseLayout, surface: Surface, max_lines: Option<usize>) -> ProseClip {
    let Some(max) = max_lines else { return ProseClip { height: layout.height, hidden_lines: 0 }; };
    let (base_h, cap_h) = (surface.body().line_height, max as f32 * surface.body().line_height);
    if layout.height <= cap_h + 1.5 * base_h { return ProseClip { height: layout.height, hidden_lines: 0 }; }
    let mut best = 0.0_f32;
    for item in &layout.items {
        match item {
            Item::Text { y, h, .. } if y + h <= cap_h + 0.5 => best = best.max(y + h),
            Item::Code { rect, .. } | Item::Fill { rect, .. } | Item::Stroke { rect, .. } | Item::Check { rect, .. } if rect.bottom() <= cap_h + 0.5 => best = best.max(rect.bottom()),
            Item::Code { rect, segments, .. } if rect.y + CODE_HEAD_H < cap_h => {
                let vis = ((cap_h - rect.y - CODE_HEAD_H) / CODE_LINE_H).floor().max(0.0) as usize;
                best = best.max(rect.y + CODE_HEAD_H + vis.min(segments.len()) as f32 * CODE_LINE_H);
            }
            _ => {}
        }
    }
    let height = if best > 0.0 { best } else { cap_h.min(layout.height) };
    ProseClip { height, hidden_lines: ((layout.height - height) / base_h).ceil().max(1.0) as usize }
}
pub(crate) fn measure_clipped(m: &dyn TextMeasurer, text: &str, w: f32, s: Surface, max: Option<usize>) -> ProseClip {
    clip_metrics(&cached_layout(m, text, w, s), s, max)
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn render_clipped(scene: &mut SceneBuilder, pal: &Palette2026, m: &dyn TextMeasurer, text: &str, x: f32, y: f32, w: f32, s: Surface, max: Option<usize>) -> ProseClip {
    let layout = cached_layout(m, text, w, s);
    let clip = clip_metrics(&layout, s, max);
    if clip.hidden_lines > 0 {
        scene.push_clip(Rect::new(x, y, w, clip.height));
        paint_items(scene, pal, &layout.items, &layout.tables, x, y, Some((0.0, clip.height)));
        scene.pop_clip();
    } else { paint(scene, pal, &layout, x, y); }
    clip
}

const STREAM_CODE_CHUNK: usize = 64;

#[derive(Clone, Debug, PartialEq)]
struct OpenFence { fence: String, language: String, item: usize, block: usize, lines: usize, src_len: usize }

/// Incremental streaming Markdown layout cache. Freezes committed blocks at blank lines outside
/// fences and every 64 lines inside unclosed code fences, with O(log B + viewport) windowed paint.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct ProseStreamCache {
    width_bits: u32, measurer_rev: u64, surface: Option<Surface>,
    committed_bytes: usize, total_bytes: usize, committed_hash: u64, tail_hash: u64,
    committed_h: f32, committed_kind: BlockKind, committed_last_text: Option<usize>,
    committed_items: Vec<Item>, committed_tables: Vec<(Rect, String)>, committed_blocks: Vec<(f32, f32, Range<usize>)>,
    open_fence: Option<OpenFence>,
    tail_items: Vec<Item>, tail_tables: Vec<(Rect, String)>, tail_blocks: Vec<(f32, f32, Range<usize>)>,
    pub(crate) height: f32,
}

fn hash_bytes(bytes: &[u8]) -> u64 { let mut h = DefaultHasher::new(); bytes.hash(&mut h); h.finish() }
fn is_closing_fence(line: &str, fence: &str) -> bool {
    let t = line.trim_start();
    t.starts_with(fence) && t.trim_start_matches(fence.chars().next().unwrap_or('`')).trim().is_empty()
}

impl ProseStreamCache {
    fn patch_item_break(&mut self, next: Option<&Block>) {
        if matches!(self.committed_kind, BlockKind::Item | BlockKind::OpenPara)
            && let Some(Item::Text { after, .. }) = self.committed_last_text.and_then(|i| self.committed_items.get_mut(i))
        {
            let cont = (self.committed_kind == BlockKind::Item && matches!(next, Some(Block::Item { .. })))
                || (self.committed_kind == BlockKind::OpenPara && matches!(next, Some(Block::Para(_))));
            *after = if cont { SpanBreak::Line } else { SpanBreak::Block };
        }
    }

    fn commit_blocks(&mut self, chunk: &str, width: f32, surface: Surface, measurer: &dyn TextMeasurer) {
        let blocks = parse_blocks(chunk);
        if blocks.is_empty() { return; }
        self.patch_item_break(blocks.first());
        let base = self.committed_items.len();
        let mut ctx = Ctx { measurer, surface, out: ProseLayout::default(), block_spans: Vec::new() };
        self.committed_h = ctx.blocks_from(&blocks, 0.0, self.committed_h, width, surface.base_role(), self.committed_kind, true);
        self.committed_kind = blocks.last().map_or(self.committed_kind, BlockKind::of);
        self.committed_items.extend(ctx.out.items);
        self.committed_tables.extend(ctx.out.tables);
        self.committed_blocks.extend(ctx.block_spans.into_iter().map(|(t, b, r)| (t, b, (base + r.start)..(base + r.end))));
        self.committed_last_text = self.committed_items.iter().rposition(|it| matches!(it, Item::Text { .. }));
    }

    fn append_code(&mut self, lines: &[&str], measurer: &dyn TextMeasurer, commit: bool) {
        let Some(f) = self.open_fence.as_mut() else { return };
        let Some(Item::Code { rect, source, segments, .. }) = self.committed_items.get_mut(f.item) else { return };
        for raw in lines {
            let line = raw.replace('\t', "    ");
            if !segments.is_empty() { source.push('\n'); }
            source.push_str(&line);
            segments.push(highlight_code_line(measurer, &f.language, &line));
        }
        rect.h = CODE_HEAD_H + CODE_PAD_Y + (segments.len().max(1) as f32) * CODE_LINE_H;
        let bot = rect.bottom();
        if let Some(span) = self.committed_blocks.get_mut(f.block) { span.1 = bot; }
        if commit { f.lines = segments.len(); f.src_len = source.len(); self.committed_h = bot; }
        self.height = bot.max(1.0);
    }

    fn finish_open_fence(&mut self, text: &str, lines: &[(&str, usize)], measurer: &dyn TextMeasurer) {
        let n = (lines.len() / STREAM_CODE_CHUNK) * STREAM_CODE_CHUNK;
        if n > 0 {
            let ls: Vec<&str> = lines[..n].iter().map(|(l, _)| *l).collect();
            self.append_code(&ls, measurer, true);
            self.committed_bytes += lines[n - 1].1;
        }
        let rem: Vec<&str> = text[self.committed_bytes..].split('\n').map(|l| l.trim_end_matches('\r')).collect();
        self.append_code(&rem, measurer, false);
        self.tail_items.clear(); self.tail_tables.clear(); self.tail_blocks.clear();
        self.finish_hashes(text.as_bytes());
    }

    fn finish_hashes(&mut self, bytes: &[u8]) {
        self.total_bytes = bytes.len();
        self.committed_hash = crate::stream::sample_hash(&bytes[..self.committed_bytes]);
        self.tail_hash = hash_bytes(&bytes[self.committed_bytes..]);
    }

    pub(crate) fn update(&mut self, text: &str, width: f32, surface: Surface, measurer: &dyn TextMeasurer) {
        let (w_bits, m_rev, bytes) = (width.to_bits(), measurer.measurement_revision(), text.as_bytes());
        let ok = self.width_bits == w_bits && self.measurer_rev == m_rev && self.surface == Some(surface)
            && self.committed_bytes <= bytes.len() && text.is_char_boundary(self.committed_bytes)
            && crate::stream::sample_hash(&bytes[..self.committed_bytes]) == self.committed_hash;
        if ok && self.total_bytes == bytes.len() && hash_bytes(&bytes[self.committed_bytes..]) == self.tail_hash { return; }
        if !ok || bytes.len() < self.total_bytes {
            *self = Self { width_bits: w_bits, measurer_rev: m_rev, surface: Some(surface), ..Self::default() };
        }
        if let Some(f) = self.open_fence.as_ref() && let Some(Item::Code { source, segments, .. }) = self.committed_items.get_mut(f.item) {
            segments.truncate(f.lines); source.truncate(f.src_len);
        }
        if let Some(fence) = self.open_fence.as_ref().map(|f| f.fence.clone()) {
            let (tail, mut pos, mut lines, mut closed) = (&text[self.committed_bytes..], 0, Vec::new(), None);
            while pos < tail.len() {
                let nl = tail[pos..].find('\n');
                let (end, next) = nl.map_or((tail.len(), tail.len()), |o| (pos + o, pos + o + 1));
                let line = tail[pos..end].trim_end_matches('\r');
                if is_closing_fence(line, &fence) { closed = Some(next); break; }
                if nl.is_some() { lines.push((line, next)); }
                pos = next;
            }
            if let Some(next) = closed {
                let ls: Vec<&str> = lines.iter().map(|(l, _)| *l).collect();
                self.append_code(&ls, measurer, true);
                self.committed_bytes += next; self.open_fence = None;
            } else { self.finish_open_fence(text, &lines, measurer); return; }
        }
        let tail = &text[self.committed_bytes..];
        let (mut pos, mut fence, mut f_lines, mut blank_end, mut non_blank) = (0, None::<(String, String, usize)>, Vec::new(), 0, false);
        let (mut para_end, mut plain_ok) = (0, self.committed_kind != BlockKind::Item);
        while pos < tail.len() {
            let nl = tail[pos..].find('\n');
            let (end, next) = nl.map_or((tail.len(), tail.len()), |o| (pos + o, pos + o + 1));
            let line = tail[pos..end].trim_end_matches('\r');
            if let Some((ref f, _, _)) = fence {
                if is_closing_fence(line, f) { fence = None; f_lines.clear(); } else if nl.is_some() { f_lines.push((line, next)); }
            } else if let Some((f, lang)) = opening_fence(line) {
                non_blank = true; plain_ok = false;
                if nl.is_some() { fence = Some((f, lang.to_owned(), pos)); f_lines.clear(); }
            } else if line.trim().is_empty() {
                if nl.is_some() && (non_blank || self.committed_kind == BlockKind::OpenPara) { blank_end = next; }
                plain_ok = false;
            } else {
                non_blank = true;
                if plain_ok && nl.is_some() && !line.contains('|') && heading(line).is_none() && !is_rule(line) && !line.trim_start().starts_with('>') && list_item(line).is_none() {
                    para_end = next;
                } else { plain_ok = false; }
            }
            pos = next;
        }
        if let Some((f, lang, start)) = fence && f_lines.len() >= STREAM_CODE_CHUNK {
            if start > 0 { self.commit_blocks(&tail[..start], width, surface, measurer); }
            let gap = match self.committed_kind { BlockKind::None => 0.0, BlockKind::Heading => 6.0, _ => surface.block_gap() };
            let y_top = self.committed_h + gap;
            let (item, block) = (self.committed_items.len(), self.committed_blocks.len());
            self.committed_items.push(Item::Code { rect: Rect::new(0.0, y_top, width, CODE_HEAD_H + CODE_PAD_Y + CODE_LINE_H), lang: lang.clone(), source: String::new(), segments: Vec::new() });
            self.committed_blocks.push((y_top, y_top, item..(item + 1)));
            self.committed_kind = BlockKind::Other; self.committed_last_text = None;
            self.open_fence = Some(OpenFence { fence: f, language: lang_from_path(&format!("x.{lang}")).to_owned(), item, block, lines: 0, src_len: 0 });
            self.finish_open_fence(text, &f_lines, measurer);
            return;
        }
        if blank_end > 0 {
            self.commit_blocks(&tail[..blank_end], width, surface, measurer);
            if self.committed_kind == BlockKind::OpenPara { self.patch_item_break(None); self.committed_kind = BlockKind::Other; }
            self.committed_bytes += blank_end;
        } else if para_end > 0 {
            self.commit_blocks(&tail[..para_end], width, surface, measurer);
            self.committed_kind = BlockKind::OpenPara;
            self.committed_bytes += para_end;
        }
        let tail_blocks = parse_blocks(&text[self.committed_bytes..]);
        self.patch_item_break(tail_blocks.first());
        let mut ctx = Ctx { measurer, surface, out: ProseLayout::default(), block_spans: Vec::new() };
        let bot = ctx.blocks_from(&tail_blocks, 0.0, self.committed_h, width, surface.base_role(), self.committed_kind, true);
        self.tail_items = ctx.out.items; self.tail_tables = ctx.out.tables; self.tail_blocks = ctx.block_spans;
        self.height = bot.max(if self.committed_items.is_empty() && tail_blocks.is_empty() { 0.0 } else { 1.0 });
        self.finish_hashes(bytes);
    }

    pub(crate) fn paint_window(&self, scene: &mut SceneBuilder, pal: &Palette2026, ox: f32, oy: f32, offset_px: f32, view_h: f32) {
        let win = (offset_px, offset_px + view_h);
        for (items, tables, blocks) in [(&self.committed_items, &self.committed_tables, &self.committed_blocks), (&self.tail_items, &self.tail_tables, &self.tail_blocks)] {
            for (rect, source) in tables {
                if rect.bottom() >= win.0 && rect.y <= win.1 {
                    let z = scene.hit_count();
                    scene.push_context(Rect::new(rect.x + ox, rect.y + oy, rect.w, rect.h), ContextKind::Table, source.as_str(), z);
                }
            }
            let first = blocks.partition_point(|b| b.1 < win.0);
            for (top, _, range) in &blocks[first..] {
                if *top > win.1 { break; }
                paint_items(scene, pal, &items[range.clone()], &[], ox, oy, Some(win));
            }
        }
    }
    #[cfg(test)]
    pub(crate) fn to_layout(&self) -> ProseLayout {
        let (mut items, mut tables) = (self.committed_items.clone(), self.committed_tables.clone());
        items.extend(self.tail_items.iter().cloned()); tables.extend(self.tail_tables.iter().cloned());
        ProseLayout { height: self.height, items, caret: None, tables }
    }
}

/// The visible text of a reply, in reading order, for tests and accessibility checks.
#[cfg(test)]
fn visible_text(layout: &ProseLayout) -> Vec<String> {
    layout
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Text { spans, .. } => Some(spans.iter().map(|s| s.text.as_str()).collect::<String>()),
            Item::Code { source, .. } => Some(source.clone()),
            _ => None,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use vf_gpui::text::CachedTextMeasurer;

    #[test]
    fn table_selection_preserves_empty_cells_and_row_breaks() {
        let text = "| A | B | C |\n|---|---|---|\n| 甲 | | |\n| | beta | 丙 |\n| last | |\n\nAfter.";
        let mut scene = SceneBuilder::new(800.0, 600.0, 1.0);
        let measurer = CachedTextMeasurer::new();
        let pal = Palette2026::for_mode(vf_gpui::theme::ThemeMode::Light);
        scene.begin_selectable_text();
        render(&mut scene, &pal, &measurer, text, 0.0, 0.0, 600.0, None, Surface::Stream);
        let mut selection = vf_gpui::selection::SelectionIndex::new();
        selection.set_spans(scene.take_selectable_text());
        selection.select_all();
        assert_eq!(selection.selected_text(), "A\tB\tC\n甲\t\t\n\tbeta\t丙\nlast\t\t\n\nAfter.");
    }

    fn styles(src: &str) -> Vec<(String, Style, Option<String>)> {
        parse_inline(src)
            .into_iter()
            .map(|p| (p.text, p.style, p.link))
            .collect()
    }

    fn st(bold: bool, italic: bool, strike: bool, code: bool) -> Style {
        Style { bold, italic, strike, code, mention: false }
    }

    #[test]
    fn inline_styles_parse_and_leave_unpaired_markers_as_text() {
        let plain = Style::default();
        let cases: Vec<(&str, Vec<(&str, Style, Option<&str>)>)> = vec![
            ("**bash** ok", vec![("bash", st(true, false, false, false), None), (" ok", plain, None)]),
            ("__b__ *i* _j_ ~~s~~", vec![
                ("b", st(true, false, false, false), None),
                (" ", plain, None),
                ("i", st(false, true, false, false), None),
                (" ", plain, None),
                ("j", st(false, true, false, false), None),
                (" ", plain, None),
                ("s", st(false, false, true, false), None),
            ]),
            ("tmp_tool_test.txt", vec![("tmp_tool_test.txt", plain, None)]),
            ("`a|b` and `` x`y ``", vec![
                ("a|b", st(false, false, false, true), None),
                (" and ", plain, None),
                ("x`y", st(false, false, false, true), None),
            ]),
            ("[docs](https://example.com/a) x", vec![("docs", plain, Some("https://example.com/a")), (" x", plain, None)]),
            ("see https://example.com/x.", vec![("see ", plain, None), ("https://example.com/x", plain, Some("https://example.com/x")), (".", plain, None)]),
            ("**unclosed and * lone", vec![("**unclosed and * lone", plain, None)]),
            ("***both***", vec![("both", st(true, true, false, false), None)]),
            ("**粗体`code`**", vec![("粗体", st(true, false, false, false), None), ("code", st(true, false, false, true), None)]),
            ("\\*not\\*", vec![("*not*", plain, None)]),
            ("2 * 3 * 4", vec![("2 * 3 * 4", plain, None)]),
        ];
        for (src, want) in cases {
            let want: Vec<(String, Style, Option<String>)> = want
                .into_iter()
                .map(|(t, s, l)| (t.to_owned(), s, l.map(ToOwned::to_owned)))
                .collect();
            assert_eq!(styles(src), want, "{src}");
        }
    }

    #[test]
    fn blocks_parse_tables_headings_lists_quotes_code_and_rules() {
        let text = "# Title\n\n| 工具 | 状态 | 说明 |\n|------|:---:|-----:|\n| **bash** | ✅ 正常 | 执行了 `pwd`、`ls` |\n| **read** | ✅ | a \\| b |\n\n- one\n  - nested\n1. first\n2) second\n- [x] done\n\n> quoted **text**\n\n```rust\nfn main() {}\n```\n---\nplain\nnext line";
        let blocks = parse_blocks(text);
        assert_eq!(blocks[0], Block::Heading(1, "Title".to_owned()));
        let Block::Table { header, align, rows } = &blocks[1] else { panic!("table: {:?}", blocks[1]) };
        assert_eq!(header, &vec!["工具".to_owned(), "状态".to_owned(), "说明".to_owned()]);
        assert_eq!(align, &vec![Align::Left, Align::Center, Align::Right]);
        assert_eq!(rows[0][2], "执行了 `pwd`、`ls`");
        assert_eq!(rows[1][2], "a | b");
        assert_eq!(table_markdown(header, align, &rows[1..]),
            "| 工具 | 状态 | 说明 |\n| --- | :---: | ---: |\n| **read** | ✅ | a \\| b |", "Copy table round-trips the source");
        assert!(matches!(&blocks[2], Block::Item { level: 0, marker: Marker::Bullet, .. }));
        assert!(matches!(&blocks[3], Block::Item { level: 1, marker: Marker::Bullet, .. }));
        assert!(matches!(&blocks[4], Block::Item { marker: Marker::Number(n), .. } if n == "1."));
        assert!(matches!(&blocks[5], Block::Item { marker: Marker::Number(n), .. } if n == "2."));
        assert!(matches!(&blocks[6], Block::Item { marker: Marker::Task(true), .. }));
        assert_eq!(blocks[7], Block::Quote("quoted **text**".to_owned()));
        assert_eq!(blocks[8], Block::Code { lang: "rust".to_owned(), lines: vec!["fn main() {}".to_owned()] });
        assert_eq!(blocks[9], Block::Rule);
        assert_eq!(blocks[10], Block::Para(vec!["plain".to_owned(), "next line".to_owned()]));
    }

    #[test]
    fn layout_hides_markers_and_keeps_every_line_inside_the_width() {
        let measurer = CachedTextMeasurer::new();
        let long = "中文没有空格也要逐字折行".repeat(12);
        let text = format!(
            "## 结果\n\n| 工具 | 状态 | 说明 |\n|------|------|------|\n| **bash** | ✅ 正常 | {long} |\n| **set_title** | ✅ 正常 | 已将本会话标题设为\"工具试用测试\" |\n\n- **加粗** 列表项 {long}\n\n> 引用 {long}\n\n```sh\nls -la\n```"
        );
        for width in [260.0, 420.0, 680.0] {
            let layout = layout(&measurer, &text, width, Surface::Stream);
            let shown = visible_text(&layout).join("\n");
            assert!(!shown.contains("**"), "bold markers leak at {width}: {shown}");
            assert!(!shown.contains("|---"), "table separator leaks at {width}");
            assert!(!shown.contains("## "), "heading marker leaks at {width}");
            assert!(shown.contains("bash") && shown.contains("ls -la"));
            for item in &layout.items {
                match item {
                    Item::Text { x, spans, .. } => {
                        let right = x + spans.iter().map(|s| s.width).sum::<f32>();
                        assert!(right <= width + 0.5, "text ends at {right} past {width}: {spans:?}");
                    }
                    Item::Fill { rect, .. } | Item::Stroke { rect, .. } | Item::Code { rect, .. } => {
                        assert!(rect.x + rect.w <= width + 0.5, "{item:?} past {width}");
                    }
                    Item::Check { .. } => {}
                }
            }
            let bold = layout.items.iter().any(|item| {
                matches!(item, Item::Text { spans, .. } if spans.iter().any(|s| s.text == "bash" && s.weight == FontWeight::Semibold))
            });
            assert!(bold, "table cell keeps its bold run");
        }
    }

    #[test]
    fn every_prefix_of_a_streamed_reply_lays_out() {
        // A table header whose separator has fewer cells while it streams is a paragraph.
        let text = "| a | b | c |\n|---|:-:|\n\n**x** `y` [z](https://e.com) ~~w~~\n> q\n- [ ] t\n```\ncode";
        let measurer = CachedTextMeasurer::new();
        for end in (0..=text.len()).filter(|i| text.is_char_boundary(*i)) {
            let layout = layout(&measurer, &text[..end], 300.0, Surface::Stream);
            assert!(layout.height.is_finite());
        }
    }

    #[test]
    fn heading_sizes_follow_the_surface_and_keep_their_weight() {
        let measurer = CachedTextMeasurer::new();
        let markdown = "# One\n## Two\n### Three\n#### Four\n##### Five\n###### Six";
        for (surface, expected) in [
            (Surface::Stream, [18.0, 16.0, 15.0, 15.0, 15.0, 15.0]),
            (Surface::Card, [16.0, 15.0, 15.0, 15.0, 15.0, 15.0]),
        ] {
            let layout = cached_layout(&measurer, markdown, 346.0, surface);
            let mut headings = layout.items.iter().filter_map(|item| match item {
                Item::Text { spans, .. } => spans.first(),
                _ => None,
            });
            for size in expected {
                let heading = headings.next().expect("heading");
                assert_eq!(heading.size, size);
                assert_eq!(heading.weight, FontWeight::Semibold);
            }
            assert!(headings.next().is_none());
        }
    }

    #[test]
    fn cached_layout_reuses_the_same_text_and_width() {
        let measurer = CachedTextMeasurer::new();
        let a = cached_layout(&measurer, "**x** y", 300.0, Surface::Stream);
        let b = cached_layout(&measurer, "**x** y", 300.0, Surface::Stream);
        assert!(Rc::ptr_eq(&a, &b));
        let c = cached_layout(&measurer, "**x** y", 301.0, Surface::Stream);
        assert!(!Rc::ptr_eq(&a, &c));
    }

    #[test]
    fn column_widths_fit_the_available_width() {
        assert_eq!(column_widths(&[50.0, 60.0], &[20.0, 20.0], 200.0), vec![50.0, 60.0]);
        let w = column_widths(&[300.0, 100.0], &[40.0, 40.0], 200.0);
        assert!((w.iter().sum::<f32>() - 200.0).abs() < 0.01);
        assert!(w.iter().all(|c| *c >= 40.0));
        // Short columns keep their natural width, the long one wraps.
        let w = column_widths(&[60.0, 80.0, 900.0], &[40.0, 30.0, 40.0], 500.0);
        assert_eq!(&w[..2], &[60.0, 80.0]);
        assert!((w[2] - 360.0).abs() < 0.01);
    }
}
