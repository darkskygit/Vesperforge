use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{
    FontWeight, GlassTier, HitHoverStyle, ICON_STROKE, IconId, PathData, SceneBuilder,
};
use vf_gpui::text::TextMeasurer;

use crate::launchpad::ModelResidency;
use vf_harness_proto::search::{SearchHitKind, SearchHitView, SearchIndexStatus, SearchResponse};
use vf_harness_proto::tree::NodeKind;

use crate::tokens::{
    NARROW_BREAKPOINT, PALETTE_TOP, PALETTE_W, Palette2026, R_DECK, R_DECK_BTN, RectExt, TypeRole,
    format_relative_time, truncate_end,
};
use crate::ui::{Keycaps, block_hits, hit, hit_styled};

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum PaletteGroup {
    Models,
    Commands,
    Files,
    Sessions,
    Branches,
    Members,
    Messages,
}

impl PaletteGroup {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Models => "Models",
            Self::Commands => "Commands",
            Self::Files => "Files",
            Self::Sessions => "Sessions",
            Self::Branches => "Branches",
            Self::Members => "Members",
            Self::Messages => "Messages",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct PaletteItem {
    pub group: PaletteGroup,
    pub title: String,
    pub tag: Option<String>,
    pub residency: Option<ModelResidency>,
    pub right_meta: Option<String>,
    pub action: String,
    pub payload: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PaletteMatch {
    pub item: PaletteItem,
    pub match_indices: Vec<usize>,
    pub score: i32,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum PrefixScope {
    Commands,
    Models,
    Mentions,
}

impl PrefixScope {
    fn includes(self, group: PaletteGroup) -> bool {
        match self {
            Self::Commands => group == PaletteGroup::Commands,
            Self::Models => group == PaletteGroup::Models,
            Self::Mentions => matches!(group, PaletteGroup::Files | PaletteGroup::Members),
        }
    }
}

/// Fuzzy-matches `items` against `query` (supporting prefix filters `/`, `@`, `:`).
pub fn filter_palette_items(items: &[PaletteItem], raw_query: &str) -> Vec<PaletteMatch> {
    let trimmed = raw_query.trim();
    let (group_filter, needle) = if let Some(rest) = trimmed.strip_prefix('/') {
        (Some(PrefixScope::Commands), rest.trim())
    } else if let Some(rest) = trimmed.strip_prefix(':') {
        (Some(PrefixScope::Models), rest.trim())
    } else if let Some(rest) = trimmed.strip_prefix('@') {
        (Some(PrefixScope::Mentions), rest.trim())
    } else {
        (None, trimmed)
    };

    let mut out = Vec::new();
    for item in items {
        if let Some(gf) = group_filter
            && !gf.includes(item.group)
        {
            continue;
        }
        if needle.is_empty() {
            out.push(PaletteMatch {
                item: item.clone(),
                match_indices: Vec::new(),
                score: 0,
            });
            continue;
        }
        if let Some((score, indices)) = fuzzy_score(&item.title, needle) {
            out.push(PaletteMatch {
                item: item.clone(),
                match_indices: indices,
                score,
            });
        } else if let Some(tag) = &item.tag
            && let Some((score, _)) = fuzzy_score(tag, needle)
        {
            out.push(PaletteMatch {
                item: item.clone(),
                match_indices: Vec::new(),
                score: score - 10,
            });
        }
    }
    out.sort_by(|a, b| a.item.group.cmp(&b.item.group).then_with(|| b.score.cmp(&a.score)));
    out
}

fn fuzzy_score(haystack: &str, needle: &str) -> Option<(i32, Vec<usize>)> {
    let h_chars: Vec<char> = haystack.chars().collect();
    let n_chars: Vec<char> = needle.chars().flat_map(char::to_lowercase).collect();
    if n_chars.is_empty() {
        return Some((0, Vec::new()));
    }
    let mut indices = Vec::with_capacity(n_chars.len());
    let mut hi = 0;
    let mut score = 0_i32;
    let mut prev_match: Option<usize> = None;

    for &nc in &n_chars {
        let mut found = false;
        while hi < h_chars.len() {
            let hc = h_chars.get(hi).copied().unwrap_or('\0');
            let hc_low = hc.to_lowercase().next().unwrap_or(hc);
            if hc_low == nc {
                if prev_match == Some(hi.saturating_sub(1)) {
                    score += 12;
                }
                if hi == 0
                    || h_chars
                        .get(hi.saturating_sub(1))
                        .is_some_and(|p| !p.is_alphanumeric())
                {
                    score += 10;
                }
                score += 4;
                indices.push(hi);
                prev_match = Some(hi);
                hi += 1;
                found = true;
                break;
            }
            hi += 1;
        }
        if !found {
            return None;
        }
    }
    Some((score, indices))
}

/// Time the message search waits after the last keystroke before it asks the server.
pub const MESSAGE_SEARCH_DEBOUNCE_MS: u64 = 120;
/// Height of the read-only preview strip under the list.
pub const PREVIEW_H: f32 = 96.0;
/// Rows the palette shows at most.
const MAX_ROWS: usize = 9;
/// Local rows that stay when message hits share the list.
const LOCAL_ROWS_WITH_MESSAGES: usize = 5;
/// Empty line when nothing matches.
pub const NO_MATCHES: &str = "No matching items";
/// Empty line when nothing matches and the message search could not answer.
pub const SEARCH_UNAVAILABLE: &str = "Message search is unavailable";

/// Whether a palette query asks the message search: no prefix, and two ASCII characters or one
/// other character.
pub fn searches_messages(query: &str) -> bool {
    let q = query.trim();
    if q.starts_with(['/', ':', '@']) {
        return false;
    }
    q.chars().any(|c| !c.is_ascii()) || q.chars().count() >= 2
}

/// The cross-session message search behind the palette. A query waits `MESSAGE_SEARCH_DEBOUNCE_MS`
/// before it goes out. Each request carries a sequence number and only the answer to the newest
/// request is kept, so a slow answer never replaces a newer one.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MessageSearch {
    /// The palette query the search last saw.
    seen: String,
    /// A query waiting to go out, and when it may.
    pending: Option<(String, u64)>,
    /// Sequence number of the newest request.
    sent_seq: u64,
    /// Query of the newest request, while its answer is out.
    in_flight: Option<String>,
    /// The newest answer: its query, the response and the wall clock time it arrived. `None` as
    /// response means the request failed.
    shown: Option<(String, Option<SearchResponse>, u64)>,
}

impl MessageSearch {
    /// Follows the palette query. A query that does not search drops what was shown.
    pub fn follow(&mut self, query: &str, now_ms: u64) {
        if self.seen == query {
            return;
        }
        self.seen = query.to_owned();
        if searches_messages(query) {
            self.pending = Some((query.trim().to_owned(), now_ms.saturating_add(MESSAGE_SEARCH_DEBOUNCE_MS)));
        } else {
            self.pending = None;
            self.in_flight = None;
            self.shown = None;
        }
    }

    /// Forgets everything, as when the palette closes.
    pub fn reset(&mut self) {
        let seq = self.sent_seq;
        *self = Self { sent_seq: seq, ..Self::default() };
    }

    /// The request that is due at `now_ms`: its sequence number and query.
    pub fn take_due(&mut self, now_ms: u64) -> Option<(u64, String)> {
        let (query, at) = self.pending.as_ref()?;
        if now_ms < *at {
            return None;
        }
        let query = query.clone();
        self.pending = None;
        self.sent_seq += 1;
        self.in_flight = Some(query.clone());
        Some((self.sent_seq, query))
    }

    /// Milliseconds until the waiting query goes out.
    pub fn next_timer_ms(&self, now_ms: u64) -> Option<u64> {
        self.pending.as_ref().map(|(_, at)| at.saturating_sub(now_ms).max(1))
    }

    /// Keeps the answer to request `seq` when it is the newest one. `None` means it failed.
    /// `wall_ms` is the wall clock time it arrived, for the relative times of its hits.
    pub fn apply(&mut self, seq: u64, query: &str, response: Option<SearchResponse>, wall_ms: u64) -> bool {
        if seq != self.sent_seq || self.in_flight.as_deref() != Some(query) {
            return false;
        }
        self.in_flight = None;
        self.shown = Some((query.to_owned(), response, wall_ms));
        true
    }

    /// Shows `response` as the answer to `query` with nothing waiting, as a fixture does.
    pub fn show(&mut self, query: &str, response: Option<SearchResponse>, wall_ms: u64) {
        self.seen = query.to_owned();
        self.pending = None;
        self.in_flight = None;
        self.shown = Some((query.trim().to_owned(), response, wall_ms));
    }

    /// Whether the palette shows the indexing spinner: the index is still being built and the
    /// answer has message rows for the spinner to sit beside.
    pub fn indexing(&self) -> bool {
        searches_messages(&self.seen)
            && self.shown.as_ref().is_some_and(|(_, r, _)| {
                r.as_ref().is_some_and(|r| {
                    r.status == SearchIndexStatus::Indexing
                        && r.hits.iter().any(|h| h.kind == SearchHitKind::Node && h.node_id.is_some())
                })
            })
    }

    /// Whether the current query still waits for its answer.
    fn awaiting(&self) -> bool {
        searches_messages(&self.seen)
            && self.shown.as_ref().is_none_or(|(q, _, _)| q != self.seen.trim())
    }
}

/// One row of the palette list.
#[derive(Clone, Debug, PartialEq)]
pub enum PaletteRow {
    Local(PaletteMatch),
    Message(SearchHitView),
}

impl PaletteRow {
    pub fn group(&self) -> PaletteGroup {
        match self {
            Self::Local(m) => m.item.group,
            Self::Message(_) => PaletteGroup::Messages,
        }
    }

    pub fn action(&self) -> &str {
        match self {
            Self::Local(m) => &m.item.action,
            Self::Message(_) => "palette:message",
        }
    }

    pub fn payload(&self) -> String {
        match self {
            Self::Local(m) => m.item.payload.clone(),
            Self::Message(hit) => message_payload(hit),
        }
    }
}

/// `palette:message` payload: the session, the branch and the node of a hit.
pub fn message_payload(hit: &SearchHitView) -> String {
    format!("{}\n{}\n{}", hit.session_uid, hit.branch_id, hit.node_id.unwrap_or_default())
}

/// Parses a `palette:message` payload.
pub fn parse_message_payload(payload: &str) -> Option<(String, String, i64)> {
    let mut parts = payload.split('\n');
    let session = parts.next().filter(|s| !s.is_empty())?;
    let branch = parts.next().filter(|s| !s.is_empty())?;
    let node = parts.next()?.parse().ok()?;
    Some((session.to_owned(), branch.to_owned(), node))
}

/// The rows the palette shows, at most nine, with the state of the message search.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PaletteList {
    pub rows: Vec<PaletteRow>,
    /// The index is still being built: the `Messages` label shows a spinner.
    pub indexing: bool,
    /// The line an empty list shows. `None` while the message search has not answered yet.
    pub empty: Option<&'static str>,
    /// Wall clock time the message hits arrived, for their relative times.
    pub wall_ms: u64,
}

/// Puts the local matches and the message hits into one list. Session title hits join the
/// `Sessions` group once per session. With message hits the local groups keep at most five rows
/// and `Messages` takes the rest, up to nine rows in all.
pub fn compose_palette(mut local: Vec<PaletteMatch>, search: &MessageSearch, query: &str) -> PaletteList {
    let mut messages = Vec::new();
    let mut indexing = false;
    let mut unavailable = false;
    let mut wall_ms = 0;
    if searches_messages(query)
        && let Some((_, answer, wall)) = &search.shown
    {
        wall_ms = *wall;
        match answer {
            Some(resp) if resp.status != SearchIndexStatus::Unavailable => {
                indexing = resp.status == SearchIndexStatus::Indexing;
                for hit in &resp.hits {
                    match hit.kind {
                        SearchHitKind::Node if hit.node_id.is_some() => messages.push(hit.clone()),
                        SearchHitKind::SessionTitle => {
                            let known = local.iter().any(|m| {
                                m.item.group == PaletteGroup::Sessions && m.item.payload == hit.session_uid
                            });
                            if !known {
                                local.push(title_match(hit, wall_ms));
                            }
                        }
                        SearchHitKind::Node => {}
                    }
                }
            }
            _ => unavailable = true,
        }
    }
    local.sort_by_key(|m| m.item.group);
    let local_take = if messages.is_empty() { MAX_ROWS } else { LOCAL_ROWS_WITH_MESSAGES };
    let mut rows: Vec<PaletteRow> = local.into_iter().take(local_take).map(PaletteRow::Local).collect();
    let room = MAX_ROWS - rows.len();
    rows.extend(messages.into_iter().take(room).map(PaletteRow::Message));
    let empty = if !rows.is_empty() || search.awaiting() {
        None
    } else if unavailable {
        Some(SEARCH_UNAVAILABLE)
    } else {
        Some(NO_MATCHES)
    };
    let indexing = indexing && rows.iter().any(|r| matches!(r, PaletteRow::Message(_)));
    PaletteList { rows, indexing, empty, wall_ms }
}

/// A session title hit as a `Sessions` row.
fn title_match(hit: &SearchHitView, now_ms: u64) -> PaletteMatch {
    let title = if hit.session_title.trim().is_empty() { hit.session_uid.clone() } else { hit.session_title.clone() };
    let match_indices = if hit.snippet == title {
        let mut out = Vec::new();
        for (ci, (bi, _)) in title.char_indices().enumerate() {
            if valid_spans(&title, &hit.highlights).iter().any(|&(a, b)| bi >= a && bi < b) {
                out.push(ci);
            }
        }
        out
    } else {
        Vec::new()
    };
    PaletteMatch {
        item: PaletteItem {
            group: PaletteGroup::Sessions,
            title,
            tag: None,
            residency: None,
            right_meta: Some(format_relative_time(hit.updated_ms, now_ms)),
            action: "sessions:open".to_owned(),
            payload: hit.session_uid.clone(),
        },
        match_indices,
        score: 0,
    }
}

/// Keeps the spans of `spans` that lie on character boundaries of `text`, in order and without
/// overlap. The server sends UTF-8 byte offsets, so a span that cuts a character is dropped.
pub fn valid_spans(text: &str, spans: &[[u32; 2]]) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
    let mut sorted: Vec<(usize, usize)> = spans.iter().map(|&[a, b]| (a as usize, b as usize)).collect();
    sorted.sort_unstable();
    for (a, b) in sorted {
        if a >= b || b > text.len() || !text.is_char_boundary(a) || !text.is_char_boundary(b) {
            continue;
        }
        match out.last_mut() {
            Some(last) if a < last.1 => last.1 = last.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

/// Folds line breaks and runs of white space into one space and moves the spans with the text.
pub fn collapse_white_space(text: &str, spans: &[(usize, usize)]) -> (String, Vec<(usize, usize)>) {
    let mut out = String::with_capacity(text.len());
    // New offset of each old byte offset that starts a character, and of the end.
    let mut map = vec![0_usize; text.len() + 1];
    let mut in_space = false;
    for (i, ch) in text.char_indices() {
        if let Some(slot) = map.get_mut(i) {
            *slot = out.len();
        }
        if ch.is_whitespace() {
            if !in_space && !out.is_empty() {
                out.push(' ');
            }
            in_space = true;
        } else {
            out.push(ch);
            in_space = false;
        }
    }
    if let Some(slot) = map.last_mut() {
        *slot = out.len();
    }
    let at = |i: usize| map.get(i).copied().unwrap_or(out.len()).min(out.len());
    let moved = spans
        .iter()
        .map(|&(a, b)| (at(a), at(b)))
        .filter(|(a, b)| a < b)
        .collect();
    (out, moved)
}

/// Draws `text` from `x` with the `spans` in Semibold `strong` and the rest in Regular `color`,
/// cut with an ellipsis at `max_w`. Returns the right edge.
#[allow(clippy::too_many_arguments)]
fn draw_spans(
    scene: &mut SceneBuilder,
    measurer: &dyn TextMeasurer,
    x: f32,
    y: f32,
    text: &str,
    spans: &[(usize, usize)],
    max_w: f32,
    color: vf_gpui::theme::Color,
    strong: vf_gpui::theme::Color,
    size: f32,
    line_h: f32,
) -> f32 {
    let mut pieces: Vec<(&str, bool)> = Vec::new();
    let mut at = 0;
    for &(a, b) in spans {
        if a > at {
            pieces.push((text.get(at..a).unwrap_or(""), false));
        }
        pieces.push((text.get(a..b).unwrap_or(""), true));
        at = b;
    }
    if at < text.len() {
        pieces.push((text.get(at..).unwrap_or(""), false));
    }
    let mut cx = x;
    let right = x + max_w;
    for (piece, bold) in pieces {
        let weight = if bold { FontWeight::Semibold } else { FontWeight::Regular };
        let w = measurer.measure_weighted(piece, size, false, weight);
        let col = if bold { strong } else { color };
        if cx + w <= right {
            scene.text(cx, y, piece, col, size, line_h, false, weight, false, None);
            cx += w;
            continue;
        }
        let cut = truncate_end(measurer, piece, size, false, (right - cx).max(0.0));
        if !cut.is_empty() {
            scene.text(cx, y, &cut, col, size, line_h, false, weight, false, None);
            cx += measurer.measure_weighted(&cut, size, false, weight);
        }
        break;
    }
    cx
}

fn role_icon(kind: Option<NodeKind>) -> IconId {
    match kind {
        Some(NodeKind::User) => IconId::User,
        Some(NodeKind::Assistant) => IconId::Spark,
        Some(NodeKind::Summary | NodeKind::Compaction) => IconId::Handoff,
        _ => IconId::Chat,
    }
}

/// Draws a message hit: the role icon, the excerpt with its matches, the session title and the
/// time. A narrow palette keeps only the time.
fn draw_message_row(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    hit: &SearchHitView,
    row: Rect,
    narrow: bool,
    now_ms: u64,
) {
    let ui_tm = TypeRole::Ui.metrics();
    let meta_tm = TypeRole::mono_meta();
    let lbl_tm = TypeRole::Meta.metrics();
    let rcy = row.y + row.h * 0.5;
    scene.icon(role_icon(hit.node_kind), Rect::new(row.x + 10.0, rcy - 8.0, 16.0, 16.0), pal.fg2, ICON_STROKE);

    let mut right = row.right() - 12.0;
    let time = format_relative_time(hit.updated_ms, now_ms);
    if !time.is_empty() {
        let tw = measurer.measure_width(&time, meta_tm.size, true);
        scene.text(right - tw, rcy - meta_tm.line_height * 0.5, &time, pal.fg3, meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);
        right -= tw + 6.0;
    }
    if hit.archived {
        scene.icon(IconId::Box, Rect::new(right - 12.0, rcy - 6.0, 12.0, 12.0), pal.fg3, ICON_STROKE);
        right -= 18.0;
    }
    if !narrow && !hit.session_title.trim().is_empty() {
        let title = truncate_end(measurer, hit.session_title.trim(), lbl_tm.size, false, 140.0);
        let tw = measurer.measure_width(&title, lbl_tm.size, false);
        scene.text(right - tw, rcy - lbl_tm.line_height * 0.5, &title, pal.fg3, lbl_tm.size, lbl_tm.line_height, false, FontWeight::Regular, false, None);
        right -= tw + 12.0;
    }

    let spans = valid_spans(&hit.snippet, &hit.highlights);
    let (text, spans) = collapse_white_space(&hit.snippet, &spans);
    let x = row.x + 36.0;
    draw_spans(scene, measurer, x, rcy - ui_tm.line_height * 0.5, &text, &spans, (right - x).max(0.0), pal.fg2, pal.fg1, ui_tm.size, ui_tm.line_height);
}

/// Draws the read-only strip under the list for the selected message hit: the session title,
/// a branch other than `main` and the date, then up to three lines around the match.
fn draw_preview(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    hit: &SearchHitView,
    strip: Rect,
    now_ms: u64,
) {
    scene.line(strip.x, strip.y - 0.5, strip.right(), strip.y - 0.5, pal.line, 1.0);
    let lbl_tm = TypeRole::Meta.metrics();
    let ui_tm = TypeRole::Ui.metrics();
    let x = strip.x + 16.0;
    let max_w = (strip.w - 32.0).max(0.0);
    let mut meta: Vec<String> = Vec::new();
    if !hit.session_title.trim().is_empty() {
        meta.push(hit.session_title.trim().to_owned());
    }
    if !hit.branch_name.is_empty() && hit.branch_name != "main" {
        meta.push(hit.branch_name.clone());
    }
    let date = format_relative_time(hit.updated_ms, now_ms);
    if !date.is_empty() {
        meta.push(date);
    }
    let meta = truncate_end(measurer, &meta.join(" · "), lbl_tm.size, false, max_w);
    scene.text(x, strip.y + 8.0, &meta, pal.fg3, lbl_tm.size, lbl_tm.line_height, false, FontWeight::Regular, false, None);

    let text = if hit.preview.is_empty() { &hit.snippet } else { &hit.preview };
    let spans = if hit.preview.is_empty() {
        valid_spans(text, &hit.highlights)
    } else {
        valid_spans(text, &hit.preview_highlights)
    };
    let mut y = strip.y + 8.0 + lbl_tm.line_height + 4.0;
    for (line, local) in wrap_preview(measurer, text, &spans, max_w, ui_tm.size, 3) {
        draw_spans(scene, measurer, x, y, &line, &local, max_w, pal.fg2, pal.fg1, ui_tm.size, ui_tm.line_height);
        y += ui_tm.line_height;
    }
}

/// Lays `text` out in at most `max_lines` lines of `width`: at its own line breaks, then at the
/// last space that fits, or inside a word too long for a line. White space folds, empty lines
/// drop, and the lines kept hold the first match with one line of context before it when there
/// is room. Each line carries its spans as byte offsets into the line.
pub fn wrap_preview(
    measurer: &dyn TextMeasurer,
    text: &str,
    spans: &[(usize, usize)],
    width: f32,
    size: f32,
    max_lines: usize,
) -> Vec<(String, Vec<(usize, usize)>)> {
    let clip = |spans: &[(usize, usize)], start: usize, end: usize| -> Vec<(usize, usize)> {
        spans
            .iter()
            .filter_map(|&(a, b)| {
                let (a, b) = (a.max(start), b.min(end));
                (a < b).then(|| (a - start, b - start))
            })
            .collect()
    };
    let mut lines: Vec<(String, Vec<(usize, usize)>)> = Vec::new();
    let mut start = 0;
    for para in text.split('\n') {
        let end = start + para.len();
        let (clean, local) = collapse_white_space(para, &clip(spans, start, end));
        let clean = clean.trim_end().to_owned();
        for (ls, le) in soft_breaks(measurer, &clean, width, size) {
            lines.push((clean.get(ls..le).unwrap_or_default().to_owned(), clip(&local, ls, le)));
        }
        start = end + 1;
    }
    let first = lines.iter().position(|(_, sp)| !sp.is_empty()).unwrap_or(0);
    let from = first.saturating_sub(1).min(lines.len().saturating_sub(max_lines));
    lines.into_iter().skip(from).take(max_lines).collect()
}

/// Byte ranges of the lines `text` breaks into at `width`.
fn soft_breaks(measurer: &dyn TextMeasurer, text: &str, width: f32, size: f32) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut line_start = 0;
    let mut last_space: Option<usize> = None;
    for (i, ch) in text.char_indices() {
        if i < line_start {
            continue;
        }
        let next = i + ch.len_utf8();
        if ch == ' ' {
            last_space = Some(i);
        }
        let w = measurer.measure_width(text.get(line_start..next).unwrap_or_default(), size, false);
        if w > width && i > line_start {
            let cut = match last_space {
                Some(sp) if sp > line_start => sp,
                _ => i,
            };
            out.push((line_start, cut));
            line_start = if text.get(cut..).is_some_and(|rest| rest.starts_with(' ')) { cut + 1 } else { cut };
            last_space = None;
        }
    }
    if line_start < text.len() {
        out.push((line_start, text.len()));
    }
    out
}

/// Renders the `⌘K` Omni-Palette (`560px` wide, `top: 96px`, glass surface + scrim).
#[allow(clippy::too_many_arguments)]
pub fn render_omni_palette(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    vw: f32,
    vh: f32,
    query: &str,
    list: &PaletteList,
    selected: usize,
    y_offset: f32,
    dom_input: bool,
    keys: Keycaps,
    now_ms: u64,
) -> (Rect, Rect) {
    let warm_label = format!("{} warm", keys.chord("Alt+Enter"));
    // Scrim backdrop
    let full = Rect::new(0.0, 0.0, vw, vh);
    scene.fill_rect(full, pal.scrim, 0.0);
    block_hits(scene, full, "palette:scrim");
    hit_styled(scene, full, "palette:close", "", HitHoverStyle::None);

    let pal_w = PALETTE_W.min((vw - 24.0).max(280.0));
    let pal_x = (vw - pal_w) * 0.5;
    let pal_y = PALETTE_TOP.min((vh * 0.14).max(24.0)) + y_offset;

    // Compute dynamic height from grouped rows
    let rows = &list.rows;
    let mut body_h = 0.0_f32;
    let mut last_group: Option<PaletteGroup> = None;
    for row in rows {
        if last_group != Some(row.group()) {
            body_h += 30.0;
            last_group = Some(row.group());
        }
        body_h += 36.0;
    }
    if rows.is_empty() {
        body_h = 48.0;
    }
    let preview = match rows.get(selected) {
        Some(PaletteRow::Message(hit)) => Some(hit),
        _ => None,
    };
    let preview_h = if preview.is_some() { PREVIEW_H + 1.0 } else { 0.0 };
    let total_h = (48.0 + body_h + 12.0 + preview_h).min((vh - pal_y - 24.0).max(160.0));
    let rect = Rect::new(pal_x, pal_y, pal_w, total_h);

    let pal_sh_caster = Rect::new(rect.x + 10.0, rect.y + 14.0, (rect.w - 20.0).max(1.0), (rect.h - 14.0).max(1.0));
    scene.shadow(pal_sh_caster, R_DECK, 16.0, 40.0, pal.shadow_float);
    scene.glass(rect, R_DECK, GlassTier::Thick);
    if pal.bg1.r > 128 {
        scene.fill_rect(rect, vf_gpui::theme::Color::rgba(252, 252, 251, 224), R_DECK);
    }
    let border_r = Rect::new(rect.x + 0.5, rect.y + 0.5, rect.w - 1.0, rect.h - 1.0);
    scene.stroke_rect(border_r, pal.line2, 1.0, R_DECK - 0.5, false);
    block_hits(scene, rect, "palette:panel");

    // Search input header (`48px`)
    let head = Rect::new(rect.x, rect.y, rect.w, 48.0);
    scene.line(head.x, head.bottom() - 0.5, head.right(), head.bottom() - 0.5, pal.line, 1.0);
    let cy = head.y + head.h * 0.5;
    draw_search_icon(scene, Rect::new(head.x + 16.0, cy - 6.0, 12.0, 12.0), pal.fg3);

    let meta_tm = TypeRole::mono_meta();
    let esc_w = measurer.measure_width("esc", meta_tm.size, true) + 10.0;
    let esc_rect = Rect::new(head.right() - 12.0 - esc_w, cy - 9.0, esc_w, 18.0);
    scene.stroke_rect(esc_rect, pal.line, 1.0, 4.0, false);
    scene.text(
        esc_rect.x + 5.0,
        cy - meta_tm.line_height * 0.5,
        "esc",
        pal.fg3,
        meta_tm.size,
        meta_tm.line_height,
        true,
        FontWeight::Regular,
        false,
        None,
    );
    hit(scene, esc_rect, "palette:close", "");

    let input_x = head.x + 41.0;
    let input_max_w = (esc_rect.x - 10.0 - input_x).max(60.0);
    let input_rect = Rect::new(input_x, cy - 16.0, input_max_w, 32.0);
    // A mounted DOM input draws the query, its placeholder and its caret itself.
    if dom_input {
    } else if query.is_empty() {
        scene.text(
            input_x,
            cy - 10.0,
            "Search, or / @ :",
            pal.fg3,
            15.0,
            20.0,
            false,
            FontWeight::Regular,
            false,
            Some(input_max_w),
        );
    } else {
        scene.text(
            input_x,
            cy - 10.0,
            query,
            pal.fg1,
            15.0,
            20.0,
            false,
            FontWeight::Regular,
            false,
            Some(input_max_w),
        );
        let qw = measurer.measure_width(query, 15.0, false).min(input_max_w);
        scene.fill_rect(Rect::new(input_x + qw + 1.0, cy - 8.5, 1.5, 17.0), pal.accent, 0.5);
    }

    // Results list
    let list_top = head.bottom() + 1.0;
    let list_bottom = rect.bottom() - 8.0 - preview_h;
    let list_rect = Rect::new(rect.x, list_top, rect.w, (list_bottom - list_top).max(0.0));
    scene.push_clip(list_rect);

    let ui_tm = TypeRole::Ui.metrics();
    let mut y = list_top;
    let mut last_g: Option<PaletteGroup> = None;

    if rows.is_empty() {
        if let Some(empty) = list.empty {
            scene.text(
                rect.x + 16.0,
                y + 14.0,
                empty,
                pal.fg3,
                ui_tm.size,
                ui_tm.line_height,
                false,
                FontWeight::Regular,
                false,
                None,
            );
        }
    } else {
        for (idx, prow) in rows.iter().enumerate() {
            let group = prow.group();
            if last_g != Some(group) {
                scene.text(
                    rect.x + 16.0,
                    y + 10.0,
                    group.label(),
                    pal.fg3,
                    11.0,
                    16.0,
                    false,
                    FontWeight::Regular,
                    false,
                    None,
                );
                if group == PaletteGroup::Messages && list.indexing {
                    let lw = measurer.measure_width(group.label(), 11.0, false);
                    let phase = ((now_ms as f32 / 1000.0) * 360.0) % 360.0;
                    scene.spinner(rect.x + 16.0 + lw + 11.0, y + 18.0, 4.0, pal.fg3, phase);
                }
                y += 30.0;
                last_g = Some(group);
            }
            let row = Rect::new(rect.x + 6.0, y, rect.w - 12.0, 36.0);
            let is_sel = idx == selected;
            let hit_id = format!("palette:row:{idx}");
            let motion = scene.motion(&hit_id);
            if is_sel {
                scene.fill_rect(row, pal.sel, R_DECK_BTN);
            } else if motion.hover > 0.0 {
                scene.fill_rect(row, pal.hover.faded(motion.hover), R_DECK_BTN);
            }
            scene.mark_hit_styled_with_radius(&hit_id, R_DECK_BTN);

            match prow {
                PaletteRow::Local(m) => draw_local_row(scene, pal, measurer, m, row, is_sel, query, &warm_label),
                PaletteRow::Message(hit) => draw_message_row(scene, pal, measurer, hit, row, vw < NARROW_BREAKPOINT, list.wall_ms),
            }

            scene.push_hit(HitRegion {
                id: hit_id,
                rect: row,
                cursor: CursorKind::Pointer,
                action: prow.action().to_owned(),
                payload: prow.payload(),
            });
            y += 36.0;
        }
    }
    scene.pop_clip();

    if let Some(hit) = preview {
        let strip = Rect::new(rect.x, rect.bottom() - PREVIEW_H, rect.w, PREVIEW_H);
        draw_preview(scene, pal, measurer, hit, strip, list.wall_ms);
    }
    (rect, input_rect)
}


/// Draws one local row: its group icon, highlighted title, tag and right side.
#[allow(clippy::too_many_arguments)]
fn draw_local_row(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    m: &PaletteMatch,
    row: Rect,
    is_sel: bool,
    query: &str,
    warm_label: &str,
) {
    let ui_tm = TypeRole::Ui.metrics();
    let meta_tm = TypeRole::mono_meta();
    let rcy = row.y + row.h * 0.5;
    let mut rx_text = row.x + 10.0;
    let icon = match m.item.group {
        PaletteGroup::Models => IconId::Chip,
        PaletteGroup::Commands => IconId::Retry,
        PaletteGroup::Files => IconId::File,
        PaletteGroup::Sessions => IconId::Chat,
        PaletteGroup::Branches => IconId::Fork,
        PaletteGroup::Members => IconId::User,
        PaletteGroup::Messages => IconId::Chat,
    };
    scene.icon(icon, Rect::new(rx_text, rcy - 8.0, 16.0, 16.0), pal.fg2, ICON_STROKE);
    rx_text += 26.0;

    // Draw title with matched characters bolded
    rx_text = draw_highlighted_title(
        scene,
        measurer,
        rx_text,
        rcy - ui_tm.line_height * 0.5,
        &m.item.title,
        &m.match_indices,
        pal.fg1,
        ui_tm.size,
        ui_tm.line_height,
    );

    // Optional capability tag (`image`)
    if let Some(tag) = &m.item.tag {
        rx_text += 10.0;
        let tw = measurer.measure_width(tag, meta_tm.size, true) + 10.0;
        let tag_rect = Rect::new(rx_text, rcy - 9.0, tw, 18.0);
        scene.fill_rect(tag_rect, pal.sel, 4.0);
        let tag_hit = !query.trim().is_empty() && tag.to_lowercase().contains(&query.trim().to_lowercase());
        scene.text(
            tag_rect.x + 5.0,
            rcy - meta_tm.line_height * 0.5,
            tag,
            pal.fg2,
            meta_tm.size,
            meta_tm.line_height,
            true,
            if tag_hit { FontWeight::Semibold } else { FontWeight::Regular },
            false,
            None,
        );
    }

    // Right side: residency (`● hot ↵` / `⌥↵ warm  ○ cold`) or date
    let mut right_cursor = row.right() - 12.0;
    if let Some(residency) = &m.item.residency {
        match residency {
            ModelResidency::Hot { .. } => {
                if is_sel {
                    let kw = measurer.measure_width("↵", meta_tm.size, true) + 10.0;
                    let kr = Rect::new(right_cursor - kw, rcy - 8.5, kw, 17.0);
                    scene.stroke_rect(kr, pal.line, 1.0, 4.0, false);
                    scene.text(
                        kr.x + 5.0,
                        rcy - meta_tm.line_height * 0.5,
                        "↵",
                        pal.fg3,
                        meta_tm.size,
                        meta_tm.line_height,
                        true,
                        FontWeight::Regular,
                        false,
                        None,
                    );
                    right_cursor = kr.x - 7.0;
                }
                let hot_w = measurer.measure_width("hot", meta_tm.size, true);
                scene.text(
                    right_cursor - hot_w,
                    rcy - meta_tm.line_height * 0.5,
                    "hot",
                    pal.fg3,
                    meta_tm.size,
                    meta_tm.line_height,
                    true,
                    FontWeight::Regular,
                    false,
                    None,
                );
                let dot_x = right_cursor - hot_w - 11.0;
                scene.fill_rect(Rect::new(dot_x, rcy - 3.0, 6.0, 6.0), pal.green, 3.0);
            }
            ModelResidency::Cold => {
                let cold_w = measurer.measure_width("cold", meta_tm.size, true);
                scene.text(
                    right_cursor - cold_w,
                    rcy - meta_tm.line_height * 0.5,
                    "cold",
                    pal.fg3,
                    meta_tm.size,
                    meta_tm.line_height,
                    true,
                    FontWeight::Regular,
                    false,
                    None,
                );
                let dot_x = right_cursor - cold_w - 11.0;
                scene.stroke_rect(
                    Rect::new(dot_x, rcy - 3.0, 6.0, 6.0),
                    pal.fg3,
                    1.2,
                    3.0,
                    false,
                );
                let warm_w = measurer.measure_width(warm_label, meta_tm.size, true) + 10.0;
                let wr = Rect::new(dot_x - 10.0 - warm_w, rcy - 8.5, warm_w, 17.0);
                scene.stroke_rect(wr, pal.line, 1.0, 4.0, false);
                scene.text(
                    wr.x + 5.0,
                    rcy - meta_tm.line_height * 0.5,
                    warm_label,
                    pal.fg3,
                    meta_tm.size,
                    meta_tm.line_height,
                    true,
                    FontWeight::Regular,
                    false,
                    None,
                );
            }
            ModelResidency::Loading { percent: None } => {}
            ModelResidency::Loading { percent: Some(percent) } => {
                let pct = format!("{:.0}%", percent);
                let pw = measurer.measure_width(&pct, meta_tm.size, true);
                scene.text(
                    right_cursor - pw,
                    rcy - meta_tm.line_height * 0.5,
                    &pct,
                    pal.accent,
                    meta_tm.size,
                    meta_tm.line_height,
                    true,
                    FontWeight::Regular,
                    false,
                    None,
                );
            }
        }
    } else if let Some(rm) = &m.item.right_meta {
        let rw = measurer.measure_width(rm, meta_tm.size, true);
        scene.text(
            right_cursor - rw,
            rcy - meta_tm.line_height * 0.5,
            rm,
            pal.fg3,
            meta_tm.size,
            meta_tm.line_height,
            true,
            FontWeight::Regular,
            false,
            None,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_highlighted_title(
    scene: &mut SceneBuilder,
    measurer: &dyn TextMeasurer,
    mut x: f32,
    y: f32,
    title: &str,
    match_indices: &[usize],
    color: vf_gpui::theme::Color,
    size: f32,
    line_h: f32,
) -> f32 {
    if match_indices.is_empty() {
        scene.text(x, y, title, color, size, line_h, false, FontWeight::Regular, false, None);
        return x + measurer.measure_width(title, size, false);
    }
    let mut run = String::new();
    let mut run_bold = false;
    for (idx, ch) in title.chars().enumerate() {
        let is_bold = match_indices.contains(&idx);
        if !run.is_empty() && is_bold != run_bold {
            let weight = if run_bold { FontWeight::Semibold } else { FontWeight::Regular };
            scene.text(x, y, &run, color, size, line_h, false, weight, false, None);
            x += measurer.measure_weighted(&run, size, false, weight);
            run.clear();
        }
        run_bold = is_bold;
        run.push(ch);
    }
    if !run.is_empty() {
        let weight = if run_bold { FontWeight::Semibold } else { FontWeight::Regular };
        scene.text(x, y, &run, color, size, line_h, false, weight, false, None);
        x += measurer.measure_weighted(&run, size, false, weight);
    }
    x
}

pub(crate) fn draw_search_icon(scene: &mut SceneBuilder, rect: Rect, color: vf_gpui::theme::Color) {
    let r = rect.w * 0.34;
    let cx = rect.x + rect.w * 0.42;
    let cy = rect.y + rect.h * 0.42;
    let circle = PathData::new().arc(cx, cy, r, 0.0, 360.0);
    scene.path(&circle, color, Some(1.4));
    scene.line(
        cx + r * 0.72,
        cy + r * 0.72,
        rect.right() - 1.5,
        rect.bottom() - 1.5,
        color,
        1.4,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fuzzy_search_filters_and_matches_across_groups() {
        let items = vec![
            PaletteItem {
                group: PaletteGroup::Models,
                title: "Qwen3.8-VL-32B".to_owned(),
                tag: Some("image".to_owned()),
                residency: Some(ModelResidency::Hot {
                    context_label: "1M".to_owned(),
                }),
                right_meta: None,
                action: "composer:select_model".to_owned(),
                payload: "qwen-vl".to_owned(),
            },
            PaletteItem {
                group: PaletteGroup::Commands,
                title: "Remove image and retry".to_owned(),
                tag: None,
                residency: None,
                right_meta: None,
                action: "error:remove_image".to_owned(),
                payload: String::new(),
            },
        ];
        let matches = filter_palette_items(&items, "image");
        assert_eq!(matches.len(), 2);
        let cmd_only = filter_palette_items(&items, "/image");
        assert_eq!(cmd_only.len(), 1);
        assert_eq!(cmd_only.first().map(|m| m.item.group), Some(PaletteGroup::Commands));
        // `>` is no longer a prefix filter.
        assert!(filter_palette_items(&items, ">image").is_empty());
        let model_only = filter_palette_items(&items, ":qwen");
        assert_eq!(model_only.len(), 1);
        assert_eq!(model_only.first().map(|m| m.item.group), Some(PaletteGroup::Models));
    }

    #[test]
    fn at_prefix_filters_files_and_members() {
        let items = vec![
            PaletteItem {
                group: PaletteGroup::Files,
                title: "crates/vf-web/src/app.rs".to_owned(),
                tag: None,
                residency: None,
                right_meta: None,
                action: "topbar:changes".to_owned(),
                payload: "crates/vf-web/src/app.rs".to_owned(),
            },
            PaletteItem {
                group: PaletteGroup::Members,
                title: "Lead".to_owned(),
                tag: None,
                residency: None,
                right_meta: None,
                action: "composer:insert_mention".to_owned(),
                payload: "@Lead".to_owned(),
            },
            PaletteItem {
                group: PaletteGroup::Branches,
                title: "feat/app".to_owned(),
                tag: None,
                residency: None,
                right_meta: None,
                action: "branch:checkout".to_owned(),
                payload: "b1".to_owned(),
            },
        ];
        let mentions = filter_palette_items(&items, "@");
        assert_eq!(mentions.len(), 2);
        assert!(mentions.iter().all(|m| matches!(m.item.group, PaletteGroup::Files | PaletteGroup::Members)));
    }

    fn hit(kind: SearchHitKind, session: &str, snippet: &str, spans: Vec<[u32; 2]>) -> SearchHitView {
        SearchHitView {
            kind,
            session_uid: session.to_owned(),
            session_title: format!("{session} title"),
            workspace: "/w".to_owned(),
            archived: false,
            branch_id: "main".to_owned(),
            branch_name: "main".to_owned(),
            node_id: (kind == SearchHitKind::Node).then_some(7),
            node_kind: (kind == SearchHitKind::Node).then_some(NodeKind::Assistant),
            updated_ms: 0,
            score: 1.0,
            snippet: snippet.to_owned(),
            highlights: spans,
            preview: String::new(),
            preview_highlights: Vec::new(),
        }
    }

    fn local(n: usize, group: PaletteGroup) -> Vec<PaletteMatch> {
        (0..n)
            .map(|i| PaletteMatch {
                item: PaletteItem {
                    group,
                    title: format!("item {i}"),
                    tag: None,
                    residency: None,
                    right_meta: None,
                    action: "sessions:open".to_owned(),
                    payload: format!("s{i}"),
                },
                match_indices: Vec::new(),
                score: 0,
            })
            .collect()
    }

    fn answered(query: &str, status: SearchIndexStatus, hits: Vec<SearchHitView>) -> MessageSearch {
        let mut search = MessageSearch::default();
        search.show(query, Some(SearchResponse { status, total: hits.len(), hits }), 0);
        search
    }

    #[test]
    fn utf8_spans_off_character_boundaries_are_dropped_without_panic() {
        let text = "重试 retry 😀 end";
        // `重` is 3 bytes, the emoji 4.
        let cases: &[(&[[u32; 2]], &[(usize, usize)])] = &[
            (&[[0, 6]], &[(0, 6)]),
            (&[[1, 6]], &[]),
            (&[[0, 7], [7, 12]], &[(0, 7), (7, 12)]),
            (&[[13, 15]], &[]),
            (&[[13, 17]], &[(13, 17)]),
            (&[[6, 3]], &[]),
            (&[[0, 999]], &[]),
            (&[[u32::MAX, u32::MAX]], &[]),
            (&[[7, 12], [0, 3], [8, 10]], &[(0, 3), (7, 12)]),
        ];
        for (spans, want) in cases {
            assert_eq!(valid_spans(text, spans), *want, "{spans:?}");
            for (a, b) in valid_spans(text, spans) {
                assert!(text.get(a..b).is_some());
            }
        }
        // A cut or empty snippet never panics.
        assert!(valid_spans("", &[[0, 1]]).is_empty());
        assert_eq!(valid_spans("a", &[[0, 1]]), [(0, 1)]);
    }

    #[test]
    fn white_space_folds_and_the_spans_move_with_the_text() {
        let text = "  first\n\nline   重试\tend ";
        let spans = valid_spans(text, &[[2, 7], [16, 22]]);
        let (flat, moved) = collapse_white_space(text, &spans);
        assert_eq!(flat, "first line 重试 end ");
        let words: Vec<&str> = moved.iter().map(|&(a, b)| flat.get(a..b).unwrap_or("?")).collect();
        assert_eq!(words, ["first", "重试"]);
    }

    #[test]
    fn message_rows_get_four_rows_beside_at_most_five_local_rows() {
        let hits: Vec<SearchHitView> = (0..12).map(|i| hit(SearchHitKind::Node, &format!("m{i}"), "retry here", vec![[0, 5]])).collect();
        let search = answered("retry", SearchIndexStatus::Ready, hits);
        let count = |list: &PaletteList| {
            let m = list.rows.iter().filter(|r| matches!(r, PaletteRow::Message(_))).count();
            (list.rows.len() - m, m)
        };
        assert_eq!(count(&compose_palette(local(8, PaletteGroup::Commands), &search, "retry")), (5, 4));
        assert_eq!(count(&compose_palette(local(2, PaletteGroup::Commands), &search, "retry")), (2, 7));
        assert_eq!(count(&compose_palette(Vec::new(), &search, "retry")), (0, 9), "message hits alone fill nine rows");
        let no_hits = answered("retry", SearchIndexStatus::Ready, Vec::new());
        assert_eq!(count(&compose_palette(local(12, PaletteGroup::Commands), &no_hits, "retry")), (9, 0));
        // Messages come after every local group.
        let list = compose_palette(local(2, PaletteGroup::Members), &search, "retry");
        assert!(matches!(list.rows.last(), Some(PaletteRow::Message(_))));
        assert!(matches!(list.rows.first(), Some(PaletteRow::Local(_))));
    }

    #[test]
    fn session_title_hits_join_sessions_once() {
        let search = answered(
            "retry",
            SearchIndexStatus::Ready,
            vec![
                hit(SearchHitKind::SessionTitle, "s0", "s0 title", vec![]),
                hit(SearchHitKind::SessionTitle, "new", "new title", vec![[0, 3]]),
            ],
        );
        let list = compose_palette(local(1, PaletteGroup::Sessions), &search, "retry");
        let sessions: Vec<String> = list.rows.iter().map(PaletteRow::payload).collect();
        assert_eq!(sessions, ["s0", "new"], "s0 is already a local row");
        assert!(list.rows.iter().all(|r| r.group() == PaletteGroup::Sessions));
    }

    #[test]
    fn the_empty_line_waits_for_the_search_and_names_an_unavailable_one() {
        let mut search = MessageSearch::default();
        search.follow("zq", 0);
        let list = compose_palette(Vec::new(), &search, "zq");
        assert_eq!(list.empty, None, "no empty line before the search answered");
        let unavailable = answered("zq", SearchIndexStatus::Unavailable, vec![hit(SearchHitKind::Node, "s", "zq", vec![])]);
        let list = compose_palette(Vec::new(), &unavailable, "zq");
        assert!(list.rows.is_empty(), "an unavailable search shows no Messages group");
        assert_eq!(list.empty, Some(SEARCH_UNAVAILABLE));
        let list = compose_palette(local(1, PaletteGroup::Commands), &unavailable, "zq");
        assert_eq!((list.rows.len(), list.empty), (1, None));
        let ready = answered("zq", SearchIndexStatus::Ready, Vec::new());
        assert_eq!(compose_palette(Vec::new(), &ready, "zq").empty, Some(NO_MATCHES));
        // A prefix query never searches messages.
        assert_eq!(compose_palette(Vec::new(), &MessageSearch::default(), "/zq").empty, Some(NO_MATCHES));
    }

    #[test]
    fn the_search_waits_for_the_query_to_rest_and_drops_stale_answers() {
        assert!(!searches_messages("a"));
        assert!(searches_messages("ab"));
        assert!(searches_messages("重"));
        assert!(!searches_messages("@ab"));
        let mut search = MessageSearch::default();
        search.follow("re", 1_000);
        assert_eq!(search.take_due(1_000 + MESSAGE_SEARCH_DEBOUNCE_MS - 1), None);
        assert_eq!(search.next_timer_ms(1_000), Some(MESSAGE_SEARCH_DEBOUNCE_MS));
        let (first, q1) = search.take_due(1_000 + MESSAGE_SEARCH_DEBOUNCE_MS).unwrap_or_default();
        assert_eq!(q1, "re");
        // Typing on sends a newer request before the first answers.
        search.follow("ret", 1_200);
        let (second, _) = search.take_due(1_400).unwrap_or_default();
        let resp = SearchResponse { status: SearchIndexStatus::Ready, total: 1, hits: vec![hit(SearchHitKind::Node, "s", "ret", vec![])] };
        assert!(!search.apply(first, "re", Some(resp.clone()), 0), "the older answer is dropped");
        assert!(search.apply(second, "ret", Some(resp), 0));
        // While the next query waits, the last rows stay.
        search.follow("retr", 1_500);
        let list = compose_palette(Vec::new(), &search, "retr");
        assert_eq!(list.rows.len(), 1, "the previous message rows stay while the next answer is out");
        // A query too short to search drops them.
        search.follow("r", 1_600);
        assert!(compose_palette(Vec::new(), &search, "r").rows.is_empty());
    }

    #[test]
    fn indexing_asks_for_frames_only_beside_message_rows() {
        let none = answered("retry", SearchIndexStatus::Indexing, Vec::new());
        assert!(!none.indexing(), "no rows, no spinner, no frames");
        assert!(!compose_palette(Vec::new(), &none, "retry").indexing);
        let some = answered("retry", SearchIndexStatus::Indexing, vec![hit(SearchHitKind::Node, "s", "retry", vec![])]);
        assert!(some.indexing() && compose_palette(Vec::new(), &some, "retry").indexing);
    }

    #[test]
    fn message_payload_round_trips() {
        let h = hit(SearchHitKind::Node, "s-1", "x", vec![]);
        assert_eq!(parse_message_payload(&message_payload(&h)), Some(("s-1".to_owned(), "main".to_owned(), 7)));
        assert_eq!(parse_message_payload("s\nmain"), None);
    }

    struct Fixed;

    impl TextMeasurer for Fixed {
        fn measure_width(&self, text: &str, _size: f32, _mono: bool) -> f32 {
            text.chars().count() as f32 * 10.0
        }

        fn measure_weighted(&self, text: &str, size: f32, mono: bool, _weight: FontWeight) -> f32 {
            self.measure_width(text, size, mono)
        }
    }

    #[test]
    fn a_long_preview_without_line_breaks_wraps_to_three_lines_around_the_match() {
        // Ten words of nine characters, then the match near the end. Lines hold 30 characters.
        let mut text = String::new();
        for i in 0..10 {
            text.push_str(&format!("word{i:04}x "));
        }
        let at = text.len();
        text.push_str("重试 😀 and the tail of the paragraph");
        let spans = valid_spans(&text, &[[at as u32, (at + 6) as u32]]);
        let lines = wrap_preview(&Fixed, &text, &spans, 300.0, 13.0, 3);
        assert_eq!(lines.len(), 3);
        for (line, sp) in &lines {
            assert!(line.chars().count() <= 30, "{line:?} fits the width");
            for &(a, b) in sp {
                assert!(line.get(a..b).is_some(), "span {a}..{b} lies on {line:?}");
            }
        }
        let hit: Vec<&str> = lines.iter().flat_map(|(l, sp)| sp.iter().map(move |&(a, b)| l.get(a..b).unwrap_or("?"))).collect();
        assert_eq!(hit, ["重试"], "the match is among the lines kept");
        assert!(lines.first().is_some_and(|(_, sp)| sp.is_empty()), "one line of context comes before the match");
        // A word longer than a line breaks inside it, and a short text stays one line.
        let long = "x".repeat(70);
        assert_eq!(wrap_preview(&Fixed, &long, &[], 300.0, 13.0, 3).iter().map(|(l, _)| l.len()).collect::<Vec<_>>(), [30, 30, 10]);
        assert_eq!(wrap_preview(&Fixed, "short", &[(0, 5)], 300.0, 13.0, 3), [("short".to_owned(), vec![(0, 5)])]);
        assert!(wrap_preview(&Fixed, "", &[(0, 9)], 300.0, 13.0, 3).is_empty());
    }
}
