use std::collections::{BTreeMap, BTreeSet};

use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, HitHoverStyle, ICON_STROKE, IconId, PathData, SceneBuilder};
use vf_gpui::selection::SpanBreak;
use vf_gpui::text::{TextMeasurer, TypeMetrics, wrap_text_lines_with_breaks};

use crate::inspector::{ChangedFileSummary, DiffCardRenderOpts, render_diff_file_card};
use crate::tokens::{
    PROSE_MAX_W, Palette2026, R_CARD, R_CHIP, R_PILL, RectExt, SPINE_OFFSET_X, SPINE_W,
    STICKY_HEADER_H, TypeRole, single_axis_bounds, truncate_end,
};
use crate::ui::{Keycaps, hit, hit_styled};

#[derive(Clone, Debug, PartialEq)]
pub struct BentoAgentCard {
    pub session_uid: String,
    pub name: String,
    pub is_lead: bool,
    pub running: bool,
    pub needs_approval: bool,
    pub action_text: String,
    pub action_mono: bool,
    pub context_fraction: f32,
    pub handoff_fraction: f32,
    pub tokens_label: String,
    pub added: usize,
    pub removed: usize,
    pub selected: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StreamAttachment {
    pub name: String,
    pub content_hash: String,
    pub mime: String,
    /// Width and height in pixels, when the image was readable.
    pub size: Option<[u32; 2]>,
    pub byte_len: u64,
}

impl StreamAttachment {
    pub fn is_image(&self) -> bool {
        self.mime.starts_with("image/") && self.content_hash.len() == 64
    }

    pub fn viewer_item(&self) -> crate::lightbox::ViewerItem {
        crate::lightbox::ViewerItem {
            hash: self.content_hash.clone(),
            name: self.name.clone(),
            size: self.size,
            byte_len: self.byte_len,
        }
    }
}

/// Height of a prompt's thumbnail row.
pub fn thumb_h(narrow: bool) -> f32 {
    if narrow { 48.0 } else { 64.0 }
}

/// Width of a thumbnail: the image's aspect at `h`, kept within 48 to 112.
pub fn thumb_w(att: &StreamAttachment, h: f32) -> f32 {
    match att.size {
        Some([w, ih]) if att.is_image() && w > 0 && ih > 0 => (h * w as f32 / ih as f32).clamp(48.0, 112.0),
        _ => h,
    }
}

/// Thumbnail rectangles of a prompt, relative to the row origin, wrapped to `max_w`.
pub fn thumb_layout(atts: &[StreamAttachment], max_w: f32, narrow: bool) -> Vec<Rect> {
    let h = thumb_h(narrow);
    let (mut x, mut y) = (0.0_f32, 0.0_f32);
    let mut out = Vec::with_capacity(atts.len());
    for att in atts {
        let w = thumb_w(att, h);
        if x > 0.0 && x + w > max_w {
            x = 0.0;
            y += h + 6.0;
        }
        out.push(Rect::new(x, y, w, h));
        x += w + 6.0;
    }
    out
}

#[derive(Clone, Debug, PartialEq)]
pub struct StreamTurn {
    pub node_id: i64,
    pub is_fork: bool,
    pub is_live: bool,
    pub is_error: bool,
    pub is_approval: bool,
    /// When `true`, the user prompt bubble is hidden and the turn's Plan row acts as its proxy.
    pub hide_prompt: bool,
    pub recipient: Option<String>,
    pub picked_up: bool,
    pub prompt: String,
    pub wake: Option<vf_harness_proto::jobs::JobWakeMeta>,
    pub attachments: Vec<StreamAttachment>,
    pub sibling_idx: usize,
    pub sibling_total: usize,
    /// The reply in the order the run produced it.
    pub blocks: Vec<TurnBlock>,
    /// When the prompt was stored, in ms. Zero when unknown.
    pub start_ms: i64,
    /// For each block, when its last node was stored, in ms. Zero when unknown or still live.
    pub ends_ms: Vec<i64>,
    pub show_caret: bool,
    pub caret_alpha: f32,
    /// What the turn measured. It shows as one faint line under a finished turn.
    pub receipt: Option<TurnReceipt>,
}

/// The measured figures of one turn. A missing figure is left out of the line.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TurnReceipt {
    pub duration_ms: Option<u64>,
    pub prefill_tok_s: Option<f64>,
    pub decode_tok_s: Option<f64>,
    /// Cache share of the prompt, shown only above zero.
    pub cached_percent: Option<u8>,
    /// The hover text, such as `18.4k in · 412 out · TTFT 0.8 s`.
    pub detail: Option<String>,
}

impl TurnReceipt {
    /// The line's items: `12.4s`, `prefill 1.9k tok/s`, `decode 47.3 tok/s`, `cached 94%`.
    /// Narrow screens leave out `cached`.
    pub fn items(&self, narrow: bool) -> Vec<String> {
        let mut items = Vec::with_capacity(4);
        if let Some(ms) = self.duration_ms {
            items.push(format!("{:.1}s", ms as f64 / 1000.0));
        }
        if let Some(rate) = self.prefill_tok_s {
            items.push(format!("prefill {} tok/s", crate::pulse::format_prefill_rate(rate as f32)));
        }
        if let Some(rate) = self.decode_tok_s {
            items.push(format!("decode {rate:.1} tok/s"));
        }
        if !narrow && let Some(pct) = self.cached_percent.filter(|&p| p > 0) {
            items.push(format!("cached {pct}%"));
        }
        items
    }
}

/// Space between a turn's last block and its receipt line.
const RECEIPT_GAP: f32 = 6.0;
/// Space between receipt items.
const RECEIPT_ITEM_GAP: f32 = 14.0;

/// One piece of a reply.
#[derive(Clone, Debug, PartialEq)]
pub enum TurnBlock {
    /// Reasoning of one or more adjacent steps. `duration_ms` is the time the model streamed
    /// it, when the harness measured it.
    Thought {
        node_id: i64,
        duration_ms: Option<u64>,
        detail: String,
        live: bool,
    },
    /// Markdown text.
    Prose(String),
    /// A tool call.
    Tool(ToolStep),
    Milestone(StreamMilestone),
    Card(StreamCard),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToolStatus {
    Running,
    Done,
    Failed,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ToolStep {
    pub node_id: i64,
    pub tool: String,
    /// The call's main argument: a path, a title, a query.
    pub summary: String,
    pub status: ToolStatus,
    pub duration_ms: Option<u64>,
    /// The result, shown when the row is expanded.
    pub output: String,
    /// The file an `edit` or `write` changed, with the lines it added and removed.
    pub changed: Option<ChangedFile>,
    /// Session rule label that auto-approved this step, if any.
    pub approved_by_rule: Option<String>,
    /// True when blocked by Plan mode (`ToolResult.meta["policy_blocked"] == "plan"`).
    pub policy_blocked: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ChangedFile {
    pub path: String,
    pub added: usize,
    pub removed: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StreamMilestone {
    pub who: String,
    pub what: String,
    pub spawned: Vec<String>,
    pub added: usize,
    pub removed: usize,
    pub time: String,
    pub is_fork: bool,
}

impl StreamTurn {
    /// Cards of the turn, in order.
    pub fn cards(&self) -> impl Iterator<Item = &StreamCard> {
        self.blocks.iter().filter_map(|b| match b {
            TurnBlock::Card(card) => Some(card),
            _ => None,
        })
    }

    /// Returns `(node_id, title, done_or_skipped, total)` for the plan row/card in this turn.
    pub fn plan_progress(&self) -> Option<(i64, String, usize, usize)> {
        self.blocks.iter().rev().find_map(|b| match b {
            TurnBlock::Card(StreamCard::PlanRow(row)) => {
                let (done, total) = crate::plan_row::plan_progress_counts(&row.items);
                let title = crate::plan_row::plan_display_title(row.title.as_deref()).to_owned();
                Some((row.node_id, title, done, total))
            }
            TurnBlock::Card(StreamCard::PlanCard(card)) => {
                let (done, total) = crate::plan_row::plan_progress_counts(&card.items);
                let title = crate::plan_row::plan_display_title(card.title.as_deref()).to_owned();
                Some((card.node_id, title, done, total))
            }
            _ => None,
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum StreamCard {
    Diff {
        file: ChangedFileSummary,
        more_lines: usize,
        expanded: bool,
    },
    Command {
        call_node_id: i64,
        job: Option<CommandJob>,
        cmd: String,
        passed_label: Option<String>,
        elapsed: String,
        running: bool,
        tail: Vec<String>,
    },
    ErrorRecovery {
        reason: String,
        code: String,
        has_image: bool,
    },
    Approval {
        approval_id: String,
        who: String,
        scope_tags: Vec<String>,
        command: String,
        armed: bool,
        session_rule: Option<vf_harness_proto::events::SessionRuleView>,
    },
    PlanCard(crate::pause_card::PlanCardData),
    PlanRow(crate::plan_row::PlanRowData),
    AskCard(crate::pause_card::AskCardData),
    AskRow(crate::pause_card::AskRowData),
}

#[derive(Clone, Debug, PartialEq)]
pub struct CommandJob {
    pub id: String,
    pub status: vf_harness_proto::jobs::JobStatus,
    pub tail_base: usize,
}

/// Which inline pause card currently holds keyboard focus.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PauseFocus {
    Plan(i64),
    Ask(i64),
}

/// Pending split-button dropdown menu deferred until after Command Deck so it sits on `Overlay`.
#[derive(Clone, Debug, PartialEq)]
pub struct DeferredSplitMenu {
    pub rect: Rect,
    pub approval_id: String,
    pub rule: vf_harness_proto::events::SessionRuleView,
}

/// Which rows of the stream the reader opened, and the motion of the stream. Kept in memory only.
#[derive(Clone, Debug)]
pub struct StreamFold {
    /// Open step rows, by node id.
    pub steps: BTreeSet<i64>,
    /// Open work rows, by prompt node id and segment index in the turn.
    pub work: BTreeSet<(i64, usize)>,
    /// Open Plan rows, by plan node id.
    pub plan_open: BTreeSet<i64>,
    /// Plan rows whose `+N lines` summary body is expanded.
    pub plan_body_open: BTreeSet<i64>,
    /// Open settled `ask_user` rows, by call node id.
    pub ask_open: BTreeSet<i64>,
    /// Selected option ids for multi-select `ask_user` cards, by call node id.
    pub ask_selected: BTreeMap<i64, BTreeSet<String>>,
    /// Keyboard cursor index on `ask_user` cards, by call node id.
    pub ask_cursor: BTreeMap<i64, usize>,
    /// Pause card that currently holds keyboard focus.
    pub pause_focus: Option<PauseFocus>,
    /// Tooltip for `Implement` when currently in Plan mode.
    pub plan_implement_tooltip: Option<String>,
    /// Whether the pending Plan / Ask card has passed the 500 ms arming delay.
    pub plan_armed: bool,
    pub ask_armed: bool,
    /// Last rendered hovered turn, open narrow turn menu & read-only flag.
    pub frame_hovered_turn: Option<i64>,
    pub frame_turn_menu: Option<i64>,
    pub frame_read_only: bool,
    pub(crate) commands: BTreeMap<i64, CommandTail>,
    pub(crate) waiting_job: bool,
    /// Last rendered content-space Y of plan rows and ask cards for jump-to scrolling.
    pub plan_row_tops: BTreeMap<i64, f32>,
    pub ask_card_bounds: BTreeMap<i64, (f32, f32)>,
    /// The step a live work row names, and when that name last changed.
    current: BTreeMap<(i64, usize), (String, String, u64)>,
    /// Whether the Deck draft is currently non-empty (controls `Deny and steer`).
    pub has_draft: bool,
    /// Currently open approval split-button dropdown (`approval_id`).
    pub split_menu_for: Option<String>,
    /// Top y of the Command Deck, used to flip the split menu upward when near the bottom.
    pub split_menu_deck_top: f32,
    /// Split menu captured during stream render and drawn on `LayerId::Overlay` after the Deck.
    pub deferred_split_menu: Option<DeferredSplitMenu>,
    /// Collapsing approval cards (`approval:<call_node_id>`), 122px -> 28px over `M_ENTER`.
    pub approval_collapse: crate::ui::KeyedPresenceAnimator,
    /// Collapsing Plan/Ask pause cards (`plan:<node_id>` / `ask:<call_node_id>`), 220ms.
    pub pause_collapse: crate::ui::KeyedPresenceAnimator,
    /// Rows that are opening or closing.
    anims: BTreeMap<FoldKey, FoldAnim>,
    /// The turn whose copy key shows a check, and when the copy happened.
    pub copied: Option<(i64, u64)>,
    /// Prompts that fade in as the tray hands them over, with when the fade starts.
    pub relay_in: BTreeMap<i64, u64>,
    /// When the run ended, so the receipt of the newest turn fades in as the Pulse Bar closes.
    pub receipt_in: Option<u64>,
    /// The newest turn of the last frame, whose receipt fades in.
    newest_turn: Option<i64>,
    pub reduced_motion: bool,
    /// The piece at the top edge of the viewport last frame and its content offset. Content
    /// above it that changes height moves the scroll offset by the same amount.
    anchor: Option<(PieceKey, f32)>,
    piece_tops: Vec<(PieceKey, f32)>,
}

impl Default for StreamFold {
    fn default() -> Self {
        Self {
            steps: BTreeSet::new(),
            work: BTreeSet::new(),
            plan_open: BTreeSet::new(),
            plan_body_open: BTreeSet::new(),
            ask_open: BTreeSet::new(),
            ask_selected: BTreeMap::new(),
            ask_cursor: BTreeMap::new(),
            pause_focus: None,
            plan_implement_tooltip: None,
            plan_armed: true,
            ask_armed: true,
            frame_hovered_turn: None,
            frame_turn_menu: None,
            frame_read_only: false,
            commands: BTreeMap::new(),
            waiting_job: false,
            plan_row_tops: BTreeMap::new(),
            ask_card_bounds: BTreeMap::new(),
            current: BTreeMap::new(),
            has_draft: false,
            split_menu_for: None,
            split_menu_deck_top: 0.0,
            deferred_split_menu: None,
            approval_collapse: crate::ui::KeyedPresenceAnimator::new(0, crate::tokens::M_ENTER),
            pause_collapse: crate::ui::KeyedPresenceAnimator::new(0, 220),
            anims: BTreeMap::new(),
            copied: None,
            relay_in: BTreeMap::new(),
            receipt_in: None,
            newest_turn: None,
            reduced_motion: false,
            anchor: None,
            piece_tops: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct CommandTail {
    pub expanded: bool,
    status: Option<vf_harness_proto::jobs::JobStatus>,
    height: f32,
    previous_height: f32,
    changed_at: u64,
    offset_from_bottom: f32,
    scroll_max: f32,
    end_line: usize,
}

impl CommandTail {
    pub(crate) fn scroll(&mut self, delta: f32) {
        self.offset_from_bottom = (self.offset_from_bottom - delta).clamp(0.0, self.scroll_max);
    }

    fn height_at(&self, now_ms: u64, reduced: bool) -> f32 {
        let duration = if self.height > self.previous_height { crate::tokens::M_ENTER } else { crate::tokens::M_EXIT };
        if reduced || self.height == self.previous_height {
            return self.height;
        }
        let t = (now_ms.saturating_sub(self.changed_at) as f32 / duration as f32).min(1.0);
        self.previous_height + (self.height - self.previous_height) * (1.0 - (1.0 - t).powi(3))
    }

    pub(crate) fn animating(&self, now_ms: u64) -> bool {
        (self.height_at(now_ms, false) - self.height).abs() > 0.01
    }
}

/// A row that opens and closes with a clip reveal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum FoldKey {
    Work(i64, usize),
    Step(i64),
    Plan(i64),
    Ask(i64),
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct FoldAnim {
    opening: bool,
    start_ms: u64,
    /// Revealed fraction when the motion started.
    from: f32,
}

/// One drawn piece of the stream: a turn's prompt (`-1`) or the index of a piece of its reply.
type PieceKey = (i64, i64);

/// Time a row takes to open.
pub const FOLD_OPEN_MS: u64 = 140;
/// Time the copy key shows its check.
pub const COPIED_MS: u64 = 1_200;

/// The longest reply text that still folds into the steps around it.
const NARRATION_MAX_CHARS: usize = 160;
/// The shortest time a live work row keeps one step name.
const CURRENT_STEP_HOLD_MS: u64 = 200;

/// A run of steps and the short text between them, shown as one row.
#[derive(Clone, Debug, PartialEq)]
pub struct WorkSegment {
    /// Index of the segment in its turn. Only body text and milestones start a new one.
    pub ordinal: usize,
    /// Steps and narration, in the order the run produced them.
    pub items: Vec<usize>,
    pub steps: usize,
    pub duration_ms: Option<u64>,
    pub added: usize,
    pub removed: usize,
    pub failed: usize,
    pub first_changed_path: Option<String>,
    /// The step a live run works on: a tool and its argument, or `Thinking`.
    pub current: Option<(String, String)>,
    /// The newest narration of a live turn's last segment. It stays below a closed row.
    pub tail: Option<usize>,
}

/// One visible part of a turn.
#[derive(Clone, Debug, PartialEq)]
pub enum TurnPiece {
    /// A block drawn as it is: body text, a milestone, an approval or an error card.
    Block(usize),
    /// A segment with one step: that step's own row. Its narration opens with the row.
    Step { ordinal: usize, idx: usize, narration: Vec<usize>, tail: Option<usize> },
    /// A segment with two or more steps.
    Work(WorkSegment),
    /// The last step of a turn that ended without text, in its full form.
    Exposed(usize),
}

fn is_step(block: &TurnBlock) -> bool {
    matches!(block, TurnBlock::Thought { .. } | TurnBlock::Tool(_))
}

fn is_pinned(block: &TurnBlock) -> bool {
    matches!(
        block,
        TurnBlock::Card(
            StreamCard::Approval { .. }
                | StreamCard::ErrorRecovery { .. }
                | StreamCard::PlanCard(_)
                | StreamCard::AskCard(_)
        )
    )
}

/// Short text is one paragraph with no block Markdown and at most `NARRATION_MAX_CHARS`
/// characters. It reads as a remark between steps, not as content.
pub fn is_short_text(text: &str) -> bool {
    let text = text.trim();
    if text.is_empty() || text.chars().count() > NARRATION_MAX_CHARS || text.contains("\n\n") {
        return false;
    }
    !text.lines().any(|line| {
        let l = line.trim_start();
        l.starts_with('#')
            || l.starts_with("- ")
            || l.starts_with("* ")
            || l.starts_with("+ ")
            || l.starts_with('>')
            || l.starts_with('|')
            || l.starts_with("```")
            || l.split_once(". ").is_some_and(|(n, _)| !n.is_empty() && n.chars().all(|c| c.is_ascii_digit()))
    })
}

/// Splits a turn into what the stream shows: segments of steps and narration, body text,
/// and the cards that never fold.
pub fn layout_turn(turn: &StreamTurn) -> Vec<TurnPiece> {
    let blocks = &turn.blocks;
    let narration = |i: usize| {
        matches!(&blocks[i], TurnBlock::Prose(text) if is_short_text(text))
            && blocks.get(i + 1).is_some_and(|next| {
                is_step(next) || matches!(next, TurnBlock::Card(StreamCard::Approval { .. }))
            })
    };
    let has_error = blocks.iter().any(|b| matches!(b, TurnBlock::Card(StreamCard::ErrorRecovery { .. })));
    // A turn waiting for approval has not ended, even when no run streams.
    let active = turn.is_live || turn.is_approval;
    let exposed = (!active && !has_error)
        .then(|| blocks.iter().rposition(|b| !is_pinned(b)))
        .flatten()
        .filter(|&i| is_step(&blocks[i]));

    let mut pieces = Vec::new();
    let mut ordinal = 0;
    let mut items: Vec<usize> = Vec::new();
    let mut pinned: Vec<usize> = Vec::new();
    let mut open = false;
    let mut close = |pieces: &mut Vec<TurnPiece>, items: &mut Vec<usize>, pinned: &mut Vec<usize>, open: &mut bool, last: bool| {
        if !*open {
            return;
        }
        *open = false;
        let ord = ordinal;
        ordinal += 1;
        let steps: Vec<usize> = items.iter().copied().filter(|&i| is_step(&blocks[i])).collect();
        let tail = (active && last)
            .then(|| items.iter().rev().copied().find(|&i| !is_step(&blocks[i])))
            .flatten();
        match steps.len() {
            0 => pieces.extend(items.iter().map(|&i| TurnPiece::Block(i))),
            1 => {
                let idx = steps[0];
                if matches!(&blocks[idx], TurnBlock::Tool(step) if step.changed.is_some()) {
                    // An edit row opens the change list, so its narration stays visible as text.
                    pieces.extend(items.iter().map(|&i| if i == idx {
                        TurnPiece::Step { ordinal: ord, idx, narration: Vec::new(), tail: None }
                    } else {
                        TurnPiece::Block(i)
                    }));
                } else {
                    let narration = items.iter().copied().filter(|&i| i != idx).collect();
                    pieces.push(TurnPiece::Step { ordinal: ord, idx, narration, tail });
                }
            }
            _ => pieces.push(TurnPiece::Work(segment_stats(turn, ord, items, &steps, tail))),
        }
        items.clear();
        pieces.extend(pinned.drain(..).map(TurnPiece::Block));
    };
    for (i, block) in blocks.iter().enumerate() {
        if Some(i) == exposed {
            close(&mut pieces, &mut items, &mut pinned, &mut open, false);
            pieces.push(TurnPiece::Exposed(i));
        } else if matches!(block, TurnBlock::Tool(step) if step.tool == "job_wait") {
            close(&mut pieces, &mut items, &mut pinned, &mut open, false);
            pieces.push(TurnPiece::Block(i));
        } else if is_step(block) || narration(i) {
            open = true;
            items.push(i);
        } else if is_pinned(block) && open {
            pinned.push(i);
        } else {
            close(&mut pieces, &mut items, &mut pinned, &mut open, false);
            pieces.push(TurnPiece::Block(i));
        }
    }
    close(&mut pieces, &mut items, &mut pinned, &mut open, true);
    pieces
}

fn segment_stats(turn: &StreamTurn, ordinal: usize, items: &[usize], steps: &[usize], tail: Option<usize>) -> WorkSegment {
    let blocks = &turn.blocks;
    let (mut added, mut removed, mut failed) = (0, 0, 0);
    let mut first_changed_path = None;
    let mut known_ms: Option<u64> = None;
    for &i in steps {
        let ms = match &blocks[i] {
            TurnBlock::Thought { duration_ms, .. } => *duration_ms,
            TurnBlock::Tool(step) => {
                if step.status == ToolStatus::Failed {
                    failed += 1;
                }
                if let Some(change) = &step.changed {
                    added += change.added;
                    removed += change.removed;
                    first_changed_path.get_or_insert_with(|| change.path.clone());
                }
                step.duration_ms
            }
            _ => None,
        };
        if let Some(ms) = ms {
            known_ms = Some(known_ms.unwrap_or(0) + ms);
        }
    }
    // Wall time from what came before the segment to its last stored node.
    let first = items[0];
    let before = if first == 0 { turn.start_ms } else { turn.ends_ms.get(first - 1).copied().unwrap_or(0) };
    let end = items.iter().filter_map(|&i| turn.ends_ms.get(i).copied()).max().unwrap_or(0);
    let wall = (before > 0 && end >= before).then(|| u64::try_from(end - before).unwrap_or(0));
    let current = if turn.is_live && tail_is_last(turn, items) {
        match steps.last().map(|&i| &blocks[i]) {
            Some(TurnBlock::Thought { live: true, .. }) => Some(("Thinking".to_owned(), String::new())),
            Some(TurnBlock::Tool(step)) if step.status == ToolStatus::Running => {
                Some((step.tool.clone(), step.summary.clone()))
            }
            _ => None,
        }
    } else {
        None
    };
    WorkSegment {
        ordinal,
        items: items.to_vec(),
        steps: steps.len(),
        duration_ms: if turn.is_live || turn.is_approval { None } else { wall.or(known_ms) },
        added,
        removed,
        failed,
        first_changed_path,
        current,
        tail,
    }
}

/// Whether the segment ends the turn, apart from cards that never fold.
fn tail_is_last(turn: &StreamTurn, items: &[usize]) -> bool {
    items.last().is_some_and(|&last| turn.blocks[last + 1..].iter().all(is_pinned))
}

fn bento_visible_indices(agents: &[BentoAgentCard]) -> Vec<usize> {
    if agents.len() <= 8 {
        return (0..agents.len()).collect();
    }
    let mut ranked: Vec<(u8, usize)> = agents
        .iter()
        .enumerate()
        .map(|(i, a)| {
            let prio = if a.needs_approval {
                0
            } else if a.running {
                1
            } else if a.action_text.eq_ignore_ascii_case("waiting") {
                2
            } else {
                3
            };
            (prio, i)
        })
        .collect();
    ranked.sort_by_key(|(p, i)| (*p, *i));
    let mut chosen: Vec<usize> = ranked.into_iter().take(7).map(|(_, i)| i).collect();
    chosen.sort_unstable();
    chosen
}

/// Renders the Team Live Agents Bento Strip (`C4`: 1-3 cols 82px, 4 cols 82px, 5-8 compact 46px,
/// >8 first 7 + `+N` card, narrow 160px horizontal strip) at the top of the work stream.
#[allow(clippy::too_many_arguments)]
pub fn render_bento_strip(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    agents: &[BentoAgentCard],
    axis_x: f32,
    y: f32,
    axis_w: f32,
    now_ms: u64,
    narrow: bool,
    scroll_x: f32,
) -> f32 {
    if agents.is_empty() {
        return y;
    }
    let gap = 8.0;
    let ui_tm = TypeRole::Ui.metrics();
    let meta_tm = TypeRole::mono_meta();
    let count = agents.len();
    let overflow = count > 8;
    let compact = narrow || count >= 5;
    let visible_indices = bento_visible_indices(agents);

    if narrow {
        let card_w = 160.0;
        let card_h = 46.0;
        let strip_r = Rect::new(axis_x, y, axis_w, card_h);
        let slots = visible_indices.len() + usize::from(overflow);
        let content_w = (slots as f32) * card_w + (slots.saturating_sub(1) as f32) * gap;
        let max_scroll = (content_w - axis_w).max(0.0);
        let sx = scroll_x.clamp(0.0, max_scroll);
        scene.push_clip(strip_r);
        scene.push_hit(vf_gpui::input::HitRegion {
            id: "team:bento_strip".to_owned(),
            rect: strip_r,
            cursor: vf_gpui::input::CursorKind::Default,
            action: "team:bento_scroll".to_owned(),
            payload: String::new(),
        });
        for (slot_idx, &ag_idx) in visible_indices.iter().enumerate() {
            let cx = axis_x - sx + (slot_idx as f32) * (card_w + gap);
            let card = Rect::new(cx, y, card_w, card_h);
            draw_compact_bento_card(scene, pal, measurer, &agents[ag_idx], card, now_ms);
        }
        if overflow {
            let cx = axis_x - sx + (visible_indices.len() as f32) * (card_w + gap);
            let more_r = Rect::new(cx, y, card_w, card_h);
            draw_bento_overflow_card(scene, pal, measurer, count - 7, more_r);
        }
        scene.pop_clip();
        return y + card_h + 16.0;
    }

    if compact {
        let cols = 4usize;
        let card_w = ((axis_w - gap * ((cols - 1) as f32)) / (cols as f32)).max(110.0);
        let card_h = 46.0;
        let total_slots = if overflow { 8 } else { visible_indices.len() };
        let rows = total_slots.div_ceil(cols);
        for (slot_idx, &ag_idx) in visible_indices.iter().enumerate() {
            let col = slot_idx % cols;
            let row = slot_idx / cols;
            let cx = axis_x + (col as f32) * (card_w + gap);
            let cy = y + (row as f32) * (card_h + gap);
            let card = Rect::new(cx, cy, card_w, card_h);
            draw_compact_bento_card(scene, pal, measurer, &agents[ag_idx], card, now_ms);
        }
        if overflow {
            let idx = 7usize;
            let col = idx % cols;
            let row = idx / cols;
            let cx = axis_x + (col as f32) * (card_w + gap);
            let cy = y + (row as f32) * (card_h + gap);
            draw_bento_overflow_card(scene, pal, measurer, count - 7, Rect::new(cx, cy, card_w, card_h));
        }
        return y + (rows as f32) * card_h + ((rows.saturating_sub(1)) as f32) * gap + 18.0;
    }

    let cols = count.min(4);
    let card_w = ((axis_w - gap * ((cols - 1) as f32)) / (cols as f32)).max(120.0);
    let card_h = 82.0;

    for (idx, ag) in agents.iter().take(4).enumerate() {
        let cx = axis_x + (idx as f32) * (card_w + gap);
        let card = Rect::new(cx, y, card_w, card_h);
        let hit_id = format!("team:peek:{}", ag.session_uid);
        let motion = scene.motion(&hit_id);

        if ag.selected {
            scene.fill_rect(card, pal.bg2, R_CARD);
            scene.stroke_rect(card, if ag.needs_approval { pal.amber_line } else { pal.line3 }, 1.0, R_CARD, false);
        } else {
            scene.fill_rect(card, pal.bg1, R_CARD);
            let border = if ag.needs_approval {
                pal.amber_line
            } else if motion.hover > 0.0 {
                pal.line2
            } else {
                pal.line
            };
            scene.stroke_rect(card, border, 1.0, R_CARD, false);
        }
        scene.mark_hit_styled(&hit_id);

        let pad_x = 12.0;
        let inner_w = card_w - pad_x * 2.0;

        // Line 1: icon + name + status
        let l1_y = card.y + 10.0;
        let icon = if ag.is_lead { IconId::Star } else { IconId::Agent };
        scene.icon(icon, Rect::new(card.x + pad_x, l1_y + 1.0, 16.0, 16.0), pal.fg2, ICON_STROKE);
        scene.text(
            card.x + pad_x + 22.0,
            l1_y,
            &ag.name,
            pal.fg1,
            ui_tm.size,
            ui_tm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some((inner_w - 42.0).max(40.0)),
        );
        if ag.needs_approval {
            scene.fill_rect(
                Rect::new(card.right() - pad_x - 7.0, l1_y + 5.5, 7.0, 7.0),
                pal.amber_dot,
                3.5,
            );
        } else if ag.running {
            let phase = ((now_ms as f32 / 900.0) * 360.0) % 360.0;
            scene.spinner(card.right() - pad_x - 8.5, l1_y + 9.0, 5.0, pal.accent, phase);
        }

        // Line 2: current action
        let l2_y = l1_y + 22.0;
        let l2_color = if ag.needs_approval { pal.amber } else { pal.fg2 };
        let l2_size = if ag.action_mono { 11.5 } else { 12.0 };
        let clipped_act = truncate_end(measurer, &ag.action_text, l2_size, ag.action_mono, inner_w);
        scene.text(
            card.x + pad_x,
            l2_y,
            clipped_act,
            l2_color,
            l2_size,
            18.0,
            ag.action_mono,
            FontWeight::Regular,
            false,
            Some(inner_w),
        );

        // Line 3: 3px context bar + tokens + patch stats
        let l3_y = l2_y + 24.0;
        let mut right_str_w = measurer.measure_width(&ag.tokens_label, meta_tm.size, true);
        let add_s = format!("+{}", ag.added);
        let del_s = format!("−{}", ag.removed);
        let has_patch = ag.added > 0 || ag.removed > 0;
        if has_patch {
            right_str_w += 8.0 + measurer.measure_width(&add_s, meta_tm.size, true) + 6.5 + measurer.measure_width(&del_s, meta_tm.size, true);
        }
        let bar_w = (inner_w - right_str_w - 8.0).max(24.0);
        let bar_r = Rect::new(card.x + pad_x, l3_y + 5.5, bar_w, 3.0);
        scene.fill_rect(bar_r, pal.line2, 1.5);
        let fill_w = (bar_w * ag.context_fraction.clamp(0.0, 1.0)).max(2.0);
        scene.fill_rect(Rect::new(bar_r.x, bar_r.y, fill_w, 3.0), pal.fg2, 1.5);
        let tick_x = bar_r.x + bar_w * ag.handoff_fraction.clamp(0.1, 0.95);
        scene.fill_rect(Rect::new(tick_x, bar_r.y - 2.0, 1.0, 7.0), pal.fg3, 0.5);

        let mut rx = card.right() - pad_x;
        if has_patch {
            let dw = measurer.measure_width(&del_s, meta_tm.size, true);
            scene.text(rx - dw, l3_y - 1.0, &del_s, pal.red, meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);
            rx -= dw + 6.5;
            let aw = measurer.measure_width(&add_s, meta_tm.size, true);
            scene.text(rx - aw, l3_y - 1.0, &add_s, pal.green, meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);
            rx -= aw + 8.0;
        }
        let tw = measurer.measure_width(&ag.tokens_label, meta_tm.size, true);
        scene.text(rx - tw, l3_y - 1.0, &ag.tokens_label, pal.fg3, meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);

        hit(scene, card, "team:peek", &ag.session_uid);
    }

    y + card_h + 18.0
}

fn draw_compact_bento_card(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    ag: &BentoAgentCard,
    card: Rect,
    now_ms: u64,
) {
    let hit_id = format!("team:peek:{}", ag.session_uid);
    let motion = scene.motion(&hit_id);
    if ag.selected {
        scene.fill_rect(card, pal.bg2, R_CARD);
        scene.stroke_rect(card, if ag.needs_approval { pal.amber_line } else { pal.line3 }, 1.0, R_CARD, false);
    } else {
        scene.fill_rect(card, pal.bg1, R_CARD);
        let border = if ag.needs_approval {
            pal.amber_line
        } else if motion.hover > 0.0 {
            pal.line2
        } else {
            pal.line
        };
        scene.stroke_rect(card, border, 1.0, R_CARD, false);
    }
    scene.mark_hit_styled(&hit_id);

    let ui_tm = TypeRole::Ui.metrics();
    let pad_x = 10.0;
    let inner_w = (card.w - pad_x * 2.0).max(20.0);
    // Line 1: name + status dot/spinner
    let l1_y = card.y + 8.0;
    let clipped_name = truncate_end(measurer, &ag.name, ui_tm.size, false, (inner_w - 16.0).max(20.0));
    scene.text(
        card.x + pad_x,
        l1_y,
        clipped_name,
        pal.fg1,
        ui_tm.size,
        ui_tm.line_height,
        false,
        FontWeight::Medium,
        false,
        Some((inner_w - 16.0).max(20.0)),
    );
    if ag.needs_approval {
        scene.fill_rect(
            Rect::new(card.right() - pad_x - 7.0, l1_y + 5.5, 7.0, 7.0),
            pal.amber_dot,
            3.5,
        );
    } else if ag.running {
        let phase = ((now_ms as f32 / 900.0) * 360.0) % 360.0;
        scene.spinner(card.right() - pad_x - 6.0, l1_y + 9.0, 4.5, pal.accent, phase);
    } else {
        scene.fill_rect(
            Rect::new(card.right() - pad_x - 6.0, l1_y + 6.0, 6.0, 6.0),
            pal.fg3,
            3.0,
        );
    }

    // Line 2: short context bar
    let bar_r = Rect::new(card.x + pad_x, card.y + 32.0, inner_w, 3.0);
    scene.fill_rect(bar_r, pal.line2, 1.5);
    let fill_w = (bar_r.w * ag.context_fraction.clamp(0.0, 1.0)).max(2.0);
    scene.fill_rect(Rect::new(bar_r.x, bar_r.y, fill_w, 3.0), pal.fg2, 1.5);

    hit(scene, card, "team:peek", &ag.session_uid);
}

fn draw_bento_overflow_card(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    extra: usize,
    card: Rect,
) {
    let hit_id = "inspector:tab:team".to_owned();
    let motion = scene.motion(&hit_id);
    scene.fill_rect(
        card,
        if motion.hover > 0.0 { pal.hover } else { pal.bg1 },
        R_CARD,
    );
    scene.stroke_rect(card, pal.line, 1.0, R_CARD, false);
    scene.mark_hit_styled(&hit_id);

    let meta_tm = TypeRole::mono_meta();
    let label = format!("+{extra}");
    let lw = measurer.measure_width(&label, meta_tm.size, true);
    scene.text(
        card.x + (card.w - lw) * 0.5,
        card.y + (card.h - meta_tm.line_height) * 0.5,
        &label,
        pal.fg2,
        meta_tm.size,
        meta_tm.line_height,
        true,
        FontWeight::Medium,
        false,
        None,
    );
    hit(scene, card, "inspector:tab", "team");
}

/// Renders the 2026 Single-Axis Work Stream with causal spine, prompt blocks, step rows,
/// 8-color inline diffs, command tails, error recovery cards, and approval cards.
/// What one frame of the stream produced.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StreamLayout {
    /// Height of the whole content, padding included.
    pub total_h: f32,
    pub sticky: Option<(usize, f32, f32)>,
    pub sticky_bottom: f32,
    /// How far content above the viewport grew this frame. Adding it to the scroll offset keeps
    /// what the reader sees in place.
    pub scroll_delta: f32,
}

/// Draws the work stream. With `anchoring`, content above the viewport that changes height
/// moves the drawing by the same amount in the same frame, and `scroll_delta` reports it.
#[allow(clippy::too_many_arguments)]
pub fn render_work_stream(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    stage: Rect,
    scroll_y: f32,
    bento_scroll_x: f32,
    bento: &[BentoAgentCard],
    turns: &[StreamTurn],
    hovered_turn: Option<i64>,
    turn_menu: Option<i64>,
    fold: &mut StreamFold,
    turn_tops: &mut Vec<(i64, f32)>,
    now_ms: u64,
    narrow: bool,
    bottom_pad: f32,
    anchoring: bool,
    read_only: bool,
    keys: Keycaps,
    collect_selection: bool,
) -> StreamLayout {
    turn_tops.clear();
    fold.newest_turn = turns.last().map(|t| t.node_id);
    fold.deferred_split_menu = None;
    fold.approval_collapse.begin_frame();
    fold.pause_collapse.set_reduced_motion(fold.reduced_motion);
    fold.pause_collapse.begin_frame();
    let (axis_x, axis_w) = single_axis_bounds(stage.x, stage.w, narrow);
    scene.push_clip(stage);
    if collect_selection {
        scene.begin_selectable_text();
    }

    let mut y = stage.y + 16.0 - scroll_y;
    let mut start_y = y;
    let mut scroll_delta = 0.0_f32;
    let anchor = if anchoring { fold.anchor } else { None };
    fold.piece_tops.clear();

    if !bento.is_empty() {
        y = render_bento_strip(scene, pal, measurer, bento, axis_x, y, axis_w, now_ms, narrow, bento_scroll_x);
    }

    let mut sticky_candidate: Option<(usize, f32, f32)> = None;
    struct TurnSpineInfo {
        t_idx: usize,
        top: f32,
        bottom: f32,
        node_cy: f32,
        first_card_top: Option<f32>,
        is_fork: bool,
        is_live: bool,
        is_error: bool,
        is_approval: bool,
    }
    let mut spine_infos: Vec<TurnSpineInfo> = Vec::with_capacity(turns.len());
    fold.frame_hovered_turn = hovered_turn;
    fold.frame_turn_menu = turn_menu;
    fold.frame_read_only = read_only;
    fold.plan_row_tops.clear();
    fold.ask_card_bounds.clear();

    // At the anchor piece, compares its offset with last frame and shifts the rest of the frame
    // so the piece stays where the reader saw it.
    // Evaluates to the shift it applied, which the caller also applies to the turn it draws.
    macro_rules! anchor_piece {
        ($key:expr) => {{
            let key: PieceKey = $key;
            let mut shift = 0.0_f32;
            if let Some((akey, old)) = anchor
                && akey == key
            {
                let delta = (y - start_y) - old;
                if delta.abs() > 0.01 {
                    y -= delta;
                    start_y -= delta;
                    scroll_delta += delta;
                    shift = delta;
                    for info in spine_infos.iter_mut() {
                        info.top -= delta;
                        info.bottom -= delta;
                        info.node_cy -= delta;
                        if let Some(t) = info.first_card_top.as_mut() {
                            *t -= delta;
                        }
                    }
                }
            }
            fold.piece_tops.push((key, y - start_y));
            shift
        }};
    }

    for (t_idx, turn) in turns.iter().enumerate() {
        let _ = anchor_piece!((turn.node_id, -1));
        let mut turn_top = y;
        turn_tops.push((turn.node_id, turn_top - start_y));

        scene.set_selectable_owner(turn.node_id, 0);
        // 1. Prompt block. Hidden for `Implement` turns where the Plan row stands in as proxy.
        let prompt_bottom = if turn.hide_prompt {
            turn_top
        } else {
            let relay = fold.relay_alpha(turn.node_id, now_ms);
            if relay < 0.999 {
                scene.push_layer(relay, 1.0, (axis_x, turn_top), (0.0, 0.0));
            }
            let pb = if let Some(wake) = &turn.wake {
                render_wake_row(scene, pal, measurer, turn.node_id, wake, axis_x, turn_top,
                    axis_w, hovered_turn == Some(turn.node_id), narrow, read_only)
            } else { render_prompt_block(
                scene,
                pal,
                measurer,
                turn,
                axis_x,
                turn_top,
                axis_w,
                hovered_turn == Some(turn.node_id),
                turn_menu == Some(turn.node_id),
                narrow,
                fold.copy_check(turn.node_id, now_ms),
                read_only,
            ) };
            if relay < 0.999 {
                scene.pop_layer();
            }
            pb + 4.0
        };
        y = prompt_bottom;

        // 2. Reply pieces in the order the run produced them. Steps fold into work rows.
        let mut first_card_top: Option<f32> = None;
        let last_prose = turn.blocks.iter().rposition(|b| matches!(b, TurnBlock::Prose(_)));
        let mut prev: Option<PieceKind> = None;
        let mut gap = |next: PieceKind| -> f32 {
            let g = match (prev, next) {
                (None, PieceKind::Prose) => 6.0,
                (None, _) => 2.0,
                (Some(PieceKind::Row), PieceKind::Row) => 0.0,
                (Some(_), PieceKind::Card) | (Some(PieceKind::Card), _) => 10.0,
                _ => 8.0,
            };
            prev = Some(next);
            g
        };
        let prose_w = axis_w.min(PROSE_MAX_W);
        for (p_idx, piece) in layout_turn(turn).into_iter().enumerate() {
            let shift = anchor_piece!((turn.node_id, p_idx as i64));
            turn_top -= shift;
            if let Some(t) = first_card_top.as_mut() {
                *t -= shift;
            }
            match piece {
                TurnPiece::Block(bi) => {
                    scene.set_selectable_owner(turn.node_id, (bi + 1) as u32);
                    let block = &turn.blocks[bi];
                    y += gap(PieceKind::of(block));
                    match block {
                        TurnBlock::Prose(text) => {
                            let caret = (turn.show_caret && Some(bi) == last_prose && bi + 1 == turn.blocks.len())
                                .then_some(turn.caret_alpha);
                            y = crate::prose::render(scene, pal, measurer, text, axis_x, y, prose_w, caret);
                        }
                        TurnBlock::Milestone(m) => {
                            y = render_milestone_row(scene, pal, measurer, m, axis_x, y, axis_w);
                        }
                        TurnBlock::Card(card) => {
                            if first_card_top.is_none()
                                && !matches!(card, StreamCard::PlanRow(_) | StreamCard::AskRow(_))
                            {
                                first_card_top = Some(y);
                            }
                            let card_start_y = y;
                            y = render_stream_card(scene, pal, measurer, card, turn.node_id, axis_x, y, axis_w, fold, now_ms, narrow, keys);
                            match card {
                                StreamCard::PlanRow(row) => {
                                    fold.plan_row_tops.insert(row.node_id, card_start_y - start_y);
                                }
                                StreamCard::AskCard(ask) => {
                                    fold.ask_card_bounds.insert(
                                        ask.call_node_id,
                                        (card_start_y - start_y, y - start_y),
                                    );
                                }
                                _ => {}
                            }
                        }
                        TurnBlock::Thought { .. } | TurnBlock::Tool(_) => {
                            y = render_step(scene, pal, measurer, turn, bi, &[], axis_x, y, axis_w, fold, now_ms);
                        }
                    }
                }
                TurnPiece::Step { idx, narration, tail, .. } => {
                    y += gap(PieceKind::Row);
                    let opened = step_open(&turn.blocks[idx], fold);
                    y = render_step(scene, pal, measurer, turn, idx, &narration, axis_x, y, axis_w, fold, now_ms);
                    if !opened && let Some(t) = tail
                        && let TurnBlock::Prose(text) = &turn.blocks[t]
                    {
                        y += gap(PieceKind::Prose);
                        scene.set_selectable_owner(turn.node_id, (t + 1) as u32);
                        y = crate::prose::render(scene, pal, measurer, text, axis_x, y, prose_w, None);
                    }
                }
                TurnPiece::Work(seg) => {
                    y += gap(PieceKind::Row);
                    let key = (turn.node_id, seg.ordinal);
                    let opened = fold.work.contains(&key);
                    let current = fold.hold_current(key, seg.current.clone(), now_ms);
                    y = render_work_row(scene, pal, measurer, &seg, current.as_ref(), turn.node_id, axis_x, y, axis_w, opened);
                    let fkey = FoldKey::Work(key.0, key.1);
                    let shown = fold.revealed(fkey, opened, now_ms);
                    if shown > 0.0 {
                        let top = y;
                        let (bottom, settle) = reveal_body(scene, stage, top, shown, opened, |scene| {
                            render_step_list(scene, pal, measurer, turn, &seg.items, axis_x, top, axis_w, &mut *fold, now_ms)
                        });
                        y = bottom;
                        if settle {
                            fold.settle(fkey);
                        }
                    } else if let Some(t) = seg.tail
                        && let TurnBlock::Prose(text) = &turn.blocks[t]
                    {
                        y += gap(PieceKind::Prose);
                        scene.set_selectable_owner(turn.node_id, (t + 1) as u32);
                        y = crate::prose::render(scene, pal, measurer, text, axis_x, y, prose_w, None);
                    }
                }
                TurnPiece::Exposed(bi) => match exposed_card(&turn.blocks[bi]) {
                    Some(card) => {
                        scene.set_selectable_owner(turn.node_id, (bi + 1) as u32);
                        y += gap(PieceKind::Card);
                        y = render_stream_card(scene, pal, measurer, &card, turn.node_id, axis_x, y, axis_w, fold, now_ms, narrow, keys);
                    }
                    None => {
                        y += gap(PieceKind::Row);
                        y = render_step(scene, pal, measurer, turn, bi, &[], axis_x, y, axis_w, fold, now_ms);
                    }
                },
            }
        }

        if !turn.is_live
            && let Some(receipt) = turn.receipt.as_ref()
        {
            let alpha = fold.receipt_alpha(turn.node_id, now_ms);
            y = render_receipt(scene, pal, measurer, receipt, turn.node_id, axis_x, y + RECEIPT_GAP, axis_w, narrow, alpha);
        }

        let turn_bottom = y;
        spine_infos.push(TurnSpineInfo {
            t_idx,
            top: turn_top,
            bottom: turn_bottom,
            node_cy: turn_top + if turn.wake.is_some() { 14.0 } else if turn.hide_prompt { 16.0 } else { 22.0 },
            first_card_top,
            is_fork: turn.is_fork,
            is_live: turn.is_live,
            is_error: turn.is_error,
            is_approval: turn.is_approval,
        });

        y += crate::layout_row::TURN_GAP_Y;
    }

    // Draw continuous causal spine, turn nodes, and end marks (3.5px visual gap around nodes)
    let spine_x = axis_x - if narrow { 16.0 } else { SPINE_OFFSET_X };
    let node_cx = spine_x + 1.0;
    for (idx, info) in spine_infos.iter().enumerate() {
        let next_node_cy = spine_infos.get(idx + 1).map(|n| n.node_cy);
        let spine_start = info.node_cy + if info.is_fork { 9.0 } else { 8.5 };
        let spine_end = if info.is_error {
            let ey = info.first_card_top.unwrap_or(info.top + 52.0) + 18.0;
            ey - 9.0
        } else if info.is_approval {
            let ey = info.first_card_top.unwrap_or(info.top + 52.0) + 22.0;
            ey - 8.0
        } else if info.is_live {
            let ey = info.bottom - 10.5;
            ey - 8.5
        } else if let Some(ncy) = next_node_cy {
            ncy - 9.0
        } else {
            info.bottom - 4.0
        };
        let spine_h = (spine_end - spine_start).max(0.0);
        if spine_h > 0.0 {
            let spine_col = if (info.is_live || info.is_approval) && !info.is_error {
                pal.accent
            } else {
                pal.line2
            };
            scene.fill_rect(
                Rect::new(spine_x, spine_start, SPINE_W, spine_h),
                spine_col,
                1.0,
            );
        }

        // Turn node (circle or rotated 45deg fork diamond)
        let node_cy = info.node_cy;
        if info.is_fork {
            let r = 5.5;
            let d = PathData::new()
                .move_to(node_cx, node_cy - r)
                .line_to(node_cx + r, node_cy)
                .line_to(node_cx, node_cy + r)
                .line_to(node_cx - r, node_cy)
                .close();
            scene.path(&d, pal.fg1, None);
        } else {
            scene.fill_rect(Rect::new(node_cx - 6.0, node_cy - 6.0, 12.0, 12.0), pal.bg1, 6.0);
            scene.fill_rect(Rect::new(node_cx - 4.5, node_cy - 4.5, 9.0, 9.0), pal.fg1, 4.5);
        }

        // End mark (priority: error > approval > live spinner)
        if info.is_error {
            let ey = info.first_card_top.unwrap_or(info.top + 52.0) + 18.0;
            scene.fill_rect(Rect::new(node_cx - 8.0, ey - 8.0, 16.0, 16.0), pal.bg1, 8.0);
            scene.icon(IconId::X, Rect::new(node_cx - 7.0, ey - 7.0, 14.0, 14.0), pal.red, ICON_STROKE);
        } else if info.is_approval {
            let ey = info.first_card_top.unwrap_or(info.top + 52.0) + 22.0;
            scene.fill_rect(Rect::new(node_cx - 6.0, ey - 6.0, 12.0, 12.0), pal.bg1, 6.0);
            scene.fill_rect(Rect::new(node_cx - 3.5, ey - 3.5, 7.0, 7.0), pal.amber_dot, 3.5);
        } else if info.is_live && !fold.waiting_job {
            let ey = info.bottom - 10.5;
            scene.fill_rect(Rect::new(node_cx - 8.0, ey - 8.0, 16.0, 16.0), pal.bg1, 8.0);
            let phase = ((now_ms as f32 / 900.0) * 360.0) % 360.0;
            scene.spinner(node_cx, ey, 5.5, pal.accent, phase);
        }
    }

    // Sticky prompt header check: only stick while this turn still has substantial content below stage.y
    for (idx, info) in spine_infos.iter().enumerate() {
        if info.top < stage.y && info.bottom > stage.y + STICKY_HEADER_H + 64.0 {
            let next_top = spine_infos
                .get(idx + 1)
                .map_or(f32::INFINITY, |n| n.top);
            if next_top > stage.y {
                let push_up = (STICKY_HEADER_H - (next_top - stage.y)).max(0.0);
                sticky_candidate = Some((info.t_idx, info.top, push_up));
            }
        }
    }

    let mut sticky_bottom = stage.y;
    if let Some((t_idx, _, push_up)) = sticky_candidate
        && let Some(turn) = turns.get(t_idx)
        && turn.wake.is_none()
    {
        render_sticky_prompt_bar(scene, pal, measurer, turn, stage, axis_x, axis_w, push_up, narrow);
        sticky_bottom += STICKY_HEADER_H - push_up;
    }

    scene.pop_clip();
    fold.approval_collapse.end_frame(now_ms);
    fold.pause_collapse.end_frame(now_ms);
    let total_h = (y - start_y) + bottom_pad;
    // The new anchor is the last piece that starts at or above the viewport top.
    let view_top = scroll_y + scroll_delta - 16.0;
    fold.anchor = fold
        .piece_tops
        .iter()
        .rev()
        .find(|(_, top)| *top <= view_top)
        .copied();
    fold.gc(now_ms);
    StreamLayout {
        total_h,
        sticky: sticky_candidate,
        sticky_bottom,
        scroll_delta,
    }
}

/// Draws a row body revealed to `shown` of its height, clipped from the top down. A body taller
/// than the viewport moves straight to its end. Returns the bottom edge and whether the motion
/// ended early.
fn reveal_body(
    scene: &mut SceneBuilder,
    stage: Rect,
    top: f32,
    shown: f32,
    open: bool,
    mut draw: impl FnMut(&mut SceneBuilder) -> f32,
) -> (f32, bool) {
    if shown >= 0.999 {
        return (draw(scene), false);
    }
    let mut probe = SceneBuilder::new(scene.viewport_width(), scene.viewport_height(), 1.0);
    let full = (draw(&mut probe) - top).max(0.0);
    if full > stage.h {
        return (if open { draw(scene) } else { top }, true);
    }
    let h = full * shown;
    scene.push_clip(Rect::new(stage.x, top, stage.w, h));
    draw(scene);
    scene.pop_clip();
    (top + h, false)
}

fn render_prompt_line_with_mentions(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    line: &str,
    mut x: f32,
    y: f32,
) {
    let prompt_tm = TypeRole::Prompt.metrics();
    let mono_tm = TypeRole::Mono.metrics();
    let mut i = 0;
    let bytes = line.as_bytes();
    let mut plain_start = 0;
    while let Some(&ch) = bytes.get(i) {
        let at_boundary = i == 0 || bytes.get(i - 1).is_some_and(|b| b.is_ascii_whitespace());
        let is_sigil = (ch == b'@' || ch == b'/') && at_boundary;
        if is_sigil {
            let mut end = i + 1;
            while bytes.get(end).is_some_and(|b| !b.is_ascii_whitespace()) {
                end += 1;
            }
            if end > i + 1
                && let Some(tok) = line.get(i..end)
            {
                if i > plain_start
                    && let Some(plain) = line.get(plain_start..i)
                {
                    scene.selectable_text(Rect::new(x, y, 0.0, prompt_tm.line_height), plain,
                        pal.fg1, measurer, prompt_tm, FontWeight::Medium, false, None);
                    x += measurer.measure_weighted(plain, prompt_tm.size, false, FontWeight::Medium);
                }
                let pw = measurer.measure_width(tok, mono_tm.size, true) + 8.0;
                let pill_r = Rect::new(x, y + 1.0, pw, 20.0);
                scene.fill_rect(pill_r, pal.sel, 4.0);
                scene.text(
                    pill_r.x + 4.0,
                    pill_r.y + 0.5,
                    tok,
                    pal.fg1,
                    mono_tm.size,
                    mono_tm.line_height,
                    true,
                    FontWeight::Regular,
                    false,
                    None,
                );
                scene.record_selectable_text(Rect::new(pill_r.x + 4.0, y, 0.0, prompt_tm.line_height),
                    tok, measurer, mono_tm, FontWeight::Regular);
                if let Some(rest) = tok.strip_prefix('@')
                    && rest != "diff"
                {
                    let target = rest.split(":L").next().unwrap_or(rest);
                    if !target.is_empty() {
                        hit(scene, pill_r, "topbar:changes", target.to_owned());
                    }
                }
                x += pw + 2.0;
                i = end;
                plain_start = end;
                continue;
            }
        }
        i += 1;
        while i < bytes.len() && !line.is_char_boundary(i) {
            i += 1;
        }
    }
    if plain_start < line.len()
        && let Some(tail) = line.get(plain_start..)
    {
        scene.selectable_text(Rect::new(x, y, 0.0, prompt_tm.line_height), tail,
            pal.fg1, measurer, prompt_tm, FontWeight::Medium, false, None);
    } else if line.is_empty() {
        scene.record_selectable_text(Rect::new(x, y, 0.0, prompt_tm.line_height), "",
            measurer, prompt_tm, FontWeight::Medium);
    }
}

#[allow(clippy::too_many_arguments)]
fn render_prompt_block(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    turn: &StreamTurn,
    x: f32,
    y: f32,
    w: f32,
    is_hovered: bool,
    menu_open: bool,
    narrow: bool,
    copied: Option<f32>,
    read_only: bool,
) -> f32 {
    let prompt_tm = TypeRole::Prompt.metrics();
    let pad_l = 14.0;
    let pad_r = if narrow { 16.0 } else { 10.0 };
    let pad_v = 11.0;

    // Right aux cluster width
    let sib_w: f32 = if turn.sibling_total > 1 { 58.0 } else { 0.0 };
    let picked_w: f32 = if turn.picked_up { 82.0 } else { 0.0 };
    let aux_w = sib_w.max(picked_w) + if narrow { 26.0 } else { 0.0 };

    let text_max_w = (w - pad_l - pad_r - aux_w - 12.0).max(120.0);
    let prefix_w = if let Some(rcpt) = &turn.recipient {
        measurer.measure_weighted(rcpt, 13.0, false, FontWeight::Medium) + 18.0
    } else {
        0.0
    };
    let lines: Vec<_> = wrap_text_lines_with_breaks(
        measurer, &turn.prompt, (text_max_w - prefix_w).max(80.0), prompt_tm.size, false,
    ).collect();
    let text_h = (lines.len().max(1) as f32) * prompt_tm.line_height;
    let thumbs = thumb_layout(&turn.attachments, w - pad_l - pad_r, narrow);
    let att_h = thumbs.iter().map(|r| r.bottom()).fold(0.0_f32, f32::max);
    let att_h = if att_h > 0.0 { att_h + 8.0 } else { 0.0 };
    let box_h = pad_v * 2.0 + text_h + att_h;
    let card = Rect::new(x, y, w, box_h);

    let hit_id = format!("turn:prompt:{}", turn.node_id);

    scene.fill_rect(card, pal.bg2, R_CARD);
    scene.push_hit(HitRegion {
        id: hit_id,
        rect: card,
        cursor: CursorKind::Default,
        action: "turn:hover".to_owned(),
        payload: turn.node_id.to_string(),
    });

    // Recipient token (`@Everyone` / `@Lead`)
    let mut tx = card.x + pad_l;
    let ty = card.y + pad_v;
    if let Some(rcpt) = &turn.recipient {
        let rw = measurer.measure_weighted(rcpt, 13.0, false, FontWeight::Medium) + 12.0;
        let tok_r = Rect::new(tx, ty + 1.0, rw, 20.0);
        scene.fill_rect(tok_r, pal.sel, 5.0);
        scene.text(
            tok_r.x + 6.0,
            tok_r.y + 1.0,
            rcpt,
            pal.fg1,
            13.0,
            18.0,
            false,
            FontWeight::Medium,
            false,
            None,
        );
        tx += rw + 6.0;
    }

    let start = scene.selectable_len();
    for (li, (line, after)) in lines.into_iter().enumerate() {
        let line_start = scene.selectable_len();
        let lx = if li == 0 { tx } else { card.x + pad_l };
        render_prompt_line_with_mentions(
            scene,
            pal,
            measurer,
            line,
            lx,
            ty + (li as f32) * prompt_tm.line_height,
        );
        scene.selectable_break(line_start, SpanBreak::from_whitespace(after));
    }
    scene.selectable_break(start, SpanBreak::Block);

    // Thumbnails, 8 px below the text. A click or Space opens the viewer.
    let ay = ty + text_h + 8.0;
    for (idx, (att, tr)) in turn.attachments.iter().zip(&thumbs).enumerate() {
        let r = Rect::new(card.x + pad_l + tr.x, ay + tr.y, tr.w, tr.h);
        scene.fill_rect(r, pal.well, R_CHIP);
        if att.is_image() {
            scene.image_cover(&att.content_hash, r, R_CHIP);
            let id_payload = format!("{}:{idx}", turn.node_id);
            let id = format!("viewer:open:{id_payload}");
            let m = scene.motion(&id);
            scene.mark_hit_styled(&id);
            if m.hover > 0.0 {
                scene.fill_rect(r, pal.hover.faded(m.hover), R_CHIP);
            }
            crate::ui::hit_with_tooltip(scene, r, "viewer:open", id_payload, crate::lightbox::tooltip_caption(measurer, &att.viewer_item()), None);
        } else {
            let icon = 16.0;
            scene.icon(IconId::File, Rect::new(r.x + (r.w - icon) * 0.5, r.y + (r.h - icon) * 0.5 - 6.0, icon, icon), pal.fg2, ICON_STROKE);
            let ext = att
                .name
                .rsplit_once('.')
                .map(|(_, e)| e.to_ascii_lowercase())
                .or_else(|| att.mime.split_once('/').map(|(_, sub)| sub.to_owned()))
                .unwrap_or_default();
            let tm = TypeRole::mono_meta();
            let ew = measurer.measure_width(&ext, tm.size, true);
            if ew < r.w - 4.0 {
                scene.text(r.x + (r.w - ew) * 0.5, r.y + r.h * 0.5 + 4.0, &ext, pal.fg2, tm.size, tm.line_height, true, FontWeight::Regular, false, None);
            }
            crate::ui::hit_with_tooltip(scene, r, "turn:attachment", format!("{}:{idx}", turn.node_id), crate::lightbox::tooltip_caption(measurer, &att.viewer_item()), None);
        }
        scene.stroke_rect(r, pal.line, 1.0, R_CHIP, false);
    }

    // Right aux: sibling switcher + hover action cluster (or `···` on narrow) + `Picked up` badge
    let mut rx = card.right() - pad_r;
    if turn.picked_up {
        let bw = 21.5 + measurer.measure_width("Picked up", 11.0, false) + 9.0;
        let br = Rect::new(rx - bw, ty + 1.0, bw, 20.0);
        scene.stroke_rect(br, pal.line, 1.0, R_PILL, false);
        scene.icon(IconId::Check, Rect::new(br.x + 6.5, br.y + 4.0, 12.0, 12.0), pal.fg2, ICON_STROKE);
        scene.text(br.x + 21.5, br.y + 2.0, "Picked up", pal.fg2, 11.0, 16.0, false, FontWeight::Regular, false, None);
        rx = br.x - 6.0;
    }

    if turn.sibling_total > 1 {
        let meta_tm = TypeRole::mono_meta();
        let next_r = Rect::new(rx - 18.0, ty + 3.0, 16.0, 16.0);
        scene.icon(IconId::ChevRight, Rect::new(next_r.x + 2.0, next_r.y + 2.0, 12.0, 12.0), pal.fg3, ICON_STROKE);
        hit(scene, next_r, "branch:next_sibling", turn.node_id.to_string());
        let label = format!("{}/{}", turn.sibling_idx, turn.sibling_total);
        let lw = measurer.measure_width(&label, meta_tm.size, true);
        scene.text(next_r.x - 6.0 - lw, ty + 3.0, &label, pal.fg3, meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);
        let prev_r = Rect::new(next_r.x - 10.0 - lw - 16.0, ty + 3.0, 16.0, 16.0);
        scene.icon(IconId::ChevLeft, Rect::new(prev_r.x + 2.0, prev_r.y + 2.0, 12.0, 12.0), pal.fg3, ICON_STROKE);
        hit(scene, prev_r, "branch:prev_sibling", turn.node_id.to_string());
        rx = prev_r.x - 4.0;
    }

    if narrow {
        let mr = Rect::new(rx - 22.0, ty, 22.0, 22.0);
        scene.icon(IconId::More, Rect::new(mr.x + 4.0, mr.y + 4.0, 14.0, 14.0), pal.fg3, ICON_STROKE);
        hit(scene, mr, "turn:more_menu", turn.node_id.to_string());
        rx = mr.x - 2.0;
    }
    if (narrow && menu_open) || (!narrow && is_hovered) {
        // A read-only view keeps only copy, which changes nothing.
        let acts = [
            (IconId::Copy, "turn:copy", "Copy"),
            (IconId::Undo, "turn:rewind", "Rewind"),
            (IconId::Fork, "turn:fork", "Fork"),
            (IconId::Pencil, "turn:edit", "Edit"),
        ];
        for (ic, act, name) in acts.into_iter().take(if read_only { 1 } else { 4 }) {
            let ar = Rect::new(rx - 22.0, ty, 22.0, 22.0);
            let act_id = format!("{act}:{}", turn.node_id);
            let motion = scene.motion(&act_id);
            scene.fill_rect(ar, pal.hover, 5.0);
            if motion.hover > 0.0 {
                scene.fill_rect(ar, pal.sel.faded(motion.hover), 5.0);
            }
            scene.mark_hit_styled(&act_id);
            let icon_r = Rect::new(ar.x + 4.0, ar.y + 4.0, 14.0, 14.0);
            match copied.filter(|_| act == "turn:copy") {
                // A copy shows a check in place of the key for a moment, with no toast.
                Some(a) => {
                    if a < 1.0 {
                        scene.icon(ic, icon_r, pal.fg2.faded(1.0 - a), ICON_STROKE);
                    }
                    scene.icon(IconId::Check, icon_r, pal.fg2.faded(a), ICON_STROKE);
                }
                None => scene.icon(ic, icon_r, pal.fg2, ICON_STROKE),
            }
            let keycap = (act == "turn:rewind").then_some("z");
            crate::ui::hit_with_tooltip(scene, ar, act, turn.node_id.to_string(), name, keycap);
            rx = ar.x - 2.0;
        }
    }

    card.bottom()
}

#[allow(clippy::too_many_arguments)]
fn render_wake_row(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    node_id: i64,
    wake: &vf_harness_proto::jobs::JobWakeMeta,
    x: f32,
    y: f32,
    w: f32,
    hovered: bool,
    narrow: bool,
    read_only: bool,
) -> f32 {
    use crate::perm_rules::truncate_middle;
    let row = Rect::new(x, y, w, 28.0);
    let cy = y + 14.0;
    scene.push_hit(HitRegion {
        id: format!("turn:hover:{node_id}"),
        rect: row,
        cursor: CursorKind::Default,
        action: "turn:hover".to_owned(),
        payload: node_id.to_string(),
    });
    hit_styled(scene, row, "proc:wake", wake.call_node_id.to_string(), HitHoverStyle::Solid { radius: 6.0 });
    scene.icon(IconId::Terminal, Rect::new(x + 8.0, cy - 7.0, 14.0, 14.0), pal.fg3, ICON_STROKE);
    let actions = (hovered || narrow) && !read_only;
    let content_w = (w - 36.0 - if actions { 54.0 } else { 0.0 }).max(0.0);
    let reason = truncate_end(measurer, &wake.reason, 11.0, false, content_w * 0.52);
    let reason_w = measurer.measure_width(&reason, 11.0, false);
    let cmd_w = (content_w - reason_w - 8.0).max(0.0);
    let cmd = truncate_middle(measurer, &wake.command, 12.0, true, cmd_w);
    let cmd_x = x + 28.0;
    scene.text(cmd_x, cy - 9.0, &cmd, pal.fg2, 12.0, 18.0, true, FontWeight::Regular, false, Some(cmd_w));
    let cmd_width = measurer.measure_width(&cmd, 12.0, true).min(cmd_w);
    scene.text(cmd_x + cmd_width + 8.0, cy - 8.0, reason, pal.fg3, 11.0, 16.0,
        false, FontWeight::Regular, false, Some(reason_w));
    if actions {
        for (idx, (icon, action, label)) in [
            (IconId::Undo, "turn:rewind", "Rewind"),
            (IconId::Fork, "turn:fork", "Fork"),
        ].into_iter().enumerate() {
            let rect = Rect::new(row.right() - 50.0 + 24.0 * idx as f32, y + 2.0, 24.0, 24.0);
            scene.icon(icon, Rect::new(rect.x + 5.0, rect.y + 5.0, 14.0, 14.0), pal.fg2, ICON_STROKE);
            crate::ui::hit_with_tooltip(scene, rect, action, node_id.to_string(), label, None);
            scene.set_hit_hover(&format!("{action}:{node_id}"), HitHoverStyle::Solid { radius: 6.0 });
        }
    }
    row.bottom()
}

#[allow(clippy::too_many_arguments)]
fn render_sticky_prompt_bar(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    turn: &StreamTurn,
    stage: Rect,
    axis_x: f32,
    axis_w: f32,
    push_up: f32,
    narrow: bool,
) {
    let bar = Rect::new(stage.x, stage.y - push_up, stage.w, STICKY_HEADER_H);
    scene.fill_rect(bar, pal.bg1, 0.0);
    scene.line(bar.x, bar.bottom() - 0.5, bar.right(), bar.bottom() - 0.5, pal.line, 1.0);

    let spine_x = axis_x - if narrow { 16.0 } else { SPINE_OFFSET_X } + 1.0;
    let cy = bar.y + bar.h * 0.5;
    if turn.is_fork {
        let r = 5.0;
        let d = PathData::new()
            .move_to(spine_x, cy - r)
            .line_to(spine_x + r, cy)
            .line_to(spine_x, cy + r)
            .line_to(spine_x - r, cy)
            .close();
        scene.path(&d, pal.fg1, None);
    } else {
        scene.fill_rect(Rect::new(spine_x - 4.5, cy - 4.5, 9.0, 9.0), pal.fg1, 4.5);
    }

    let ui_tm = TypeRole::Ui.metrics();
    let meta_tm = TypeRole::mono_meta();
    let plan_prog = turn.plan_progress();
    let show_plan_right = turn.is_live
        && plan_prog
            .as_ref()
            .is_some_and(|(_, _, _, total)| *total > 0);
    let title_src = if turn.hide_prompt {
        plan_prog
            .as_ref()
            .map_or(turn.prompt.as_str(), |(_, title, _, _)| title.as_str())
    } else {
        turn.prompt.as_str()
    };
    let right_reserve = if show_plan_right { 92.0 } else { 80.0 };
    let clipped = truncate_end(measurer, title_src, ui_tm.size, false, (axis_w - right_reserve).max(80.0));
    scene.text(
        axis_x,
        cy - ui_tm.line_height * 0.5,
        clipped,
        pal.fg1,
        ui_tm.size,
        ui_tm.line_height,
        false,
        FontWeight::Medium,
        false,
        Some((axis_w - right_reserve).max(80.0)),
    );
    // The bar spans the stage edge to edge, so its hover is square.
    hit_styled(scene, bar, "turn:scroll_to", turn.node_id.to_string(), HitHoverStyle::Neutral { radius: 0.0 });
    if show_plan_right
        && let Some((plan_node_id, _, done, total)) = plan_prog
    {
        let ratio = format!("{done}/{total}");
        let rw = measurer.measure_width(&ratio, meta_tm.size, true);
        let rx = axis_x + axis_w;
        let btn_w = 12.0 + 5.0 + rw + 10.0;
        let btn_r = Rect::new(rx - btn_w, cy - 11.0, btn_w, 22.0);
        scene.icon(
            IconId::Checklist,
            Rect::new(btn_r.x + 5.0, cy - 6.0, 12.0, 12.0),
            pal.fg2,
            ICON_STROKE,
        );
        scene.text(
            btn_r.x + 22.0,
            cy - meta_tm.line_height * 0.5,
            &ratio,
            pal.fg2,
            meta_tm.size,
            meta_tm.line_height,
            true,
            FontWeight::Regular,
            false,
            None,
        );
        hit_styled(
            scene,
            btn_r,
            "plan:jump",
            plan_node_id.to_string(),
            HitHoverStyle::Neutral { radius: R_CHIP },
        );
    }
}

/// One turn as Markdown: the prompt as a quote, then the reply text. Steps and cards are left out.
pub fn turn_markdown(turn: &StreamTurn) -> String {
    let mut out = String::new();
    for line in turn.prompt.trim().lines() {
        if line.trim().is_empty() {
            out.push_str(">\n");
        } else {
            out.push_str("> ");
            out.push_str(line);
            out.push('\n');
        }
    }
    for block in &turn.blocks {
        if let TurnBlock::Prose(text) = block
            && !text.trim().is_empty()
        {
            out.push('\n');
            out.push_str(text.trim());
            out.push('\n');
        }
    }
    out
}

/// A whole conversation as Markdown, under its title.
pub fn conversation_markdown(title: &str, turns: &[StreamTurn]) -> String {
    let mut out = format!("# {}\n", title.trim());
    for turn in turns {
        out.push('\n');
        out.push_str(&turn_markdown(turn));
    }
    out
}

/// Formats a measured duration: `0.4s`, `12s`, `2m 5s`.
pub fn format_duration_ms(ms: u64) -> String {
    if ms < 10_000 {
        format!("{:.1}s", ms as f64 / 1000.0)
    } else if ms < 60_000 {
        format!("{}s", ms / 1000)
    } else {
        format!("{}m {}s", ms / 60_000, (ms / 1000) % 60)
    }
}

#[allow(clippy::too_many_arguments)]
fn render_thought_row(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    node_id: i64,
    duration_ms: Option<u64>,
    live: bool,
    expandable: bool,
    axis_x: f32,
    y: f32,
    axis_w: f32,
    expanded: bool,
) -> f32 {
    let row = Rect::new(axis_x - 8.0, y, axis_w + 16.0, 28.0);
    let ui_tm = TypeRole::Ui.metrics();
    let cy = row.y + 14.0;
    let mut lx = axis_x;
    if expandable {
        scene.icon(
            if expanded { IconId::ChevDown } else { IconId::ChevRight },
            Rect::new(lx, cy - 6.5, 11.0, 11.0),
            pal.fg3,
            ICON_STROKE,
        );
    }
    lx += 18.0;
    // The spine end carries the turn's only spinner.
    scene.icon(IconId::Spark, Rect::new(lx, cy - 8.0, 16.0, 16.0), pal.fg2, ICON_STROKE);
    lx += 22.0;
    let label = match (live, duration_ms) {
        (true, _) => "Thinking".to_owned(),
        (false, Some(ms)) => format!("Thought {}", format_duration_ms(ms)),
        (false, None) => "Thought".to_owned(),
    };
    scene.text(lx, cy - ui_tm.line_height * 0.5, &label, pal.fg2, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, None);
    if expandable {
        hit(scene, row, "turn:toggle_step", node_id.to_string());
    }
    row.bottom()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PieceKind {
    Row,
    Prose,
    Card,
}

impl PieceKind {
    fn of(block: &TurnBlock) -> Self {
        match block {
            TurnBlock::Prose(_) => Self::Prose,
            TurnBlock::Card(StreamCard::PlanRow(_) | StreamCard::AskRow(_)) => Self::Row,
            TurnBlock::Card(_) => Self::Card,
            _ => Self::Row,
        }
    }
}

impl StreamFold {
    /// Where the piece `key` was drawn last frame: its top and the next piece's key and top, as
    /// offsets from the start of the stream content. `key` is `(turn, -1)` for a prompt and
    /// `(turn, index)` for a piece of its reply.
    pub fn piece_span(&self, key: (i64, i64)) -> Option<(f32, Option<((i64, i64), f32)>)> {
        let at = self.piece_tops.iter().position(|(k, _)| *k == key)?;
        let top = self.piece_tops.get(at)?.1;
        Some((top, self.piece_tops.get(at + 1).copied()))
    }

    /// Opens or closes a work row and starts its reveal.
    pub fn toggle_work(&mut self, key: (i64, usize), now_ms: u64) {
        let opening = self.work.insert(key);
        if !opening {
            self.work.remove(&key);
        }
        self.start_fold(FoldKey::Work(key.0, key.1), opening, now_ms);
    }

    /// Opens or closes a step row and starts its reveal.
    pub fn toggle_step(&mut self, node_id: i64, now_ms: u64) {
        let opening = self.steps.insert(node_id);
        if !opening {
            self.steps.remove(&node_id);
        }
        self.start_fold(FoldKey::Step(node_id), opening, now_ms);
    }

    /// Opens or closes a Plan row and starts its reveal.
    pub fn toggle_plan(&mut self, node_id: i64, now_ms: u64) {
        let opening = self.plan_open.insert(node_id);
        if !opening {
            self.plan_open.remove(&node_id);
        }
        self.start_fold(FoldKey::Plan(node_id), opening, now_ms);
    }

    /// Opens or closes a settled `ask_user` row and starts its reveal.
    pub fn toggle_ask(&mut self, call_node_id: i64, now_ms: u64) {
        let opening = self.ask_open.insert(call_node_id);
        if !opening {
            self.ask_open.remove(&call_node_id);
        }
        self.start_fold(FoldKey::Ask(call_node_id), opening, now_ms);
    }

    fn start_fold(&mut self, key: FoldKey, opening: bool, now_ms: u64) {
        if self.reduced_motion {
            self.anims.remove(&key);
            return;
        }
        let from = self.revealed(key, !opening, now_ms);
        self.anims.insert(key, FoldAnim { opening, start_ms: now_ms, from });
    }

    /// Revealed fraction of a row body: `1.0` open, `0.0` closed, between while it moves.
    fn revealed(&self, key: FoldKey, open: bool, now_ms: u64) -> f32 {
        let Some(a) = self.anims.get(&key).filter(|_| !self.reduced_motion) else {
            return if open { 1.0 } else { 0.0 };
        };
        let elapsed = now_ms.saturating_sub(a.start_ms) as f32;
        if a.opening {
            let t = (elapsed / FOLD_OPEN_MS as f32).clamp(0.0, 1.0);
            a.from + (1.0 - a.from) * (1.0 - (1.0 - t).powi(3))
        } else {
            let t = (elapsed / crate::tokens::M_EXIT as f32).clamp(0.0, 1.0);
            a.from * (1.0 - t * t * (3.0 - 2.0 * t))
        }
    }

    /// Ends the reveal of a body taller than the viewport, which moves straight to its end.
    fn settle(&mut self, key: FoldKey) {
        self.anims.remove(&key);
    }

    /// Whether a fold, a copy check or a relay fade still needs frames.
    pub fn is_animating(&self, now_ms: u64) -> bool {
        if self.reduced_motion {
            return false;
        }
        let fold = self.anims.values().any(|a| {
            let dur = if a.opening { FOLD_OPEN_MS } else { crate::tokens::M_EXIT };
            now_ms < a.start_ms.saturating_add(dur)
        });
        let relay = self
            .relay_in
            .values()
            .chain(self.receipt_in.as_ref())
            .any(|&at| now_ms < at.saturating_add(crate::tokens::M_ENTER));
        fold || relay || self.copy_check(0, now_ms).is_some()
    }

    /// Drops finished motion. Called once per frame after drawing.
    fn gc(&mut self, now_ms: u64) {
        self.anims.retain(|_, a| {
            let dur = if a.opening { FOLD_OPEN_MS } else { crate::tokens::M_EXIT };
            now_ms < a.start_ms.saturating_add(dur)
        });
        self.relay_in
            .retain(|_, at| now_ms < at.saturating_add(crate::tokens::M_ENTER));
        if self.receipt_in.is_some_and(|at| now_ms >= at.saturating_add(crate::tokens::M_ENTER)) {
            self.receipt_in = None;
        }
        if self
            .copied
            .is_some_and(|(_, at)| now_ms >= at.saturating_add(COPIED_MS))
        {
            self.copied = None;
        }
    }

    /// For the copy key of `turn` (any turn when `turn` is `0`): how far its check shows.
    fn copy_check(&self, turn: i64, now_ms: u64) -> Option<f32> {
        let (id, at) = self.copied?;
        if turn != 0 && id != turn {
            return None;
        }
        let elapsed = now_ms.saturating_sub(at);
        if elapsed >= COPIED_MS {
            return None;
        }
        if self.reduced_motion {
            return Some(1.0);
        }
        let fade = crate::tokens::M_HOVER as f32;
        let a = (elapsed as f32 / fade).min((COPIED_MS - elapsed) as f32 / fade);
        Some(a.clamp(0.0, 1.0))
    }

    /// Opacity of a turn's receipt line: the newest turn's fades in over `M_ENTER` after its
    /// run ends.
    fn receipt_alpha(&self, turn: i64, now_ms: u64) -> f32 {
        match self.receipt_in {
            Some(at) if !self.reduced_motion && self.newest_turn == Some(turn) => {
                let t = (now_ms.saturating_sub(at) as f32 / crate::tokens::M_ENTER as f32).clamp(0.0, 1.0);
                1.0 - (1.0 - t).powi(3)
            }
            _ => 1.0,
        }
    }

    /// Opacity of a prompt that fades in as the tray hands it over.
    fn relay_alpha(&self, turn: i64, now_ms: u64) -> f32 {
        match self.relay_in.get(&turn) {
            Some(&at) if !self.reduced_motion => {
                if now_ms < at {
                    0.0
                } else {
                    let t = (now_ms.saturating_sub(at) as f32 / crate::tokens::M_ENTER as f32).clamp(0.0, 1.0);
                    1.0 - (1.0 - t).powi(3)
                }
            }
            _ => 1.0,
        }
    }

    /// The step name a live work row shows. A new name replaces the shown one at most once
    /// per `CURRENT_STEP_HOLD_MS`, so quick steps do not flicker.
    fn hold_current(&mut self, key: (i64, usize), next: Option<(String, String)>, now_ms: u64) -> Option<(String, String)> {
        let Some((tool, arg)) = next else {
            self.current.remove(&key);
            return None;
        };
        let held = self.current.entry(key).or_insert_with(|| (tool.clone(), arg.clone(), now_ms));
        if (held.0 != tool || held.1 != arg) && now_ms.saturating_sub(held.2) >= CURRENT_STEP_HOLD_MS {
            *held = (tool, arg, now_ms);
        }
        Some((held.0.clone(), held.1.clone()))
    }
}

fn step_open(block: &TurnBlock, fold: &StreamFold) -> bool {
    match block {
        TurnBlock::Thought { node_id, .. } => fold.steps.contains(node_id),
        TurnBlock::Tool(step) => step.changed.is_none() && fold.steps.contains(&step.node_id),
        _ => false,
    }
}

/// The full form of a turn's last step when no text follows it: a command card or a diff card.
fn exposed_card(block: &TurnBlock) -> Option<StreamCard> {
    let TurnBlock::Tool(step) = block else { return None };
    if let Some(change) = &step.changed {
        return Some(StreamCard::Diff {
            file: ChangedFileSummary {
                path: change.path.clone(),
                status_char: if step.tool == "write" { 'A' } else { 'M' },
                added: change.added,
                removed: change.removed,
                binary: false,
                truncated: false,
                has_revert: true,
                preview_lines: Vec::new(),
            },
            more_lines: 0,
            expanded: false,
        });
    }
    (step.tool == "bash" && step.status != ToolStatus::Failed).then(|| {
        let lines: Vec<&str> = step.output.lines().collect();
        StreamCard::Command {
            call_node_id: step.node_id,
            job: None,
            cmd: step.summary.clone(),
            passed_label: None,
            elapsed: step.duration_ms.map(format_duration_ms).unwrap_or_default(),
            running: step.status == ToolStatus::Running,
            tail: lines[lines.len().saturating_sub(5)..].iter().map(|l| (*l).to_owned()).collect(),
        }
    })
}

/// Draws one step row at `x`, and below it, when the reader opened it, its narration and output.
#[allow(clippy::too_many_arguments)]
fn render_step(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    turn: &StreamTurn,
    idx: usize,
    narration: &[usize],
    x: f32,
    mut y: f32,
    w: f32,
    fold: &mut StreamFold,
    now_ms: u64,
) -> f32 {
    let block = &turn.blocks[idx];
    let opened = step_open(block, fold);
    let stage = scene_stage(scene);
    match block {
        TurnBlock::Thought { node_id, duration_ms, detail, live } => {
            let expandable = !detail.is_empty() || !narration.is_empty();
            y = render_thought_row(scene, pal, *node_id, *duration_ms, *live, expandable, x, y, w, opened);
            let shown = fold.revealed(FoldKey::Step(*node_id), opened, now_ms);
            if shown > 0.0 {
                let top = y;
                y = reveal_body(scene, stage, top, shown, opened, |scene| {
                    let mut y = render_narration(scene, pal, measurer, turn, narration, x, top, w);
                    if !detail.is_empty() {
                        scene.set_selectable_owner(turn.node_id, (idx + 1) as u32);
                        y = render_step_detail(scene, pal, measurer, detail, x + 18.0, y, w.min(PROSE_MAX_W) - 18.0);
                    }
                    y
                })
                .0;
            }
        }
        TurnBlock::Tool(step) => {
            let collapse_key = format!("approval:{}", step.node_id);
            let collapse_t = if fold.approval_collapse.contains(&collapse_key) {
                fold.approval_collapse.sync(&collapse_key, false, now_ms)
            } else {
                0.0
            };
            let expandable = step.changed.is_none() && (!step.output.is_empty() || !narration.is_empty());
            if collapse_t > 0.001 {
                let h = 28.0 + (122.0 - 28.0) * collapse_t;
                let _ = render_tool_row(scene, pal, measurer, step, x, y, w, opened, expandable, now_ms);
                let overlay_r = Rect::new(x, y, w, h);
                scene.with_hits_inert(|scene| {
                    scene.fill_rect(overlay_r, pal.amber_bg.faded(collapse_t), R_CARD);
                    scene.stroke_rect(overlay_r, pal.amber_line.faded(collapse_t), 1.0, R_CARD, false);
                });
                y += h;
            } else {
                y = render_tool_row(scene, pal, measurer, step, x, y, w, opened, expandable, now_ms);
                let shown = if step.changed.is_none() {
                    fold.revealed(FoldKey::Step(step.node_id), opened, now_ms)
                } else {
                    0.0
                };
                if shown > 0.0 {
                    let top = y;
                    y = reveal_body(scene, stage, top, shown, opened, |scene| {
                        let mut y = render_narration(scene, pal, measurer, turn, narration, x, top, w);
                        if !step.output.is_empty() {
                            scene.set_selectable_owner(turn.node_id, (idx + 1) as u32);
                            y = render_tool_output(scene, pal, measurer, &step.output, step.tool == "bash", x + 18.0, y, w - 18.0);
                        }
                        y
                    })
                    .0;
                }
            }
        }
        _ => {}
    }
    y
}

/// The viewport a step body may fill before its reveal jumps to the end.
fn scene_stage(scene: &SceneBuilder) -> Rect {
    Rect::new(0.0, 0.0, scene.viewport_width(), scene.viewport_height())
}

/// Short text between steps, drawn as plain lines aligned with the step names.
#[allow(clippy::too_many_arguments)]
fn render_narration(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    turn: &StreamTurn,
    narration: &[usize],
    x: f32,
    mut y: f32,
    w: f32,
) -> f32 {
    let wrap_w = (w.min(PROSE_MAX_W) - 40.0).max(120.0);
    for &i in narration {
        let TurnBlock::Prose(text) = &turn.blocks[i] else { continue };
        scene.set_selectable_owner(turn.node_id, (i + 1) as u32);
        let plain = text.trim().replace("**", "").replace('`', "");
        y += 5.0;
        y = render_selectable_lines(scene, pal, measurer, &plain, x + 40.0, y, wrap_w, usize::MAX);
        y += 5.0;
    }
    y
}

/// The steps of an open work row: step rows and narration in time order, on a thin rail.
#[allow(clippy::too_many_arguments)]
fn render_step_list(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    turn: &StreamTurn,
    items: &[usize],
    axis_x: f32,
    top: f32,
    axis_w: f32,
    fold: &mut StreamFold,
    now_ms: u64,
) -> f32 {
    let x0 = axis_x + 18.0;
    let w = axis_w - 18.0;
    let mut y = top;
    for &i in items {
        y = if matches!(turn.blocks[i], TurnBlock::Prose(_)) {
            render_narration(scene, pal, measurer, turn, &[i], x0, y, w)
        } else {
            render_step(scene, pal, measurer, turn, i, &[], x0, y, w, fold, now_ms)
        };
    }
    let rail_h = y - 6.0 - (top + 2.0);
    if rail_h > 0.0 {
        scene.fill_rect(Rect::new(axis_x + 5.0, top + 2.0, 1.0, rail_h), pal.line, 0.0);
    }
    y
}

/// Draws `+A −D` with its right edge at `right`. Returns the left edge.
fn draw_change_counts(scene: &mut SceneBuilder, pal: &Palette2026, measurer: &dyn TextMeasurer, added: usize, removed: usize, right: f32, cy: f32) -> f32 {
    let tm = TypeRole::Mono.metrics();
    let mut rx = right;
    for (text, color, show) in [(format!("−{removed}"), pal.red, removed > 0), (format!("+{added}"), pal.green, added > 0)] {
        if !show {
            continue;
        }
        if rx < right {
            rx -= 6.0;
        }
        let w = measurer.measure_width(&text, tm.size, true);
        scene.text(rx - w, cy - tm.line_height * 0.5, &text, color, tm.size, tm.line_height, true, FontWeight::Regular, false, None);
        rx -= w;
    }
    rx
}

/// The work row: a run of steps as one line. Its geometry matches a step row.
#[allow(clippy::too_many_arguments)]
fn render_work_row(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    seg: &WorkSegment,
    current: Option<&(String, String)>,
    turn_node: i64,
    axis_x: f32,
    y: f32,
    axis_w: f32,
    opened: bool,
) -> f32 {
    let row = Rect::new(axis_x - 8.0, y, axis_w + 16.0, 28.0);
    let payload = format!("{turn_node}:{}", seg.ordinal);
    let hit_id = format!("turn:toggle_work:{payload}");
    let motion = scene.motion(&hit_id);
    scene.mark_hit_styled(&hit_id);
    if motion.hover > 0.0 {
        scene.fill_rect(row, pal.hover.faded(motion.hover), R_CHIP);
    }
    let ui_tm = TypeRole::Ui.metrics();
    let mono_tm = TypeRole::Mono.metrics();
    let meta_tm = TypeRole::mono_meta();
    let cy = row.y + 14.0;
    scene.icon(
        if opened { IconId::ChevDown } else { IconId::ChevRight },
        Rect::new(axis_x, cy - 6.5, 11.0, 11.0),
        pal.fg3,
        ICON_STROKE,
    );
    scene.icon(IconId::Steps, Rect::new(axis_x + 18.0, cy - 8.0, 16.0, 16.0), pal.fg2, ICON_STROKE);
    let mut lx = axis_x + 40.0;
    let count = seg.steps.to_string();
    scene.text(lx, cy - mono_tm.line_height * 0.5, &count, pal.fg2, mono_tm.size, mono_tm.line_height, true, FontWeight::Regular, false, None);
    lx += measurer.measure_width(&count, mono_tm.size, true) + 4.0;
    scene.text(lx, cy - ui_tm.line_height * 0.5, "steps", pal.fg2, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, None);
    lx += measurer.measure_width("steps", ui_tm.size, false) + 10.0;

    // Right side, from the edge inward: time, failures, then the change pill.
    let mut rx = axis_x + axis_w;
    if let Some(ms) = seg.duration_ms {
        let t = format_duration_ms(ms);
        let tw = measurer.measure_width(&t, meta_tm.size, true);
        scene.text(rx - tw, cy - meta_tm.line_height * 0.5, &t, pal.fg3, meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);
        rx -= tw + 10.0;
    }
    if seg.failed > 0 {
        if seg.failed > 1 {
            let n = seg.failed.to_string();
            let nw = measurer.measure_width(&n, meta_tm.size, true);
            scene.text(rx - nw, cy - meta_tm.line_height * 0.5, &n, pal.red, meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);
            rx -= nw + 4.0;
        }
        scene.icon(IconId::X, Rect::new(rx - 13.0, cy - 6.5, 13.0, 13.0), pal.red, ICON_STROKE);
        rx -= 13.0 + 10.0;
    }
    let mut pill: Option<(Rect, String)> = None;
    if seg.added > 0 || seg.removed > 0 {
        let path = seg.first_changed_path.clone().unwrap_or_default();
        let pill_id = format!("topbar:changes:{path}");
        let pm = scene.motion(&pill_id);
        scene.mark_hit_styled(&pill_id);
        let inner_r = rx - 6.0;
        // Measure first, then paint the hover fill under the text.
        let probe_w = {
            let tm = TypeRole::Mono.metrics();
            let a = if seg.added > 0 { measurer.measure_width(&format!("+{}", seg.added), tm.size, true) } else { 0.0 };
            let d = if seg.removed > 0 { measurer.measure_width(&format!("−{}", seg.removed), tm.size, true) } else { 0.0 };
            a + d + if seg.added > 0 && seg.removed > 0 { 6.0 } else { 0.0 }
        };
        let rect = Rect::new(inner_r - probe_w - 6.0, cy - 10.0, probe_w + 12.0, 20.0);
        if pm.hover > 0.0 {
            scene.fill_rect(rect, pal.hover.faded(pm.hover), R_CHIP);
        }
        draw_change_counts(scene, pal, measurer, seg.added, seg.removed, inner_r, cy);
        rx = rect.x - 10.0;
        pill = Some((rect, path));
    }
    if let Some((tool, arg)) = current {
        let avail = rx - lx;
        if avail > 24.0 {
            let shown_tool = truncate_end(measurer, tool, ui_tm.size, false, avail);
            let tool_w = measurer.measure_width(&shown_tool, ui_tm.size, false);
            scene.text(lx, cy - ui_tm.line_height * 0.5, shown_tool, pal.fg3, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, None);
            let ax = lx + tool_w + 6.0;
            if !arg.is_empty() && rx - ax > 24.0 {
                let shown = truncate_end(measurer, arg, mono_tm.size, true, rx - ax);
                scene.text(ax, cy - mono_tm.line_height * 0.5, shown, pal.fg3, mono_tm.size, mono_tm.line_height, true, FontWeight::Regular, false, None);
            }
        }
    }
    hit(scene, row, "turn:toggle_work", payload);
    if let Some((rect, path)) = pill {
        hit(scene, rect, "topbar:changes", path);
    }
    row.bottom()
}

/// The receipt line under a finished turn, faint mono text on the prose axis. The whole line
/// shows the detail on hover. Returns its bottom, or `y` less the gap when nothing is known.
#[allow(clippy::too_many_arguments)]
fn render_receipt(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    receipt: &TurnReceipt,
    turn_node: i64,
    axis_x: f32,
    y: f32,
    axis_w: f32,
    narrow: bool,
    alpha: f32,
) -> f32 {
    let items = receipt.items(narrow);
    if items.is_empty() {
        return y - RECEIPT_GAP;
    }
    let tm = TypeRole::mono_meta();
    let mut x = axis_x;
    for item in &items {
        let w = measurer.measure_width(item, tm.size, true);
        if x + w > axis_x + axis_w {
            break;
        }
        scene.text(x, y, item, pal.fg3.faded(alpha), tm.size, tm.line_height, true, FontWeight::Regular, false, None);
        x += w + RECEIPT_ITEM_GAP;
    }
    if let Some(detail) = receipt.detail.as_deref() {
        let line = Rect::new(axis_x, y, (x - RECEIPT_ITEM_GAP - axis_x).max(0.0), tm.line_height);
        crate::ui::inert_with_tooltip(scene, line, &format!("turn:receipt:{turn_node}"), "turn:receipt", detail);
    }
    y + tm.line_height
}

fn tool_icon(tool: &str) -> IconId {
    match tool {
        "read" => IconId::Eye,
        "bash" | "job_start" => IconId::Terminal,
        "job_wait" => IconId::Clock,
        "edit" => IconId::Pencil,
        "write" => IconId::FilePlus,
        "history" => IconId::Clock,
        "set_title" => IconId::Pencil,
        "send" | "start_member" | "wait_for" => IconId::Team,
        _ if tool.starts_with("mcp") => IconId::Plugins,
        _ => IconId::Box,
    }
}

#[allow(clippy::too_many_arguments)]
fn render_tool_row(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    step: &ToolStep,
    axis_x: f32,
    y: f32,
    axis_w: f32,
    expanded: bool,
    expandable: bool,
    now_ms: u64,
) -> f32 {
    let row = Rect::new(axis_x - 8.0, y, axis_w + 16.0, 28.0);
    let ui_tm = TypeRole::Ui.metrics();
    let mono_tm = TypeRole::Mono.metrics();
    let meta_tm = TypeRole::mono_meta();
    let cy = row.y + 14.0;
    let mut lx = axis_x;
    if expandable {
        scene.icon(
            if expanded { IconId::ChevDown } else { IconId::ChevRight },
            Rect::new(lx, cy - 6.5, 11.0, 11.0),
            pal.fg3,
            ICON_STROKE,
        );
    }
    lx += 18.0;
    let icon_col = if step.status == ToolStatus::Failed { pal.red } else { pal.fg2 };
    scene.icon(tool_icon(&step.tool), Rect::new(lx, cy - 8.0, 16.0, 16.0), icon_col, ICON_STROKE);
    lx += 22.0;
    if step.tool != "job_wait" {
        scene.text(lx, cy - ui_tm.line_height * 0.5, &step.tool, pal.fg1, ui_tm.size, ui_tm.line_height, false, FontWeight::Medium, false, None);
        lx += measurer.measure_weighted(&step.tool, ui_tm.size, false, FontWeight::Medium) + 8.0;
    }

    // Right status: spinner while running, the failure mark, the changed lines, then the time.
    let mut rx = axis_x + axis_w;
    if let Some(ms) = step.duration_ms {
        let elapsed = if step.tool == "job_wait" && step.status == ToolStatus::Running {
            crate::proc_popover::elapsed_text(ms)
        } else {
            format_duration_ms(ms)
        };
        let ew = measurer.measure_width(&elapsed, meta_tm.size, true);
        scene.text(rx - ew, cy - meta_tm.line_height * 0.5, &elapsed, pal.fg3, meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);
        rx -= ew + 8.0;
    }
    let plan_blocked_rect = step.policy_blocked.then(|| {
        let r = Rect::new(rx - 12.0, cy - 6.0, 12.0, 12.0);
        scene.icon(IconId::Eye, r, pal.fg3, ICON_STROKE);
        rx -= 20.0;
        r
    });
    let rule_shield_rect = step.approved_by_rule.as_ref().map(|_| {
        let r = Rect::new(rx - 12.0, cy - 6.0, 12.0, 12.0);
        scene.icon(IconId::ShieldCheck, r, pal.fg3, ICON_STROKE);
        rx -= 20.0;
        r
    });
    if let Some(change) = &step.changed
        && (change.added > 0 || change.removed > 0)
    {
        rx = draw_change_counts(scene, pal, measurer, change.added, change.removed, rx, cy) - 10.0;
    }
    match step.status {
        ToolStatus::Running if step.tool == "job_wait" => {}
        ToolStatus::Running => {
            let phase = ((now_ms as f32 / 900.0) * 360.0) % 360.0;
            scene.spinner(rx - 6.0, cy, 4.5, pal.accent, phase);
            rx -= 18.0;
        }
        ToolStatus::Failed => {
            scene.icon(IconId::X, Rect::new(rx - 13.0, cy - 6.5, 13.0, 13.0), pal.red, ICON_STROKE);
            rx -= 21.0;
        }
        ToolStatus::Done => {}
    }
    if !step.summary.is_empty() {
        let avail = (rx - lx - 8.0).max(0.0);
        if avail > 24.0 {
            let shown = truncate_end(measurer, &step.summary, mono_tm.size, true, avail);
            scene.text(lx, cy - mono_tm.line_height * 0.5, shown, pal.fg2, mono_tm.size, mono_tm.line_height, true, FontWeight::Regular, false, None);
        }
    }
    if let Some(change) = &step.changed {
        hit(scene, row, "topbar:changes", &change.path);
    } else if expandable {
        hit(scene, row, "turn:toggle_step", step.node_id.to_string());
    }
    if let Some(eye_r) = plan_blocked_rect {
        crate::ui::inert_with_tooltip(
            scene,
            eye_r,
            &format!("step:plan_blocked:{}", step.node_id),
            "step:plan_blocked",
            "Blocked in Plan",
        );
    }
    if let (Some(shield_r), Some(rule)) = (rule_shield_rect, &step.approved_by_rule) {
        crate::ui::hit_with_tooltip(scene, shield_r, "composer:perm_menu", "", rule.clone(), None);
    }
    row.bottom()
}

/// Output well of an open step: the first lines, or for a command the last lines.
#[allow(clippy::too_many_arguments)]
fn render_tool_output(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    output: &str,
    tail: bool,
    x: f32,
    y: f32,
    w: f32,
) -> f32 {
    const MAX_LINES: usize = 14;
    let mono_tm = TypeRole::Mono.metrics();
    let lines: Vec<&str> = output.lines().collect();
    let hidden = lines.len().saturating_sub(MAX_LINES);
    let shown: &[&str] = if tail { &lines[hidden..] } else { &lines[..lines.len() - hidden] };
    let note = (hidden > 0).then(|| if tail { format!("{hidden} earlier lines") } else { format!("{hidden} more lines") });
    let note_h = if note.is_some() { 20.0 } else { 0.0 };
    let h = 12.0 + (shown.len().max(1) as f32) * 20.0 + note_h;
    let card = Rect::new(x, y + 2.0, w, h);
    scene.fill_rect(card, pal.well, R_CHIP);
    scene.stroke_rect(card, pal.line, 1.0, R_CHIP, false);
    scene.push_clip(card.inset(1.0, 1.0));
    let mut ly = card.y + 6.0;
    if tail && let Some(n) = &note {
        scene.text(card.x + 12.0, ly, n, pal.fg3, 12.0, 20.0, false, FontWeight::Regular, false, None);
        ly += 20.0;
    }
    let start = scene.selectable_len();
    for line in shown {
        let line_start = scene.selectable_len();
        let clipped = truncate_end(measurer, line, mono_tm.size, true, w - 24.0);
        scene.selectable_text(Rect::new(card.x + 12.0, ly, 0.0, mono_tm.line_height), &clipped,
            pal.fg2, measurer, mono_tm, FontWeight::Regular, false, None);
        scene.selectable_break(line_start, SpanBreak::Line);
        ly += 20.0;
    }
    scene.selectable_break(start, SpanBreak::Block);
    if !tail && let Some(n) = &note {
        scene.text(card.x + 12.0, ly, n, pal.fg3, 12.0, 20.0, false, FontWeight::Regular, false, None);
    }
    scene.pop_clip();
    card.bottom() + 6.0
}

fn render_milestone_row(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    m: &StreamMilestone,
    axis_x: f32,
    y: f32,
    axis_w: f32,
) -> f32 {
    let row = Rect::new(axis_x - 8.0, y, axis_w + 16.0, 28.0);
    let ui_tm = TypeRole::Ui.metrics();
    let meta_tm = TypeRole::mono_meta();
    let cy = row.y + 14.0;
    let mut lx = axis_x + 18.0;
    let ic = if m.is_fork { IconId::Fork } else if m.added > 0 || m.removed > 0 { IconId::Pencil } else { IconId::File };
    scene.icon(ic, Rect::new(lx, cy - 8.0, 16.0, 16.0), pal.fg2, ICON_STROKE);
    lx += 22.0;
    scene.text(lx, cy - ui_tm.line_height * 0.5, &m.who, pal.fg1, ui_tm.size, ui_tm.line_height, false, FontWeight::Medium, false, None);
    lx += measurer.measure_weighted(&m.who, ui_tm.size, false, FontWeight::Medium) + 6.0;
    scene.text(lx, cy - ui_tm.line_height * 0.5, &m.what, pal.fg2, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, None);
    lx += measurer.measure_width(&m.what, ui_tm.size, false) + 7.0;
    for sp in &m.spawned {
        let sw = measurer.measure_width(sp, 12.0, false) + 12.0;
        let sr = Rect::new(lx, cy - 10.0, sw, 20.0);
        scene.fill_rect(sr, pal.sel, 5.0);
        scene.text(sr.x + 6.0, cy - 9.0, sp, pal.fg1, 12.0, 18.0, false, FontWeight::Regular, false, None);
        lx += sw + 6.0;
    }
    if m.added > 0 || m.removed > 0 {
        let mono_tm = TypeRole::Mono.metrics();
        let a = format!("+{}", m.added);
        let d = format!("−{}", m.removed);
        scene.text(lx, cy - mono_tm.line_height * 0.5, &a, pal.green, mono_tm.size, mono_tm.line_height, true, FontWeight::Regular, false, None);
        lx += measurer.measure_width(&a, mono_tm.size, true) + 6.0;
        scene.text(lx, cy - mono_tm.line_height * 0.5, &d, pal.red, mono_tm.size, mono_tm.line_height, true, FontWeight::Regular, false, None);
    }
    let tw = measurer.measure_width(&m.time, meta_tm.size, true);
    scene.text(axis_x + axis_w - tw, cy - meta_tm.line_height * 0.5, &m.time, pal.fg3, meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);
    row.bottom() + 4.0
}

fn render_step_detail(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    detail: &str,
    x: f32,
    mut y: f32,
    w: f32,
) -> f32 {
    y = render_selectable_lines(scene, pal, measurer, detail, x, y, w.max(120.0), 40);
    y + 6.0
}

#[allow(clippy::too_many_arguments)]
fn render_selectable_lines(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    text: &str,
    x: f32,
    mut y: f32,
    w: f32,
    max_lines: usize,
) -> f32 {
    let tm = TypeRole::Ui.metrics();
    let start = scene.selectable_len();
    for (line, after) in wrap_text_lines_with_breaks(measurer, text, w, tm.size, false).take(max_lines) {
        let line_start = scene.selectable_len();
        scene.selectable_text(Rect::new(x, y, 0.0, tm.line_height), line, pal.fg2,
            measurer, tm, FontWeight::Regular, false, None);
        scene.selectable_break(line_start, SpanBreak::from_whitespace(after));
        y += tm.line_height;
    }
    scene.selectable_break(start, SpanBreak::Block);
    y
}

#[allow(clippy::too_many_arguments)]
fn render_job_card(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    call_node_id: i64,
    job: &CommandJob,
    cmd: &str,
    elapsed: &str,
    tail: &[String],
    x: f32,
    y: f32,
    w: f32,
    fold: &mut StreamFold,
    now_ms: u64,
    narrow: bool,
) -> f32 {
    use vf_harness_proto::jobs::JobStatus;

    let reduced = fold.reduced_motion;
    let read_only = fold.frame_read_only;
    let state = fold.commands.entry(call_node_id).or_default();
    let running = job.status == JobStatus::Running;
    let failed = matches!(job.status, JobStatus::Exited { exit_code } if exit_code != Some(0));
    let compact_lines = if running || failed { tail.len().min(5) } else { 0 };
    let status_changed = state.status != Some(job.status);
    if status_changed {
        state.expanded = false;
        state.offset_from_bottom = 0.0;
    }

    let max_lines = if narrow { 12 } else { 20 };
    let visible_lines = if state.expanded { tail.len().min(max_lines) } else { compact_lines };
    let target = if visible_lines == 0 { 0.0 } else { 12.0 + visible_lines as f32 * 20.0 };
    if state.status.is_none() || reduced || target > state.height && !state.expanded && !status_changed {
        state.previous_height = target;
        state.height = target;
    } else if state.height != target {
        state.previous_height = state.height_at(now_ms, reduced);
        state.height = target;
        state.changed_at = now_ms;
    }
    state.status = Some(job.status);

    let end_line = job.tail_base + tail.len();
    let gained = end_line.saturating_sub(state.end_line);
    if state.offset_from_bottom > 0.0 {
        state.offset_from_bottom += gained as f32 * 20.0;
    }
    state.end_line = end_line;
    state.scroll_max = tail.len().saturating_sub(max_lines) as f32 * 20.0;
    state.offset_from_bottom = state.offset_from_bottom.min(state.scroll_max);

    let head = Rect::new(x, y, w, 36.0);
    let tail_h = state.height_at(now_ms, reduced);
    let card = Rect::new(x, y, w, head.h + tail_h);
    scene.fill_rect(card, pal.bg1, R_CARD);
    if tail_h > 0.01 {
        let inset = Rect::new(x + 1.0, head.bottom(), w - 2.0, (tail_h - 1.0).max(0.0));
        if inset.h > 0.0 {
            scene.push_clip(inset);
            scene.fill_rect(inset, pal.well, 0.0);
            let line_bottom = if state.expanded { state.offset_from_bottom } else { 0.0 };
            let text_top = inset.bottom() - 5.0 - (tail.len() as f32) * 20.0 + line_bottom;
            let lines_to_draw = if state.expanded {
                max_lines + (line_bottom / 20.0).ceil() as usize
            } else {
                ((tail_h - 12.0).max(0.0) / 20.0).ceil() as usize
            };
            let first = tail.len().saturating_sub(lines_to_draw);
            let start = scene.selectable_len();
            let tm = TypeMetrics { size: 12.0, line_height: 20.0, mono: true };
            for (idx, line) in tail.iter().enumerate().skip(first) {
                let ly = text_top + idx as f32 * 20.0;
                if ly + 20.0 > inset.y && ly < inset.bottom() {
                    let clipped = truncate_end(measurer, line, 12.0, true, w - 24.0);
                    let line_start = scene.selectable_len();
                    scene.selectable_text(Rect::new(x + 12.0, ly, 0.0, tm.line_height), &clipped,
                        pal.fg2, measurer, tm, FontWeight::Regular, false, Some(w - 24.0));
                    scene.selectable_break(line_start, SpanBreak::Line);
                }
            }
            scene.selectable_break(start, SpanBreak::Block);
            if state.expanded {
                let fade = 16.0_f32.min(inset.h * 0.5);
                if state.scroll_max - state.offset_from_bottom > 0.5 {
                    scene.gradient_fill(Rect::new(inset.x, inset.y, inset.w, fade), pal.well, pal.well.faded(0.0));
                }
                if state.offset_from_bottom > 0.5 {
                    scene.gradient_fill(Rect::new(inset.x, inset.bottom() - fade, inset.w, fade), pal.well.faded(0.0), pal.well);
                }
                if state.scroll_max > 0.0 {
                    scene.push_hit(HitRegion {
                        id: format!("proc:output:{call_node_id}"),
                        rect: inset,
                        cursor: CursorKind::Default,
                        action: "proc:output".to_owned(),
                        payload: call_node_id.to_string(),
                    });
                }
            }
            scene.pop_clip();
        }
        scene.line(x, head.bottom(), head.right(), head.bottom(), pal.line, 1.0);
    }
    scene.stroke_rect(card, pal.line, 1.0, R_CARD, false);

    let cy = y + 18.0;
    let mut right = head.right() - 11.0;
    if !tail.is_empty() {
        hit(scene, head, "proc:toggle_output", call_node_id.to_string());
        let arrow = if state.expanded { IconId::ChevDown } else { IconId::ChevRight };
        scene.icon(arrow, Rect::new(right - 12.0, cy - 6.0, 12.0, 12.0), pal.fg3, ICON_STROKE);
        right -= 24.0;
    }
    if running && !read_only {
        let (sw, sh) = if narrow { (44.0, 36.0) } else { (24.0, 24.0) };
        let stop = Rect::new(right - sw, cy - sh * 0.5, sw, sh);
        crate::proc_popover::stop_button(scene, pal, stop, "proc:stop", &job.id);
        right = stop.x - 8.0;
    }

    let elapsed_w = measurer.measure_width(elapsed, 11.0, true);
    scene.text(right - elapsed_w, cy - 8.0, elapsed, pal.fg3, 11.0, 16.0, true, FontWeight::Regular, false, None);
    right -= elapsed_w + 8.0;
    let (status_icon, status_text, status_color) = match job.status {
        JobStatus::Running => {
            scene.fill_rect(Rect::new(right - 6.0, cy - 3.0, 6.0, 6.0), pal.accent, 3.0);
            right -= 6.0;
            (None, String::new(), pal.accent)
        }
        JobStatus::Exited { exit_code: Some(0) } => (Some(IconId::Check), String::new(), pal.green),
        JobStatus::Exited { exit_code: Some(code) } => (Some(IconId::X), format!("exited {code}"), pal.red),
        JobStatus::Exited { exit_code: None } => (Some(IconId::X), "terminated".to_owned(), pal.red),
        JobStatus::Stopped => (None, "stopped".to_owned(), pal.fg3),
        JobStatus::Lost => (None, "ended".to_owned(), pal.fg3),
    };
    if !status_text.is_empty() {
        let status_w = measurer.measure_width(&status_text, 11.0, false);
        right -= status_w;
        scene.text(right, cy - 8.0, status_text, status_color, 11.0, 16.0, false, FontWeight::Regular, false, None);
        if job.status == JobStatus::Lost {
            let rect = Rect::new(right - 3.0, y + 6.0, status_w + 6.0, 24.0);
            crate::ui::inert_with_tooltip(scene, rect, &format!("proc:lost:{call_node_id}"), "proc:lost", "The harness restarted");
        }
    }
    if let Some(icon) = status_icon {
        right -= 16.0;
        scene.icon(icon, Rect::new(right, cy - 6.0, 12.0, 12.0), status_color, ICON_STROKE);
    }
    scene.icon(IconId::Terminal, Rect::new(x + 11.0, cy - 8.0, 16.0, 16.0), pal.fg2, ICON_STROKE);
    let cmd_w = (right - x - 44.0).max(0.0);
    let cmd = crate::perm_rules::truncate_middle(measurer, cmd, 12.0, true, cmd_w);
    scene.text(x + 36.0, cy - 9.0, cmd, pal.fg1, 12.0, 18.0, true, FontWeight::Regular, false, Some(cmd_w));
    card.bottom()
}

#[allow(clippy::too_many_arguments)]
fn render_stream_card(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    card_data: &StreamCard,
    turn_node: i64,
    x: f32,
    y: f32,
    w: f32,
    fold: &mut StreamFold,
    now_ms: u64,
    narrow: bool,
    keys: Keycaps,
) -> f32 {
    let mono_tm = TypeRole::Mono.metrics();
    let meta_tm = TypeRole::mono_meta();
    let ui_tm = TypeRole::Ui.metrics();

    match card_data {
        StreamCard::Diff {
            file,
            more_lines: _,
            expanded,
        } => {
            let opts = DiffCardRenderOpts {
                is_stream: true,
                expanded: !file.preview_lines.is_empty(),
                full_expanded: *expanded,
                narrow,
                ..Default::default()
            };
            render_diff_file_card(scene, pal, measurer, file, x, y, w, &opts)
        }
        StreamCard::Command {
            call_node_id,
            job,
            cmd,
            passed_label,
            elapsed,
            running,
            tail,
        } => {
            if let Some(job) = job {
                return render_job_card(scene, pal, measurer, *call_node_id, job, cmd, elapsed,
                    tail, x, y, w, fold, now_ms, narrow);
            }
            let head_h = 36.0;
            let tail_h = if tail.is_empty() { 0.0 } else { 12.0 + (tail.len() as f32) * 20.0 };
            let card = Rect::new(x, y, w, head_h + tail_h);
            scene.fill_rect(card, pal.bg1, R_CARD);
            scene.stroke_rect(card, pal.line, 1.0, R_CARD, false);

            let cy = card.y + 18.0;
            scene.icon(IconId::Terminal, Rect::new(card.x + 11.0, cy - 8.0, 16.0, 16.0), pal.fg2, ICON_STROKE);
            scene.text(card.x + 36.0, cy - mono_tm.line_height * 0.5, cmd, pal.fg1, mono_tm.size, mono_tm.line_height, true, FontWeight::Regular, false, Some((w - 180.0).max(60.0)));

            let mut rx = card.right() - 11.0;
            scene.icon(IconId::ChevRight, Rect::new(rx - 12.0, cy - 6.0, 12.0, 12.0), pal.fg3, ICON_STROKE);
            rx -= 25.0;
            let ew = measurer.measure_width(elapsed, meta_tm.size, true);
            scene.text(rx - ew, cy - meta_tm.line_height * 0.5, elapsed, pal.fg3, meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);
            rx -= ew + 8.0;
            if let Some(passed) = passed_label {
                let pw = measurer.measure_width(passed, 12.0, false);
                scene.text(rx - pw, cy - 7.5, passed, pal.green, 12.0, 18.0, false, FontWeight::Regular, false, None);
                scene.icon(IconId::Check, Rect::new(rx - pw - 16.0, cy - 5.5, 12.0, 12.0), pal.green, ICON_STROKE);
            } else if *running {
                let phase = ((now_ms as f32 / 900.0) * 360.0) % 360.0;
                scene.spinner(rx - 6.0, cy, 4.5, pal.accent, phase);
            }

            if tail_h > 0.0 {
                let tail_r = Rect::new(card.x + 1.0, card.y + head_h, card.w - 2.0, tail_h - 1.0);
                scene.fill_rect(tail_r, pal.well, 0.0);
                scene.line(card.x, card.y + head_h, card.right(), card.y + head_h, pal.line, 1.0);
                let start = scene.selectable_len();
                for (idx, line) in tail.iter().take(5).enumerate() {
                    let line_start = scene.selectable_len();
                    let ly = card.y + head_h + 6.0 + (idx as f32) * 20.0;
                    let clipped = truncate_end(measurer, line, mono_tm.size, true, w - 24.0);
                    scene.selectable_text(Rect::new(card.x + 12.0, ly, 0.0, mono_tm.line_height), &clipped,
                        pal.fg2, measurer, mono_tm, FontWeight::Regular, false, Some(w - 24.0));
                    scene.selectable_break(line_start, SpanBreak::Line);
                }
                scene.selectable_break(start, SpanBreak::Block);
            }

            card.bottom()
        }
        StreamCard::ErrorRecovery {
            reason,
            code,
            has_image,
        } => {
            let cw = if code.is_empty() { 0.0 } else { measurer.measure_width(code, meta_tm.size, true) + 14.0 };
            let reason_w = (w - 37.0 - 13.0 - cw).max(80.0);
            let reason_lines = measurer.wrap_lines(reason, reason_w, 14.0, false);
            let reason_h = 18.0 * reason_lines.len().max(1) as f32;
            let card = Rect::new(x, y, w, 64.0 + reason_h);
            scene.fill_rect(card, pal.red_bg, R_CARD);
            scene.stroke_rect(card, pal.red_line, 1.0, R_CARD, false);

            let hy = card.y + 8.0;
            scene.icon(IconId::Warning, Rect::new(card.x + 13.0, hy + 3.0, 16.0, 16.0), pal.red, ICON_STROKE);
            for (i, line) in reason_lines.iter().enumerate() {
                scene.text(card.x + 37.0, hy + 2.0 + 18.0 * i as f32, line, pal.fg1, 14.0, 18.0, false, FontWeight::Medium, false, None);
            }
            if !code.is_empty() {
                scene.text(card.right() - cw, hy + 1.5, code, pal.fg3, meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);
            }

            // Recovery buttons
            let by = hy + reason_h + 14.0;
            let mut bx = card.x + 13.0;
            let sw_label = "Switch model";
            let sw_w = 11.0 + 22.0 + measurer.measure_width(sw_label, ui_tm.size, false) + 28.0;
            let sw_r = Rect::new(bx, by, sw_w, 28.0);
            scene.fill_rect(sw_r, pal.fg1, R_CHIP);
            scene.icon(IconId::Chip, Rect::new(sw_r.x + 11.0, by + 6.0, 16.0, 16.0), pal.bg1, ICON_STROKE);
            scene.text(sw_r.x + 33.0, by + 5.0, sw_label, pal.bg1, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, None);
            scene.icon(IconId::ChevDown, Rect::new(sw_r.right() - 22.0, by + 8.0, 12.0, 12.0), pal.bg1, ICON_STROKE);
            hit_styled(scene, sw_r, "error:switch_model", "", HitHoverStyle::Solid { radius: R_CHIP });
            bx = sw_r.right() + 8.0;

            if *has_image {
                let rm_label = "Remove image and retry";
                let rm_w = 11.0 + 22.0 + measurer.measure_width(rm_label, ui_tm.size, false) + 11.0;
                let rm_r = Rect::new(bx, by, rm_w, 28.0);
                scene.fill_rect(rm_r, pal.raised, R_CHIP);
                scene.stroke_rect(rm_r, pal.line2, 1.0, R_CHIP, false);
                scene.icon(IconId::Retry, Rect::new(rm_r.x + 11.0, by + 6.0, 16.0, 16.0), pal.fg2, ICON_STROKE);
                scene.text(rm_r.x + 33.0, by + 5.0, rm_label, pal.fg1, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, None);
                hit(scene, rm_r, "error:remove_image_retry", turn_node.to_string());
                bx = rm_r.right() + 8.0;
            }

            let ed_label = "Edit prompt";
            let ed_w = 11.0 + 22.0 + measurer.measure_width(ed_label, ui_tm.size, false) + 11.0;
            let ed_r = Rect::new(bx, by, ed_w, 28.0);
            scene.fill_rect(ed_r, pal.raised, R_CHIP);
            scene.stroke_rect(ed_r, pal.line2, 1.0, R_CHIP, false);
            scene.icon(IconId::Pencil, Rect::new(ed_r.x + 11.0, by + 6.0, 16.0, 16.0), pal.fg2, ICON_STROKE);
            scene.text(ed_r.x + 33.0, by + 5.0, ed_label, pal.fg1, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, None);
            hit(scene, ed_r, "error:edit_prompt", turn_node.to_string());

            card.bottom()
        }
        StreamCard::Approval {
            approval_id,
            who,
            scope_tags,
            command,
            armed,
            session_rule,
        } => {
            if let Some(cid) = approval_id.split(':').next() {
                fold.approval_collapse.sync(&format!("approval:{cid}"), true, now_ms);
            }
            let card = Rect::new(x, y, w, 122.0);
            scene.fill_rect(card, pal.amber_bg, R_CARD);
            scene.stroke_rect(card, pal.amber_line, 1.0, R_CARD, false);

            let hy = card.y + 11.0;
            scene.icon(IconId::Shield, Rect::new(card.x + 13.0, hy + 3.0, 16.0, 16.0), pal.amber, ICON_STROKE);
            let title = format!("{who} wants to run");
            scene.text(card.x + 37.0, hy + 2.0, &title, pal.fg1, ui_tm.size, ui_tm.line_height, false, FontWeight::Medium, false, None);

            // Scope tags on right
            let mut trx = card.right() - 11.0;
            for tag in scope_tags.iter().rev() {
                let tw = measurer.measure_width(tag, meta_tm.size, true) + 10.0;
                let tr = Rect::new(trx - tw, hy + 2.0, tw, 18.0);
                scene.fill_rect(tr, pal.sel, 4.0);
                scene.text(tr.x + 5.0, hy + 3.0, tag, pal.fg2, meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);
                trx = tr.x - 8.0;
            }

            // Command box
            let cmd_box = Rect::new(card.x + 13.0, hy + 30.0, card.w - 26.0, 32.0);
            scene.fill_rect(cmd_box, pal.bg1, R_CHIP);
            scene.stroke_rect(cmd_box, pal.line, 1.0, R_CHIP, false);
            let clipped_cmd = truncate_end(measurer, command, mono_tm.size, true, cmd_box.w - 22.0);
            scene.text(cmd_box.x + 11.0, cmd_box.y + 6.0, clipped_cmd, pal.fg1, mono_tm.size, mono_tm.line_height, true, FontWeight::Regular, false, Some(cmd_box.w - 22.0));

            // Action buttons
            let by = cmd_box.bottom() + 10.0;
            let mut bx = card.x + 13.0;
            let allow_lbl = "Allow once";
            let allow_lbl_w = measurer.measure_weighted(allow_lbl, ui_tm.size, false, FontWeight::Medium);
            let allow_key = keys.chord("Mod+Enter");
            // A narrow card drops the keycap so the buttons stay on one line.
            let kbd_w = if narrow { 0.0 } else { measurer.measure_width(&allow_key, meta_tm.size, true) + 10.0 };
            let allow_w = 11.0 + allow_lbl_w + if narrow { 0.0 } else { 6.0 + kbd_w } + 11.0;
            let allow_r = Rect::new(bx, by, allow_w, 28.0);
            let allow_col = if *armed { pal.accent_bg } else { pal.accent_bg.faded(0.55) };
            let white = vf_gpui::theme::Color::rgb(255, 255, 255);
            let split_w = if session_rule.is_some() { 24.0 } else { 0.0 };
            let full_allow_r = Rect::new(bx, by, allow_w + split_w, 28.0);
            scene.fill_rect(full_allow_r, allow_col, R_CHIP);
            scene.text(allow_r.x + 11.0, by + 5.0, allow_lbl, white, ui_tm.size, ui_tm.line_height, false, FontWeight::Medium, false, None);
            if !narrow {
                let kbd_r = Rect::new(allow_r.right() - 11.0 - kbd_w, by + 5.0, kbd_w, 18.0);
                scene.stroke_rect(kbd_r, white.faded(0.32), 1.0, 4.0, false);
                scene.text(kbd_r.x + 5.0, by + 6.0, &allow_key, white.faded(0.85), meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);
            }
            hit_styled(scene, allow_r, "approval:allow_once", approval_id, HitHoverStyle::Solid { radius: R_CHIP });

            if let Some(rule) = session_rule {
                let split_r = Rect::new(allow_r.right(), by, 24.0, 28.0);
                scene.fill_rect(Rect::new(allow_r.right(), by, 1.0, 28.0), white.faded(0.32), 0.0);
                scene.icon(IconId::ChevDown, Rect::new(split_r.x + 6.0, by + 8.0, 12.0, 12.0), white, ICON_STROKE);
                hit_styled(scene, split_r, "approval:split_menu", approval_id, HitHoverStyle::Solid { radius: R_CHIP });

                if fold.split_menu_for.as_deref() == Some(approval_id.as_str()) {
                    let hdr_lbl = "Allow in this session";
                    let hdr_tm = TypeRole::Meta.metrics();
                    let kbd2_w = measurer.measure_width(&keys.chord("Mod+Shift+Enter"), meta_tm.size, true) + 10.0;
                    let hdr_w = measurer.measure_width(hdr_lbl, hdr_tm.size, false) + 24.0;
                    let rule_w = measurer.measure_width(&rule.label, mono_tm.size, true) + 52.0 + kbd2_w;
                    let menu_w = hdr_w.max(rule_w).clamp(220.0, 380.0);
                    let row_h = 30.0;
                    let menu_h = 8.0 + row_h * 2.0;
                    let deck_top = if fold.split_menu_deck_top > 0.0 {
                        fold.split_menu_deck_top
                    } else {
                        f32::INFINITY
                    };
                    let menu_y = if by + 32.0 + menu_h > deck_top {
                        (by - 4.0 - menu_h).max(48.0)
                    } else {
                        by + 32.0
                    };
                    fold.deferred_split_menu = Some(DeferredSplitMenu {
                        rect: Rect::new(allow_r.x, menu_y, menu_w, menu_h),
                        approval_id: approval_id.clone(),
                        rule: rule.clone(),
                    });
                }
            }
            bx = full_allow_r.right() + 8.0;

            let deny_w = 22.0 + measurer.measure_width("Deny", ui_tm.size, false);
            let deny_r = Rect::new(bx, by, deny_w, 28.0);
            scene.fill_rect(deny_r, pal.raised, R_CHIP);
            scene.stroke_rect(deny_r, pal.line2, 1.0, R_CHIP, false);
            scene.text(deny_r.x + 11.0, by + 5.0, "Deny", pal.fg1, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, None);
            hit(scene, deny_r, "approval:deny", approval_id);
            bx = deny_r.right() + 8.0;

            if fold.has_draft {
                let ds_lbl = "Deny and steer";
                let ds_w = 22.0 + measurer.measure_width(ds_lbl, ui_tm.size, false);
                let ds_r = Rect::new(bx, by, ds_w, 28.0);
                scene.fill_rect(ds_r, pal.raised, R_CHIP);
                scene.stroke_rect(ds_r, pal.line2, 1.0, R_CHIP, false);
                scene.text(ds_r.x + 11.0, by + 5.0, ds_lbl, pal.fg1, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, None);
                hit(scene, ds_r, "approval:deny_and_steer", approval_id);
            }

            card.bottom()
        }
        StreamCard::PlanCard(data) => {
            fold.pause_collapse.sync(&format!("plan:{}", data.node_id), true, now_ms);
            let mut card_data = data.clone();
            if fold.pause_focus == Some(PauseFocus::Plan(card_data.node_id)) {
                card_data.focused = true;
            }
            if card_data.implement_tooltip.is_none() {
                card_data.implement_tooltip = fold.plan_implement_tooltip.clone();
            }
            card_data.armed = card_data.armed && fold.plan_armed;
            crate::pause_card::render_plan_card(scene, pal, measurer, &card_data, x, y, w, keys, narrow)
        }
        StreamCard::PlanRow(data) => {
            let collapse_key = format!("plan:{}", data.node_id);
            let collapse_t = if fold.pause_collapse.contains(&collapse_key) {
                fold.pause_collapse.sync(&collapse_key, false, now_ms)
            } else {
                0.0
            };
            if collapse_t > 0.001 {
                let collapsing = crate::pause_card::PlanCardData {
                    node_id: data.node_id,
                    title: data.title.clone(),
                    summary: data.summary.clone(),
                    items: data.items.clone(),
                    armed: false,
                    focused: false,
                    implement_tooltip: None,
                    collapse_t,
                };
                crate::pause_card::render_plan_card(
                    scene,
                    pal,
                    measurer,
                    &collapsing,
                    x,
                    y,
                    w,
                    keys,
                    narrow,
                )
            } else {
                let opened = fold.plan_open.contains(&data.node_id);
                let body_open = fold.plan_body_open.contains(&data.node_id);
                let fkey = FoldKey::Plan(data.node_id);
                let reveal = fold.revealed(fkey, opened, now_ms);
                let copied_turn = data
                    .proxy_turn_node
                    .filter(|&tid| fold.copy_check(tid, now_ms).is_some());
                crate::plan_row::render_plan_row(
                    scene,
                    pal,
                    measurer,
                    data,
                    x,
                    y,
                    w,
                    opened,
                    body_open,
                    reveal,
                    fold.frame_hovered_turn,
                    fold.frame_turn_menu,
                    copied_turn,
                    fold.frame_read_only,
                    now_ms,
                    narrow,
                )
            }
        }
        StreamCard::AskCard(data) => {
            fold.pause_collapse.sync(&format!("ask:{}", data.call_node_id), true, now_ms);
            let mut card_data = data.clone();
            if fold.pause_focus == Some(PauseFocus::Ask(card_data.call_node_id)) {
                card_data.focused = true;
            }
            if let Some(&cur) = fold.ask_cursor.get(&card_data.call_node_id) {
                card_data.cursor = cur;
            }
            if let Some(sel) = fold.ask_selected.get(&card_data.call_node_id) {
                card_data.selected = sel.clone();
            }
            card_data.has_draft = card_data.has_draft || fold.has_draft;
            card_data.armed = card_data.armed && fold.ask_armed;
            crate::pause_card::render_ask_card(scene, pal, measurer, &card_data, x, y, w, narrow)
        }
        StreamCard::AskRow(data) => {
            let collapse_key = format!("ask:{}", data.call_node_id);
            let collapse_t = if fold.pause_collapse.contains(&collapse_key) {
                fold.pause_collapse.sync(&collapse_key, false, now_ms)
            } else {
                0.0
            };
            if collapse_t > 0.001 {
                let h = 28.0 + (120.0 - 28.0) * collapse_t;
                let radius = R_CHIP + (R_CARD - R_CHIP) * collapse_t;
                let card = Rect::new(x, y, w, h);
                scene.with_hits_inert(|scene| {
                    scene.fill_rect(card, pal.bg1.faded(collapse_t), radius);
                    scene.push_clip(card);
                    let _ = crate::pause_card::render_ask_row(
                        scene, pal, measurer, data, x, y, w, false, 0.0,
                    );
                    scene.pop_clip();
                    scene.stroke_rect(card, pal.amber_line.faded(collapse_t), 1.0, radius, false);
                });
                card.bottom()
            } else {
                let opened = fold.ask_open.contains(&data.call_node_id);
                let fkey = FoldKey::Ask(data.call_node_id);
                let reveal = fold.revealed(fkey, opened, now_ms);
                crate::pause_card::render_ask_row(scene, pal, measurer, data, x, y, w, opened, reveal)
            }
        }
    }
}

/// Renders the deferred approval split-button dropdown on `LayerId::Overlay` after the Command Deck.
pub fn render_deferred_split_menu(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    fold: &StreamFold,
    keys: Keycaps,
) {
    let Some(menu) = &fold.deferred_split_menu else {
        return;
    };
    let menu_r = menu.rect;
    let approval_id = &menu.approval_id;
    let rule = &menu.rule;
    let mono_tm = TypeRole::Mono.metrics();
    let meta_tm = TypeRole::mono_meta();
    let hdr_tm = TypeRole::Meta.metrics();
    let hdr_lbl = "Allow in this session";
    let session_key = keys.chord("Mod+Shift+Enter");
    let kbd2_w = measurer.measure_width(&session_key, meta_tm.size, true) + 10.0;
    let row_h = 30.0;

    let prev_layer = scene.layer();
    scene.set_layer(vf_gpui::scene::LayerId::Overlay);
    crate::menu::draw_menu_surface(scene, pal, menu_r);
    crate::ui::block_hits(scene, menu_r, "approval:split_menu_bg");

    let row0 = Rect::new(menu_r.x + 4.0, menu_r.y + 4.0, menu_r.w - 8.0, row_h);
    scene.text(
        row0.x + 8.0,
        row0.y + row_h * 0.5 - hdr_tm.line_height * 0.5,
        hdr_lbl,
        pal.fg3,
        hdr_tm.size,
        hdr_tm.line_height,
        false,
        FontWeight::Regular,
        false,
        None,
    );

    let row1 = Rect::new(menu_r.x + 4.0, row0.bottom(), menu_r.w - 8.0, row_h);
    let r1_cy = row1.y + row_h * 0.5;
    let row_hit_id = format!("approval:allow_session:{approval_id}");
    let motion = scene.motion(&row_hit_id);
    if motion.hover > 0.0 {
        scene.fill_rect(row1, pal.hover.faded(motion.hover), 6.0);
    }
    scene.mark_hit_styled(&row_hit_id);
    let kind_icon = match rule.kind {
        vf_harness_proto::events::SessionRuleKind::Command => IconId::Terminal,
        vf_harness_proto::events::SessionRuleKind::Dir => IconId::Folder,
        vf_harness_proto::events::SessionRuleKind::File => IconId::File,
    };
    scene.icon(
        kind_icon,
        Rect::new(row1.x + 8.0, r1_cy - 8.0, 16.0, 16.0),
        pal.fg2,
        ICON_STROKE,
    );
    let kbd2_r = Rect::new(row1.right() - 8.0 - kbd2_w, r1_cy - 9.0, kbd2_w, 18.0);
    scene.stroke_rect(kbd2_r, pal.line, 1.0, 4.0, false);
    scene.text(
        kbd2_r.x + 5.0,
        r1_cy - meta_tm.line_height * 0.5,
        &session_key,
        pal.fg3,
        meta_tm.size,
        meta_tm.line_height,
        true,
        FontWeight::Regular,
        false,
        None,
    );
    let label_x = row1.x + 30.0;
    let label_max_w = (kbd2_r.x - 8.0 - label_x).max(40.0);
    let clipped_rule =
        crate::perm_rules::truncate_middle(measurer, &rule.label, mono_tm.size, true, label_max_w);
    scene.text(
        label_x,
        r1_cy - mono_tm.line_height * 0.5,
        &clipped_rule,
        pal.fg1,
        mono_tm.size,
        mono_tm.line_height,
        true,
        FontWeight::Regular,
        false,
        Some(label_max_w),
    );
    if clipped_rule != rule.label {
        crate::ui::hit_with_tooltip(
            scene,
            row1,
            "approval:allow_session",
            approval_id,
            rule.label.clone(),
            None,
        );
    } else {
        hit(scene, row1, "approval:allow_session", approval_id);
    }
    scene.set_layer(prev_layer);
}

#[cfg(test)]
mod tests {
    use super::*;

    enum B {
        T,
        Live,
        Text(&'static str),
        Tool(&'static str, ToolStatus, bool),
        Approval,
        Error,
    }

    fn turn(spec: &[B], is_live: bool) -> StreamTurn {
        let blocks = spec
            .iter()
            .enumerate()
            .map(|(i, b)| {
                let id = i as i64 + 10;
                match b {
                    B::T | B::Live => TurnBlock::Thought { node_id: id, duration_ms: Some(100), detail: "why".to_owned(), live: matches!(b, B::Live) },
                    B::Text(text) => TurnBlock::Prose((*text).to_owned()),
                    B::Tool(tool, status, edits) => TurnBlock::Tool(ToolStep {
                        node_id: id,
                        tool: (*tool).to_owned(),
                        summary: "arg".to_owned(),
                        status: *status,
                        duration_ms: Some(50),
                        output: "out".to_owned(),
                        changed: edits.then(|| ChangedFile { path: format!("f{i}.rs"), added: 3, removed: 1 }),
                        approved_by_rule: None,
                        policy_blocked: false,
                    }),
                    B::Approval => TurnBlock::Card(StreamCard::Approval {
                        approval_id: "a".to_owned(),
                        who: "bash".to_owned(),
                        scope_tags: Vec::new(),
                        command: "rm".to_owned(),
                        armed: true,
                        session_rule: None,
                    }),
                    B::Error => TurnBlock::Card(StreamCard::ErrorRecovery { reason: "r".to_owned(), code: String::new(), has_image: false }),
                }
            })
            .collect::<Vec<_>>();
        StreamTurn {
            node_id: 1,
            is_fork: false,
            is_live,
            is_error: false,
            is_approval: spec.iter().any(|b| matches!(b, B::Approval)),
            hide_prompt: false,
            recipient: None,
            picked_up: false,
            wake: None,
            prompt: "p".to_owned(),
            attachments: Vec::new(),
            sibling_idx: 1,
            sibling_total: 1,
            ends_ms: vec![0; blocks.len()],
            blocks,
            start_ms: 0,
            show_caret: false,
            caret_alpha: 0.0,
            receipt: None,
        }
    }

    fn name(turn: &StreamTurn, i: usize) -> String {
        match &turn.blocks[i] {
            TurnBlock::Thought { .. } => "T".to_owned(),
            TurnBlock::Prose(text) => text.clone(),
            TurnBlock::Tool(step) => step.tool.clone(),
            TurnBlock::Card(StreamCard::Approval { .. }) => "approval".to_owned(),
            TurnBlock::Card(StreamCard::ErrorRecovery { .. }) => "error".to_owned(),
            other => format!("{other:?}"),
        }
    }

    /// What a reader sees for a turn, one entry per piece.
    fn visible(turn: &StreamTurn) -> Vec<String> {
        layout_turn(turn)
            .into_iter()
            .map(|piece| match piece {
                TurnPiece::Block(i) => name(turn, i),
                TurnPiece::Step { idx, narration, tail, .. } => {
                    let mut s = format!("row {}", name(turn, idx));
                    for i in narration {
                        s.push_str(&format!(" +{}", name(turn, i)));
                    }
                    if let Some(t) = tail {
                        s.push_str(&format!(" below:{}", name(turn, t)));
                    }
                    s
                }
                TurnPiece::Work(seg) => {
                    let mut s = format!("{} steps", seg.steps);
                    if let Some((tool, arg)) = &seg.current {
                        s.push_str(&format!(" now:{tool} {arg}"));
                    }
                    if seg.added + seg.removed > 0 {
                        s.push_str(&format!(" +{} −{}", seg.added, seg.removed));
                    }
                    if seg.failed > 0 {
                        s.push_str(&format!(" x{}", seg.failed));
                    }
                    if let Some(t) = seg.tail {
                        s.push_str(&format!(" below:{}", name(turn, t)));
                    }
                    s
                }
                TurnPiece::Exposed(i) => match exposed_card(&turn.blocks[i]) {
                    Some(StreamCard::Command { .. }) => "command card".to_owned(),
                    Some(StreamCard::Diff { .. }) => "diff card".to_owned(),
                    _ => format!("row {}", name(turn, i)),
                },
            })
            .collect()
    }

    #[test]
    fn steps_fold_into_one_row_and_results_stay_visible() {
        use B::*;
        use ToolStatus::{Done, Failed, Running};
        const LONG: &str = "## Plan\n\n- one\n- two";
        let cases: Vec<(&str, Vec<B>, bool, Vec<&str>)> = vec![
            ("text only", vec![Text("answer")], false, vec!["answer"]),
            ("one thought", vec![T, Text("answer")], false, vec!["row T", "answer"]),
            ("a run of steps", vec![T, Text("look"), Tool("bash", Done, false), T, Tool("read", Done, false), Text("answer")], false,
                vec!["4 steps", "answer"]),
            ("narration opens with its single step", vec![Text("look"), Tool("read", Done, false), Text("answer")], false,
                vec!["row read +look", "answer"]),
            ("edits and failures show on the row", vec![T, Tool("edit", Done, true), Tool("edit", Done, true), Tool("bash", Failed, false),
                Tool("bash", Done, false), Text("answer")], false, vec!["5 steps +6 −2 x1", "answer"]),
            ("long text between steps splits them", vec![T, Tool("read", Done, false), Text(LONG), Tool("bash", Done, false), Text("answer")], false,
                vec!["2 steps", LONG, "row bash", "answer"]),
            ("a turn without text shows its last step", vec![T, Tool("read", Done, false), Tool("bash", Done, false)], false,
                vec!["2 steps", "command card"]),
            ("one step before the last", vec![T, Tool("bash", Done, false)], false, vec!["row T", "command card"]),
            ("a failed run keeps its error card", vec![T, Tool("read", Done, false), Error], false, vec!["2 steps", "error"]),
            ("an approval never folds", vec![T, Tool("read", Done, false), Text("next I delete it"), Approval], false,
                vec!["2 steps below:next I delete it", "approval"]),
            ("a live row names the running step", vec![T, Text("run it"), Tool("bash", Running, false)], true,
                vec!["2 steps now:bash arg below:run it"]),
            ("a live thought", vec![Tool("read", Done, false), Live], true, vec!["2 steps now:Thinking "]),
            ("a written file without text", vec![T, Tool("write", Done, true)], false, vec!["row T", "diff card"]),
        ];
        for (label, spec, live, want) in cases {
            let t = turn(&spec, live);
            assert_eq!(visible(&t), want, "{label}");
        }
    }

    #[test]
    fn a_segment_keeps_its_index_when_the_run_ends() {
        use B::*;
        let live = turn(&[T, Text("run it"), Tool("bash", ToolStatus::Running, false)], true);
        let done = turn(&[T, Text("run it"), Tool("bash", ToolStatus::Done, false), Text("## Done\n\n- ok")], false);
        let ordinal = |t: &StreamTurn| layout_turn(t).into_iter().find_map(|p| match p {
            TurnPiece::Work(seg) => Some(seg.ordinal),
            _ => None,
        });
        assert_eq!(ordinal(&live), Some(0));
        assert_eq!(ordinal(&done), Some(0), "an opened row stays open after the run ends");
    }

    #[test]
    fn a_work_row_shows_wall_time_or_the_measured_steps() {
        use B::*;
        let mut t = turn(&[T, Tool("read", ToolStatus::Done, false), Text("answer")], false);
        let seg = |t: &StreamTurn| layout_turn(t).into_iter().find_map(|p| match p {
            TurnPiece::Work(seg) => Some(seg),
            _ => None,
        });
        assert_eq!(seg(&t).and_then(|s| s.duration_ms), Some(150), "without timestamps the measured steps add up");
        t.start_ms = 1_000;
        t.ends_ms = vec![1_400, 1_900, 2_500];
        assert_eq!(seg(&t).and_then(|s| s.duration_ms), Some(900), "from the prompt to the last step");
        t.is_live = true;
        assert_eq!(seg(&t).and_then(|s| s.duration_ms), None, "a live row shows no time");
    }

    #[test]
    fn short_text_is_one_plain_paragraph() {
        assert!(is_short_text("I look at the folder first."));
        assert!(!is_short_text("one\n\ntwo"));
        assert!(!is_short_text("- item"));
        assert!(!is_short_text("1. item"));
        assert!(!is_short_text("| a |"));
        assert!(!is_short_text(&"x".repeat(161)));
    }

    #[test]
    fn a_live_step_name_changes_at_most_every_hold_period() {
        let mut fold = StreamFold::default();
        let key = (1, 0);
        let a = Some(("bash".to_owned(), "ls".to_owned()));
        let b = Some(("read".to_owned(), "a".to_owned()));
        assert_eq!(fold.hold_current(key, a.clone(), 1_000), a);
        assert_eq!(fold.hold_current(key, b.clone(), 1_100), a);
        assert_eq!(fold.hold_current(key, b.clone(), 1_200), b);
        assert_eq!(fold.hold_current(key, None, 1_300), None);
    }

    struct Fixed;

    impl TextMeasurer for Fixed {
        fn measure_width(&self, text: &str, size: f32, _mono: bool) -> f32 {
            text.chars().count() as f32 * size * 0.55
        }

        fn measure_weighted(&self, text: &str, size: f32, mono: bool, _weight: FontWeight) -> f32 {
            self.measure_width(text, size, mono)
        }
    }

    /// Longer than a narration, so it stays a piece of its own below the work row.
    const LONG_REPLY: &str = "The retry now backs off from 200 ms and only fires on timeouts. Every other error still surfaces at once, and the new test covers both the cap and the timeout path.";

    fn two_turns() -> Vec<StreamTurn> {
        let mut first = turn(&[B::T, B::Tool("read", ToolStatus::Done, false), B::Tool("bash", ToolStatus::Done, false), B::Text(LONG_REPLY)], false);
        first.node_id = 1;
        let mut second = turn(&[B::Text("second reply")], false);
        second.node_id = 2;
        vec![first, second]
    }

    fn draw(fold: &mut StreamFold, turns: &[StreamTurn], scroll_y: f32, now_ms: u64, anchoring: bool) -> (StreamLayout, Vec<(i64, f32)>, vf_gpui::scene::SceneFrame) {
        let pal = Palette2026::for_mode(vf_gpui::theme::ThemeMode::Light);
        let mut scene = SceneBuilder::new(1280.0, 400.0, 1.0);
        let mut tops = Vec::new();
        let stage = Rect::new(0.0, 40.0, 1280.0, 360.0);
        let layout = render_work_stream(&mut scene, &pal, &Fixed, stage, scroll_y, 0.0, &[], turns, None, None, fold, &mut tops, now_ms, false, 100.0, anchoring, false, Keycaps::default(), false);
        (layout, tops, scene.finish())
    }

    #[test]
    fn selection_copies_open_step_details_and_command_output_in_stream_order() {
        let mut turn = turn(&[B::T, B::Tool("read", ToolStatus::Done, false), B::Text("reply")], false);
        turn.blocks.push(TurnBlock::Card(StreamCard::Command {
            call_node_id: 20,
            job: Some(CommandJob {
                id: "command".to_owned(),
                status: vf_harness_proto::jobs::JobStatus::Running,
                tail_base: 0,
            }),
            cmd: "echo fixture".to_owned(),
            passed_label: None,
            elapsed: String::new(),
            running: true,
            tail: vec!["line one".to_owned(), "中文".to_owned()],
        }));
        let mut fold = StreamFold { reduced_motion: true, ..StreamFold::default() };
        fold.toggle_work((turn.node_id, 0), 0);
        fold.toggle_step(10, 0);
        fold.toggle_step(11, 0);
        let stage = Rect::new(0.0, 40.0, 1280.0, 560.0);
        let mut scene = SceneBuilder::new(1280.0, 600.0, 1.0);
        let pal = Palette2026::for_mode(vf_gpui::theme::ThemeMode::Light);
        render_work_stream(
            &mut scene, &pal, &Fixed, stage, 0.0, 0.0, &[], &[turn], None, None, &mut fold,
            &mut Vec::new(), 0, false, 100.0, false, false, Keycaps::default(), true,
        );
        let mut selection = vf_gpui::selection::SelectionIndex::new();
        selection.set_spans(scene.take_selectable_text());
        selection.select_all();
        assert_eq!(selection.selected_text(), "p\n\nwhy\n\nout\n\nreply\n\nline one\n中文");
    }

    fn prompt_y(frame: &vf_gpui::scene::SceneFrame, node: i64) -> Option<f32> {
        let id = format!("turn:prompt:{node}");
        frame.hit_regions.iter().find(|h| h.id == id).map(|h| h.rect.y)
    }

    fn texts(frame: &vf_gpui::scene::SceneFrame) -> Vec<String> {
        frame
            .all_commands()
            .filter_map(|c| match c {
                vf_gpui::scene::DrawCommand::Text { text, .. } => Some(text.clone()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn a_finished_turn_ends_with_one_receipt_line_that_fades_in() {
        let mut turns = vec![turn(&[B::Text("plain answer")], false)];
        turns[0].node_id = 1;
        turns[0].receipt = Some(TurnReceipt {
            duration_ms: Some(12_400),
            prefill_tok_s: Some(1_900.0),
            decode_tok_s: Some(47.3),
            cached_percent: Some(94),
            detail: Some("18.4k in · 412 out · TTFT 0.8 s".to_owned()),
        });
        let mut fold = StreamFold::default();
        let (bare, _, _) = {
            let mut plain = turns.clone();
            plain[0].receipt = None;
            draw(&mut StreamFold::default(), &plain, 0.0, 0, false)
        };
        let (with, _, frame) = draw(&mut fold, &turns, 0.0, 0, false);
        let shown = texts(&frame);
        for item in ["12.4s", "prefill 1.9k tok/s", "decode 47.3 tok/s", "cached 94%"] {
            assert!(shown.iter().any(|t| t == item), "{item} missing from {shown:?}");
        }
        assert_eq!(with.total_h - bare.total_h, RECEIPT_GAP + TypeRole::mono_meta().line_height);
        assert_eq!(
            frame.tooltips.get("turn:receipt:1").map(|t| t.label.as_str()),
            Some("18.4k in · 412 out · TTFT 0.8 s")
        );
        assert!(frame.hit_regions.iter().any(|h| h.id == "turn:receipt:1" && h.cursor == CursorKind::Default));

        // The run ending starts a fade that settles.
        fold.receipt_in = Some(1_000);
        let _ = draw(&mut fold, &turns, 0.0, 1_000, false);
        assert!(fold.receipt_alpha(1, 1_000) < 0.01);
        assert!(fold.is_animating(1_000 + crate::tokens::M_ENTER - 1));
        let _ = draw(&mut fold, &turns, 0.0, 1_000 + crate::tokens::M_ENTER, false);
        assert!(!fold.is_animating(1_000 + crate::tokens::M_ENTER));
        assert_eq!(fold.receipt_alpha(1, 1_000 + crate::tokens::M_ENTER), 1.0);

        // A live turn has no line, and a narrow screen leaves out `cached`.
        let mut live = turns.clone();
        live[0].is_live = true;
        let (_, _, live_frame) = draw(&mut StreamFold::default(), &live, 0.0, 0, false);
        assert!(!texts(&live_frame).iter().any(|t| t == "12.4s"));
        assert_eq!(
            turns[0].receipt.as_ref().map(|r| r.items(true)),
            Some(vec!["12.4s".to_owned(), "prefill 1.9k tok/s".to_owned(), "decode 47.3 tok/s".to_owned()])
        );
        let zero = TurnReceipt { cached_percent: Some(0), ..TurnReceipt::default() };
        assert!(zero.items(false).is_empty());
    }

    #[test]
    fn a_work_row_reveals_its_steps_and_stops_asking_for_frames() {
        let turns = two_turns();
        let mut fold = StreamFold::default();
        let (closed, _, _) = draw(&mut fold, &turns, 0.0, 0, false);
        fold.toggle_work((1, 0), 1_000);
        let (mid, _, _) = draw(&mut fold, &turns, 0.0, 1_070, false);
        assert!(fold.is_animating(1_070));
        let (open, _, _) = draw(&mut fold, &turns, 0.0, 1_000 + FOLD_OPEN_MS, false);
        assert!(mid.total_h > closed.total_h && mid.total_h < open.total_h, "{} {} {}", closed.total_h, mid.total_h, open.total_h);
        assert!(!fold.is_animating(1_000 + FOLD_OPEN_MS), "the reveal ends after 140 ms");
        fold.toggle_work((1, 0), 2_000);
        assert!(fold.is_animating(2_000 + crate::tokens::M_EXIT - 1));
        let (shut, _, _) = draw(&mut fold, &turns, 0.0, 2_000 + crate::tokens::M_EXIT, false);
        assert_eq!(shut.total_h, closed.total_h);
        assert!(!fold.is_animating(2_000 + crate::tokens::M_EXIT));

        let mut still = StreamFold { reduced_motion: true, ..StreamFold::default() };
        still.toggle_work((1, 0), 0);
        assert!(!still.is_animating(0), "reduced motion opens at once");
        assert_eq!(draw(&mut still, &turns, 0.0, 0, false).0.total_h, open.total_h);
    }

    #[test]
    fn opening_a_row_above_the_viewport_keeps_the_visible_turn_in_place() {
        let turns = two_turns();
        let mut fold = StreamFold { reduced_motion: true, ..StreamFold::default() };
        let (_, tops, _) = draw(&mut fold, &turns, 0.0, 0, true);
        let second_top = tops.iter().find(|(id, _)| *id == 2).map(|(_, t)| *t).unwrap_or(0.0);
        // Scroll so the second prompt sits at the top of the viewport.
        let scroll = second_top;
        let (before, _, frame) = draw(&mut fold, &turns, scroll, 0, true);
        assert_eq!(before.scroll_delta, 0.0);
        let y0 = prompt_y(&frame, 2);
        fold.toggle_work((1, 0), 0);
        let (after, _, frame) = draw(&mut fold, &turns, scroll, 0, true);
        assert!(after.scroll_delta > 0.0, "the opened steps above add their height to the scroll offset");
        assert_eq!(prompt_y(&frame, 2), y0, "the second prompt does not move");
        // The next frame draws at the moved offset with no further shift.
        let (settled, _, frame) = draw(&mut fold, &turns, scroll + after.scroll_delta, 0, true);
        assert_eq!(settled.scroll_delta, 0.0);
        assert_eq!(prompt_y(&frame, 2), y0);
        // Closing it again gives the height back.
        fold.toggle_work((1, 0), 0);
        let (closed, _, frame) = draw(&mut fold, &turns, scroll + after.scroll_delta, 0, true);
        assert!((closed.scroll_delta + after.scroll_delta).abs() < 0.01);
        assert_eq!(prompt_y(&frame, 2), y0);
        // Without anchoring the turn moves.
        let mut free = StreamFold { reduced_motion: true, ..StreamFold::default() };
        let _ = draw(&mut free, &turns, scroll, 0, false);
        free.toggle_work((1, 0), 0);
        let (moved, _, frame) = draw(&mut free, &turns, scroll, 0, false);
        assert_eq!(moved.scroll_delta, 0.0);
        assert_ne!(prompt_y(&frame, 2), y0);
    }

    #[test]
    fn markdown_quotes_the_prompt_and_keeps_only_reply_text() {
        let mut t = turn(&[B::T, B::Tool("bash", ToolStatus::Done, false), B::Text("Fixed it.")], false);
        t.prompt = "Fix the bug\n\nin net.rs".to_owned();
        assert_eq!(turn_markdown(&t), "> Fix the bug\n>\n> in net.rs\n\nFixed it.\n");
        assert_eq!(conversation_markdown("Bug", &[t]), "# Bug\n\n> Fix the bug\n>\n> in net.rs\n\nFixed it.\n");
    }

}
