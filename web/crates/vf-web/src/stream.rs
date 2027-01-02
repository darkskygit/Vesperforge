use crate::ui::surface::{FloatDepth, FloatKind, float};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::ops::Range;
use std::rc::Rc;
use std::sync::Arc;

use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::{InlineRow, Rect};
use vf_gpui::scene::{FontWeight, HitHoverStyle, ICON_STROKE, IconId, PathData, SceneBuilder, TextAlign};
use vf_gpui::selection::SpanBreak;
use vf_gpui::text::{TextMeasurer, wrap_text_lines_with_breaks};

use crate::inspector::{ChangedFileSummary, DiffCardRenderOpts, render_diff_file_card};
use crate::tokens::{
    HAIRLINE, PROSE_MAX_W, Palette2026, R_CARD, R_CHIP, RectExt, SPINE_AXIS_GAP, SPINE_OFFSET_X,
    SPINE_W, STICKY_HEADER_H, TypeRole, single_axis_bounds, truncate_end,
};
use crate::ui::{BadgeStyle, ButtonHit, ButtonIcon, ButtonKind, ButtonLeading, ButtonSpec, ButtonStyle, ButtonTrailing, KEYCAP_H, KeycapStyle, Keycaps, MetaOverflow, badge, badge_width, hit, hit_styled, hit_with_tooltip, icon_button, keycap, keycap_width, label_in, meta_row, split_button};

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
    crate::ui::media::thumb_width(att.size.filter(|_| att.is_image()), h)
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

/// Provenance and plain text of a cross-session message delivered to a single-agent session,
/// or an incoming team message delivered to a team member.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SessionMessageMeta {
    pub from_session: String,
    pub from_title: String,
    pub message: String,
    pub team: Option<TeamMessageMeta>,
}

/// Incoming team message metadata rendered above a member's prompt bubble.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TeamMessageMeta {
    pub from: String,
    pub from_label: String,
    pub peek_uid: Option<String>,
    pub is_system: bool,
    pub body: String,
}

/// Formats the `From ...` source label for a cross-session message.
pub fn session_message_source_label(from_title: &str) -> String {
    let clean = from_title.trim();
    if clean.is_empty() {
        "From another session".to_owned()
    } else {
        format!("From {clean}")
    }
}

/// Formats a single-line title and preview for sticky bars, tree rows and markdown export.
pub fn session_message_one_line(msg: &SessionMessageMeta) -> String {
    let label = session_message_source_label(&msg.from_title);
    let preview = msg
        .message
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or("");
    if preview.is_empty() {
        label
    } else {
        format!("{label}  {preview}")
    }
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
    pub prompt: String,
    pub wake: Option<vf_harness_proto::jobs::JobWakeMeta>,
    pub session_message: Option<SessionMessageMeta>,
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
    /// Whether the final step of this turn may expand into an `Exposed` card when no prose follows.
    pub allow_exposed: bool,
}

/// The measured figures of one turn. A missing figure is left out of the line.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TurnReceipt {
    pub duration_ms: Option<u64>,
    pub prefill_tok_s: Option<f64>,
    pub decode_tok_s: Option<f64>,
    /// Cache share of the prompt, shown only above zero.
    pub cached_percent: Option<u8>,
}

impl TurnReceipt {
    /// The line's items: `12.4s`, `prefill 1.9k tok/s`, `decode 47.3 tok/s`, `cached 94%`.
    /// Narrow screens leave out `cached`.
    pub fn items(&self, narrow: bool) -> Vec<String> {
        let mut items = Vec::with_capacity(4);
        if let Some(ms) = self.duration_ms {
            items.push(format_receipt_duration(ms));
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

pub(crate) fn format_receipt_duration(ms: u64) -> String {
    format!("{:.1}s", ms as f64 / 1000.0)
}

/// Space between a turn's last block and its receipt line.
const RECEIPT_GAP: f32 = 6.0;
/// Step-row disclosure chevron box width and gap to the step icon.
const STEP_CHEVRON_BOX: f32 = 12.0;
const STEP_CHEVRON_GAP: f32 = 6.0;
/// Total horizontal slot reserved for a step row's disclosure chevron. Opened step content
/// indents by it, so it lines up with the step icon.
const STEP_CHEVRON_SLOT: f32 = STEP_CHEVRON_BOX + STEP_CHEVRON_GAP;
/// The drawn chevron glyph inside its box.
const STEP_CHEVRON_ICON: f32 = 11.0;
/// How far a step row's hover fill and hit area reach past the text column on each side.
const STEP_ROW_BLEED: f32 = 8.0;
/// Step icon size and its gap to the title.
const STEP_ICON: f32 = 16.0;
const STEP_ICON_GAP: f32 = 6.0;
/// Gap between peers in a step row: a title and its secondary text, the items of the right
/// status cluster, and the left text and that cluster.
const STEP_GAP: f32 = 8.0;
/// Gap inside a tight pair: a count and its unit word, a failure count and its mark.
const STEP_PAIR_GAP: f32 = 4.0;
/// Gap between the added and removed line counts.
const CHANGE_COUNT_GAP: f32 = 6.0;
/// Narrowest room worth drawing secondary step text into.
const STEP_MIN_TEXT: f32 = 24.0;

/// Horizontal padding inside embedded output and preview wells.
const WELL_PAD_X: f32 = 12.0;
/// Standard horizontal and vertical padding inside stream cards.
const CARD_PAD_X: f32 = 12.0;
const CARD_PAD_Y: f32 = 12.0;
/// Leading icon size and icon-to-title gap in stream card headers.
const CARD_HEAD_ICON: f32 = 16.0;
const CARD_HEAD_ICON_GAP: f32 = 8.0;
/// Visible gap between the spine and each node or end mark it passes.
const SPINE_MARK_GAP: f32 = 4.0;
/// Radius of a turn node dot and of a fork node diamond.
const TURN_NODE_R: f32 = 4.5;
const FORK_NODE_R: f32 = 5.5;
/// Size of the error cross at the spine end, and its center below the error card top.
const ERROR_MARK: f32 = 14.0;
const ERROR_MARK_CY: f32 = 18.0;
/// How far the cross ink sits inside its box: its strokes with round caps span 3.5 to 12.5
/// of 16 units, and 3.5 / 16 * 14 is about 3.06 px.
const ERROR_MARK_INSET: f32 = 3.0;
/// Radius of the approval dot at the spine end, and its center below the approval card top.
const APPROVAL_MARK_R: f32 = 3.5;
const APPROVAL_MARK_CY: f32 = 22.0;
/// Radius of the live spinner at the spine end, and its center above the turn bottom. The
/// spinner stroke adds half its width to the visible edge.
const LIVE_MARK_R: f32 = 5.5;
const LIVE_MARK_LIFT: f32 = 10.5;
/// Failure mark at the right of a step row.
const FAIL_MARK: f32 = 13.0;
/// Width of the plugin key at the right of a step row.
const STEP_KEY: f32 = 28.0;
/// Small status marks in a step row: plan and rule badges and the running spinner.
const STATUS_MARK: f32 = 12.0;
/// Horizontal padding and height of a work row's change pill.
const CHANGE_PILL_PAD_X: f32 = 6.0;
const CHANGE_PILL_H: f32 = 20.0;
/// Command icon of a wake row, smaller than a step icon since the row has no chevron.
const WAKE_ICON: f32 = 14.0;
/// Gap between a wake row's text and its rewind and tree keys.
const WAKE_KEY_GAP: f32 = 4.0;
/// Height of Command and Job card header bars.
const COMMAND_HEAD_H: f32 = 36.0;

/// Shared layout of one stream step row. The left end holds the chevron slot, the icon and
/// the title, then secondary text. The right end holds a status cluster with `STEP_GAP`
/// between its items, and the left text stops `STEP_GAP` short of it.
struct StepRow {
    row: Rect,
    cy: f32,
    left: f32,
    right: f32,
}

impl StepRow {
    /// A row whose text column starts at `x` and spans `w`.
    fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        let row = Rect::new(x - STEP_ROW_BLEED, y, w + STEP_ROW_BLEED * 2.0, h);
        Self { row, cy: row.center_y(), left: x, right: x + w }
    }

    /// Reserves the chevron slot and draws the chevron when the row can open.
    fn chevron(&mut self, scene: &mut SceneBuilder, pal: &Palette2026, open: Option<bool>) {
        if let Some(open) = open {
            // The glyph sits half a pixel above its box so its optical center meets the title.
            let glyph = Rect::new(self.left, self.cy - STEP_CHEVRON_BOX * 0.5 - 0.5, STEP_CHEVRON_ICON, STEP_CHEVRON_ICON);
            scene.icon(if open { IconId::ChevDown } else { IconId::ChevRight }, glyph, pal.fg3, ICON_STROKE);
        }
        self.left += STEP_CHEVRON_SLOT;
    }

    /// The square box of a `size` icon at the left end. The title follows `STEP_ICON_GAP` after it.
    fn take_icon(&mut self, size: f32) -> Rect {
        let rect = Rect::new(self.left, self.cy - size * 0.5, size, size);
        self.left += size + STEP_ICON_GAP;
        rect
    }

    fn icon(&mut self, scene: &mut SceneBuilder, id: IconId, size: f32, color: vf_gpui::theme::Color) {
        let rect = self.take_icon(size);
        scene.icon(id, rect, color, ICON_STROKE);
    }

    /// Space left for text between the two ends.
    fn room(&self) -> f32 {
        (self.right - self.left).max(0.0)
    }

    /// Draws one line of text at the left end and moves past it plus `gap`. The text is
    /// clipped to `max_w`.
    #[allow(clippy::too_many_arguments)]
    fn text(&mut self, scene: &mut SceneBuilder, measurer: &dyn TextMeasurer, text: &str, color: vf_gpui::theme::Color, tm: vf_gpui::text::TypeMetrics, weight: FontWeight, max_w: f32, gap: f32) {
        let w = measurer.measure_width(text, tm.size, tm.mono, weight).min(max_w);
        label_in(scene, Rect::new(self.left, self.row.y, max_w, self.row.h), text, color, tm, weight, TextAlign::Left);
        self.left += w + gap;
    }

    /// Takes a slot of width `w` from the right end of the status cluster.
    fn take_right(&mut self, w: f32) -> Rect {
        self.right -= w;
        let slot = Rect::new(self.right, self.row.y, w, self.row.h);
        self.right -= STEP_GAP;
        slot
    }

    /// Draws right aligned text as the next status item.
    fn right_text(&mut self, scene: &mut SceneBuilder, measurer: &dyn TextMeasurer, text: &str, color: vf_gpui::theme::Color, tm: vf_gpui::text::TypeMetrics) {
        let w = measurer.measure_width(text, tm.size, tm.mono, FontWeight::Regular);
        let slot = self.take_right(w);
        // The label box reaches back to the row start so a measured width never clips the text.
        let label = Rect::new(self.row.x, slot.y, slot.right() - self.row.x, slot.h);
        label_in(scene, label, text, color, tm, FontWeight::Regular, TextAlign::Right);
    }
}

#[derive(Clone, Copy)]
struct CardInsets {
    left: f32,
    right: f32,
    top: f32,
    bottom: f32,
}

impl CardInsets {
    const STANDARD: Self = Self {
        left: CARD_PAD_X,
        right: CARD_PAD_X,
        top: CARD_PAD_Y,
        bottom: CARD_PAD_Y,
    };

    const fn prompt(narrow: bool) -> Self {
        Self {
            right: if narrow { 16.0 } else { CARD_PAD_X },
            ..Self::STANDARD
        }
    }

    const fn approval(narrow: bool) -> Self {
        Self {
            bottom: if narrow { 16.0 } else { CARD_PAD_Y },
            ..Self::STANDARD
        }
    }

    const fn error_recovery() -> Self {
        Self {
            top: 10.0,
            ..Self::STANDARD
        }
    }

    fn title_x(self, card_x: f32) -> f32 {
        card_x + self.left + CARD_HEAD_ICON + CARD_HEAD_ICON_GAP
    }

    fn content_w(self, card_w: f32) -> f32 {
        card_w - self.left - self.right
    }
}

/// Paints the amber card and shield of a card that waits for an answer. Returns the top of its header.
fn shield_card(scene: &mut SceneBuilder, pal: &Palette2026, card: Rect, insets: CardInsets) -> f32 {
    scene.fill_rect(card, pal.amber_bg, R_CARD);
    let top = card.y + insets.top;
    scene.icon(IconId::Shield, Rect::new(card.x + insets.left, top + 6.0, CARD_HEAD_ICON, CARD_HEAD_ICON), pal.amber, ICON_STROKE);
    top
}

/// Shared 36 px header geometry for Command and Job cards.
struct CommandCardHead {
    head: Rect,
    row: InlineRow,
    cy: f32,
}

impl CommandCardHead {
    fn new(head: Rect) -> Self {
        let mut row = InlineRow::new(head, CARD_PAD_X, CARD_PAD_X, CARD_HEAD_ICON_GAP);
        let _ = row.take_left(CARD_HEAD_ICON);
        Self { head, row, cy: head.center_y() }
    }

    fn take_chevron(&mut self, scene: &mut SceneBuilder, pal: &Palette2026, arrow: IconId) {
        // Reserve 16 px so the 12 px chevron sits at `head.right() - 12` with a 12 px gap to its left neighbor.
        let slot = self.row.take_right(16.0);
        scene.icon(arrow, Rect::new(slot.right() - 12.0, self.cy - 6.0, 12.0, 12.0), pal.fg3, ICON_STROKE);
    }

    fn take_right(&mut self, w: f32) -> Rect {
        self.row.take_right(w)
    }

    fn take_elapsed(&mut self, scene: &mut SceneBuilder, pal: &Palette2026, measurer: &dyn TextMeasurer, elapsed: &str) {
        let elapsed_tm = TypeRole::mono_meta();
        let ew = measurer.measure_width(elapsed, elapsed_tm.size, elapsed_tm.mono, FontWeight::Regular);
        let slot = self.row.take_right(ew);
        label_in(scene, slot, elapsed, pal.fg3, elapsed_tm, FontWeight::Regular, TextAlign::Right);
    }

    fn finish(self, scene: &mut SceneBuilder, pal: &Palette2026, measurer: &dyn TextMeasurer, cmd: &str) {
        let mono_tm = TypeRole::Mono.metrics();
        scene.icon(
            IconId::Terminal,
            Rect::new(self.head.x + CARD_PAD_X, self.cy - CARD_HEAD_ICON * 0.5, CARD_HEAD_ICON, CARD_HEAD_ICON),
            pal.fg2,
            ICON_STROKE,
        );
        let cmd_slot = self.row.rest();
        let cmd = crate::perm_rules::truncate_middle(measurer, cmd, mono_tm.size, true, FontWeight::Regular, cmd_slot.w);
        label_in(scene, cmd_slot, cmd, pal.fg1, mono_tm, FontWeight::Regular, TextAlign::Left);
    }
}

/// Text payload for a reasoning step. Collapsed rows carry only `has_text` so building
/// turns never clones the underlying reasoning string.
#[derive(Clone, Debug)]
pub enum ThoughtText {
    Collapsed { has_text: bool },
    Open { text: Arc<str>, rev: u64 },
}

impl ThoughtText {
    pub fn collapsed(has_text: bool) -> Self {
        Self::Collapsed { has_text }
    }

    pub fn open(text: impl Into<Arc<str>>) -> Self {
        Self::Open { text: text.into(), rev: 0 }
    }

    pub fn open_with_rev(text: Arc<str>, rev: u64) -> Self {
        Self::Open { text, rev }
    }

    pub fn is_empty(&self) -> bool {
        match self {
            Self::Collapsed { has_text } => !*has_text,
            Self::Open { text, .. } => text.is_empty(),
        }
    }

    pub fn as_str(&self) -> &str {
        match self {
            Self::Collapsed { .. } => "",
            Self::Open { text, .. } => text,
        }
    }
}

impl PartialEq for ThoughtText {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Collapsed { has_text: a }, Self::Collapsed { has_text: b }) => a == b,
            (Self::Open { text: a, rev: ra }, Self::Open { text: b, rev: rb }) => {
                if Arc::ptr_eq(a, b) && ra == rb {
                    return true;
                }
                if *ra != 0 && *ra == *rb && a.len() == b.len() {
                    return true;
                }
                a.as_ref() == b.as_ref()
            }
            _ => false,
        }
    }
}

/// One piece of a reply.
#[derive(Clone, Debug, PartialEq)]
pub enum TurnBlock {
    /// Reasoning of one or more adjacent steps. `duration_ms` is the time the model streamed
    /// it, when the harness measured it.
    Thought {
        node_id: i64,
        duration_ms: Option<u64>,
        detail: ThoughtText,
        live: bool,
    },
    LiveStage { label: &'static str, elapsed_ms: Option<u64> },
    /// Markdown text.
    Prose(String),
    /// A tool call.
    Tool(ToolStep),
    Images(ToolImageBlock),
    Card(StreamCard),
    /// Outgoing team message sent by a member via `send`.
    TeamSend {
        call_node_id: i64,
        to: Vec<String>,
        to_label: String,
        to_peek_uid: Option<String>,
        body: String,
        failed_reason: Option<String>,
    },
    /// A summary that replaced earlier context: a hand off or a rewind that kept the
    /// abandoned turns as a summary. `tokens` is the context before and after a hand off.
    /// `handoff` marks the row of a hand off whose checkpoint has not landed.
    Summary { node_id: i64, text: String, tokens: Option<(u64, u64)>, handoff: Option<HandoffRow> },
}

/// The node id of the row a requested hand off shows until its checkpoint lands.
pub const HANDOFF_ROW: i64 = -1;

#[derive(Clone, Debug, PartialEq)]
pub enum HandoffRow {
    Writing,
    /// The reason the request failed. The row offers `Retry`.
    Failed(String),
}

#[derive(Clone, Debug, PartialEq)]
pub struct ToolImageBlock {
    pub call_node_id: i64,
    pub images: Vec<StreamAttachment>,
    pub duration_ms: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToolStatus {
    Streaming { arg_bytes: u64 },
    Queued,
    Running,
    Done,
    Failed,
    /// The call started and its run stopped before it reported a result.
    Unknown,
    /// The call never ran on this branch.
    Skipped,
}

impl ToolStatus {
    /// The mark and tooltip of a call that reported no result.
    pub(crate) fn stopped_mark(self) -> Option<(crate::ui::status::StatusDot, &'static str)> {
        use crate::ui::status::StatusDot;
        match self {
            Self::Unknown => Some((StatusDot::Attention, "Result unknown")),
            Self::Skipped => Some((StatusDot::Skipped, "Skipped")),
            Self::Streaming { .. } | Self::Queued | Self::Running | Self::Done | Self::Failed => None,
        }
    }

    /// What an open row says about a call that reported no result.
    pub(crate) fn stopped_sentence(self) -> Option<&'static str> {
        match self {
            Self::Unknown => Some("This call stopped before it reported a result. It may have run."),
            Self::Skipped => Some("This call did not run on this branch."),
            Self::Streaming { .. } | Self::Queued | Self::Running | Self::Done | Self::Failed => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreviewMark {
    Add,
    Remove,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PreviewRow {
    Line { mark: Option<PreviewMark>, text: String },
    Field { key: String, value: String },
    Note(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ApprovalPreview {
    pub head: Option<(String, String)>,
    pub rows: Vec<PreviewRow>,
    pub cap: Option<usize>,
}

impl ApprovalPreview {
    pub fn command(cmd: impl Into<String>) -> Self {
        Self {
            head: None,
            rows: cmd
                .into()
                .split('\n')
                .map(|line| PreviewRow::Line { mark: None, text: line.to_owned() })
                .collect(),
            cap: Some(24),
        }
    }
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
    /// The sandbox outcome an open row explains above its output.
    pub sandbox: Option<SandboxRow>,
    /// The kernel reran this call under a single-use sandbox grant.
    pub sandbox_allowed_once: bool,
    /// Structured request preview shown above the result when expanded (`memory_write` and MCP/plugins).
    pub request_preview: Option<ApprovalPreview>,
    pub plugin_page: Option<String>,
    /// Live streaming tail for a running `bash` step.
    pub live_tail: Option<Arc<str>>,
    /// Wall clock timestamp when this tool call started, in ms.
    pub started_ms: u64,
}

/// A sandbox outcome that needs no answer.
#[derive(Clone, Debug, PartialEq)]
pub enum SandboxRow {
    PolicyDenied { sentence: &'static str, path: Option<String>, protected: bool, policy_line: String },
    Failure { sentence: &'static str },
}

#[derive(Clone, Debug, PartialEq)]
pub struct ChangedFile {
    pub path: String,
    pub added: usize,
    pub removed: usize,
}

impl StreamTurn {
    /// Incoming team message metadata when this turn started from team mail.
    pub fn team_message(&self) -> Option<&TeamMessageMeta> {
        self.session_message.as_ref().and_then(|msg| msg.team.as_ref())
    }

    /// True when this turn uses the collapsible solo cross-session message row.
    pub fn is_session_message_row(&self) -> bool {
        self.session_message.as_ref().is_some_and(|msg| msg.team.is_none())
    }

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
        retryable: bool,
    },
    /// A sandbox denial that parks the run until the reader answers.
    SandboxDenial {
        call_node_id: i64,
        tool: String,
        path: Option<String>,
        protected: bool,
        /// Whether the grant may be offered. Without it the card still offers `Keep denied`.
        allow_elevation: bool,
        /// An answer is on its way to the kernel.
        busy: bool,
    },
    Approval {
        approval_id: String,
        who: String,
        scope_tags: Vec<String>,
        preview: ApprovalPreview,
        reason: Option<String>,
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
    /// The menu row shows its keycap, as the approval card's button does.
    pub keycap: bool,
    pub touch: bool,
}

/// Which rows of the stream the reader opened, and the motion of the stream. Kept in memory only.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TurnMenuMotion {
    pub(crate) turn: i64,
    pub(crate) surface: crate::workbench::SurfaceMotion,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StreamFold {
    /// Open step rows, by node id.
    pub steps: BTreeSet<i64>,
    /// Open work rows, by prompt node id and segment index in the turn.
    pub work: BTreeSet<(i64, usize)>,
    /// Default open state for work rows when the reader has not toggled them.
    pub default_work_open: bool,
    /// Active concurrent tail work row opened automatically while multiple tools run or stream.
    auto_open_work: Option<(i64, usize)>,
    /// Automatically keep the newest step open until the reader overrides it.
    pub follow_last_step: bool,
    /// Explicit per-work-row open overrides set by the reader.
    pub work_overrides: BTreeMap<(i64, usize), bool>,
    /// Explicit per-step open overrides set by the reader.
    pub step_overrides: BTreeMap<i64, bool>,
    /// Latest step id across the stream from the last rendered frame.
    latest_step_id: Option<i64>,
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
    pub frame_turn_menu: Option<TurnMenuMotion>,
    pub(crate) first_prompt: Option<(i64, f32)>,
    pub frame_read_only: bool,
    pub(crate) inspected_turn: Option<i64>,
    pub(crate) commands: BTreeMap<i64, CommandTail>,
    pub(crate) waiting_job: bool,
    /// Last rendered content-space Y of plan rows and ask cards for jump-to scrolling.
    pub plan_row_tops: BTreeMap<i64, f32>,
    pub ask_card_bounds: BTreeMap<i64, (f32, f32)>,
    /// Last rendered content-space bounds of approval cards, keyed by call node.
    pub approval_card_bounds: BTreeMap<i64, (f32, f32)>,
    /// The step a live work row names, and when that name last changed.
    current: BTreeMap<(i64, usize), (String, String, u64)>,
    /// Whether the Deck draft is currently non-empty (controls `Deny and steer`).
    pub has_draft: bool,
    /// The approval whose `Deny and steer` has the keyboard focus, as `call_node_id:fingerprint`.
    pub deny_and_steer_focus: Option<String>,
    /// Expanded `N more lines` approval or step request previews, keyed by approval or step id.
    pub expanded_previews: BTreeSet<String>,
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
    pub(crate) coarse_pointer: bool,
    pub(crate) prompt_menu: bool,
    /// The piece at the top edge of the viewport last frame and its content offset. Content
    /// above it that changes height moves the scroll offset by the same amount.
    anchor: Option<(PieceKey, f32)>,
    piece_tops: Vec<(PieceKey, f32)>,
    turn_layouts: Rc<BTreeMap<i64, TurnLayoutEntry>>,
    /// Incremental paragraph wrap cache for expanded reasoning steps (sentinel `0` for live).
    pub(crate) thought_wraps: HashMap<i64, ThoughtWrapCache>,
    /// Inner scroll state for expanded reasoning steps.
    pub(crate) thought_scrolls: HashMap<i64, ThoughtScroll>,
    /// Live output tail state machine for running/holding `bash` steps.
    pub(crate) live_tool_tails: BTreeMap<i64, LiveToolTail>,
    /// Effective wall clock in ms for the current frame (for `bash` 400 ms tail threshold).
    pub(crate) wall_ms: u64,
    /// Steps seen while their turn was live, so `Exposed` animates only on live-to-done transitions.
    live_seen_steps: BTreeSet<i64>,
    /// `Exposed` steps whose one-time entrance reveal has already started.
    exposed_started: BTreeSet<i64>,
    /// Frame generation counter for pruning orphaned `live_tool_tails` entries.
    frame_gen: u64,
}

#[derive(Clone, Debug, PartialEq)]
struct TurnLayoutEntry {
    turn: StreamTurn,
    key: TurnLayoutKey,
    height: f32,
    first_card_off: Option<f32>,
    piece_offs: Vec<(i64, f32)>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct TurnLayoutKey {
    width: u32,
    revision: u64,
    flags: (bool, bool, bool, bool),
    expanded: u64,
}

impl Default for StreamFold {
    fn default() -> Self {
        Self {
            steps: BTreeSet::new(),
            work: BTreeSet::new(),
            default_work_open: false,
            auto_open_work: None,
            follow_last_step: false,
            work_overrides: BTreeMap::new(),
            step_overrides: BTreeMap::new(),
            latest_step_id: None,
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
            first_prompt: None,
            frame_read_only: false,
            inspected_turn: None,
            commands: BTreeMap::new(),
            waiting_job: false,
            plan_row_tops: BTreeMap::new(),
            ask_card_bounds: BTreeMap::new(),
            approval_card_bounds: BTreeMap::new(),
            current: BTreeMap::new(),
            has_draft: false,
            deny_and_steer_focus: None,
            expanded_previews: BTreeSet::new(),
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
            coarse_pointer: false,
            prompt_menu: false,
            anchor: None,
            piece_tops: Vec::new(),
            turn_layouts: Rc::default(),
            thought_wraps: HashMap::new(),
            thought_scrolls: HashMap::new(),
            live_tool_tails: BTreeMap::new(),
            wall_ms: 0,
            live_seen_steps: BTreeSet::new(),
            exposed_started: BTreeSet::new(),
            frame_gen: 0,
        }
    }
}

/// Delay before a running `bash` step expands its live output tail.
pub const LIVE_TOOL_OPEN_DELAY_MS: u64 = 400;
/// Minimum time a live `bash` output tail stays open once shown.
pub const LIVE_TOOL_MIN_HOLD_MS: u64 = 600;
/// Time an inner thought scrollbar stays visible after the last wheel scroll.
const THOUGHT_SCROLLBAR_HOLD_MS: u64 = 600;
/// Fade out duration for the inner thought scrollbar.
const THOUGHT_SCROLLBAR_FADE_MS: u64 = 200;

pub(crate) fn sample_hash(bytes: &[u8]) -> u64 {
    let mut h = DefaultHasher::new();
    bytes.len().hash(&mut h);
    if bytes.len() <= 192 {
        bytes.hash(&mut h);
    } else {
        bytes[..64].hash(&mut h);
        let mid = bytes.len() / 2;
        bytes[mid - 32..mid + 32].hash(&mut h);
        bytes[bytes.len() - 64..].hash(&mut h);
    }
    h.finish()
}

fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut h = DefaultHasher::new();
    bytes.hash(&mut h);
    h.finish()
}

/// Append-only incremental paragraph wrap cache storing byte ranges into the source text.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct ThoughtWrapCache {
    width_bits: u32,
    font_size_bits: u32,
    measurer_rev: u64,
    committed_bytes: usize,
    committed_lines: usize,
    total_bytes: usize,
    committed_hash: u64,
    tail_hash: u64,
    pub(crate) lines: Vec<Range<usize>>,
    pub(crate) breaks: Vec<SpanBreak>,
    pub(crate) widths: Vec<f32>,
}

/// Supplies a pre-measured line width to `SceneBuilder::selectable_text` without re-invoking
/// the host text measurer on steady or scrolling frames.
pub(crate) struct FixedWidthMeasurer(pub(crate) f32);

impl TextMeasurer for FixedWidthMeasurer {
    fn measure_width(&self, _text: &str, _size_px: f32, _mono: bool, _weight: FontWeight) -> f32 {
        self.0
    }
}

impl ThoughtWrapCache {
    pub(crate) fn update(
        &mut self,
        text: &str,
        max_w: f32,
        tm: vf_gpui::text::TypeMetrics,
        measurer: &dyn TextMeasurer,
    ) {
        let w_bits = max_w.to_bits();
        let fs_bits = tm.size.to_bits();
        let m_rev = measurer.measurement_revision();
        let same_metrics = self.width_bits == w_bits
            && self.font_size_bits == fs_bits
            && self.measurer_rev == m_rev;
        let bytes = text.as_bytes();
        let prefix_matches = same_metrics
            && self.committed_bytes <= bytes.len()
            && text.is_char_boundary(self.committed_bytes)
            && sample_hash(&bytes[..self.committed_bytes]) == self.committed_hash;

        if prefix_matches
            && self.total_bytes == bytes.len()
            && hash_bytes(&bytes[self.committed_bytes..]) == self.tail_hash
        {
            return;
        }

        let base_offset = if prefix_matches && bytes.len() >= self.total_bytes {
            self.lines.truncate(self.committed_lines);
            self.breaks.truncate(self.committed_lines);
            self.widths.truncate(self.committed_lines);
            self.committed_bytes
        } else {
            self.lines.clear();
            self.breaks.clear();
            self.widths.clear();
            self.width_bits = w_bits;
            self.font_size_bits = fs_bits;
            self.measurer_rev = m_rev;
            self.committed_bytes = 0;
            self.committed_lines = 0;
            0
        };

        let tail = &text[base_offset..];
        let tail_ptr = tail.as_ptr() as usize;
        for (line_str, after_str) in
            wrap_text_lines_with_breaks(measurer, tail, max_w, tm.size, false, FontWeight::Regular)
        {
            let rel_start = line_str.as_ptr() as usize - tail_ptr;
            let abs_start = base_offset + rel_start;
            let abs_end = abs_start + line_str.len();
            self.lines.push(abs_start..abs_end);
            self.breaks.push(SpanBreak::from_whitespace(after_str));
            let line_w = if line_str.is_empty() {
                0.0
            } else {
                measurer.measure_width(line_str, tm.size, false, FontWeight::Regular)
            };
            self.widths.push(line_w);
        }

        if let Some(rel_nl) = tail.rfind('\n') {
            let new_committed = base_offset + rel_nl + 1;
            let new_lines = self.lines.iter().take_while(|r| r.start < new_committed).count();
            self.committed_bytes = new_committed;
            self.committed_lines = new_lines;
        }
        self.total_bytes = bytes.len();
        self.committed_hash = sample_hash(&bytes[..self.committed_bytes]);
        self.tail_hash = hash_bytes(&bytes[self.committed_bytes..]);
    }
}

/// Inner scroll state of an expanded reasoning viewport.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ThoughtScroll {
    pub offset_px: f32,
    pub stick_bottom: bool,
    pub max_scroll: f32,
    pub last_scroll_ms: Option<u64>,
}

impl ThoughtScroll {
    fn at_bottom(max_scroll: f32) -> Self {
        Self {
            offset_px: max_scroll,
            stick_bottom: true,
            max_scroll,
            last_scroll_ms: None,
        }
    }

    fn at_top(max_scroll: f32) -> Self {
        Self {
            offset_px: 0.0,
            stick_bottom: false,
            max_scroll,
            last_scroll_ms: None,
        }
    }

    fn scrollbar_alpha(&self, now_ms: u64, reduced_motion: bool) -> f32 {
        let Some(at) = self.last_scroll_ms else {
            return 0.0;
        };
        let elapsed = now_ms.saturating_sub(at);
        if elapsed < THOUGHT_SCROLLBAR_HOLD_MS {
            1.0
        } else if reduced_motion {
            0.0
        } else {
            let fade = elapsed - THOUGHT_SCROLLBAR_HOLD_MS;
            (1.0 - fade as f32 / THOUGHT_SCROLLBAR_FADE_MS as f32).clamp(0.0, 1.0)
        }
    }
}

/// State machine for a foreground `bash` step's live output tail.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct LiveToolTail {
    pub first_seen_now_ms: u64,
    pub opened_at_ms: Option<u64>,
    pub hold_until_ms: Option<u64>,
    pub text: Arc<str>,
    pub open: bool,
    pub pending_open: bool,
    pub next_deadline_ms: Option<u64>,
    pub last_seen_gen: u64,
}

#[derive(Clone, Debug, Default, PartialEq)]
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
    pub(crate) fn scroll_bounds(&self) -> (f32, f32) {
        (self.scroll_max - self.offset_from_bottom, self.scroll_max)
    }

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
    LiveTail(i64),
    Exposed(i64),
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

/// The shortest time a live work row keeps one step name.
const CURRENT_STEP_HOLD_MS: u64 = 200;

/// A run of steps shown as one row.
#[derive(Clone, Debug, PartialEq)]
pub struct WorkSegment {
    /// Index of the segment in its turn. Any prose or non-step block starts a new one.
    pub ordinal: usize,
    /// Step block indices in the order the run produced them.
    pub items: Vec<usize>,
    pub steps: usize,
    pub added: usize,
    pub removed: usize,
    pub failed: usize,
    pub active_tools: usize,
    pub first_changed_path: Option<String>,
    /// The step a live run works on: a tool and its argument, or `Thinking`.
    pub current: Option<(String, String)>,
}

/// One visible part of a turn.
#[derive(Clone, Debug, PartialEq)]
pub enum TurnPiece {
    /// A block drawn as it is: body text, an approval, an error card or a team message.
    Block(usize),
    /// A segment with one step: that step's own row.
    Step { ordinal: usize, idx: usize },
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
        TurnBlock::Images(_) | TurnBlock::Card(
            StreamCard::Approval { .. }
                | StreamCard::SandboxDenial { .. }
                | StreamCard::ErrorRecovery { .. }
                | StreamCard::PlanCard(_)
                | StreamCard::AskCard(_)
        )
    )
}

/// Splits a turn into what the stream shows: segments of consecutive steps, body text,
/// and the cards that never fold. Any non-empty prose block ends the current step run.
pub fn layout_turn(turn: &StreamTurn) -> Vec<TurnPiece> {
    let blocks = &turn.blocks;
    let has_error = blocks.iter().any(|b| matches!(b, TurnBlock::Card(StreamCard::ErrorRecovery { .. })));
    // A turn waiting for approval has not ended, even when no run streams.
    let active = turn.is_live || turn.is_approval;
    let exposed = (turn.allow_exposed && !active && !has_error)
        .then(|| blocks.iter().rposition(|b| !is_pinned(b)))
        .flatten()
        .filter(|&i| is_step(&blocks[i]));

    let mut pieces = Vec::new();
    let mut ordinal = 0;
    let mut items: Vec<usize> = Vec::new();
    let mut pinned: Vec<usize> = Vec::new();
    let mut open = false;
    let mut close = |pieces: &mut Vec<TurnPiece>, items: &mut Vec<usize>, pinned: &mut Vec<usize>, open: &mut bool| {
        if !*open {
            return;
        }
        *open = false;
        let ord = ordinal;
        ordinal += 1;
        match items.len() {
            0 => {}
            1 => pieces.push(TurnPiece::Step { ordinal: ord, idx: items[0] }),
            _ => pieces.push(TurnPiece::Work(segment_stats(turn, ord, items))),
        }
        items.clear();
        pieces.extend(pinned.drain(..).map(TurnPiece::Block));
    };
    for (i, block) in blocks.iter().enumerate() {
        if Some(i) == exposed {
            close(&mut pieces, &mut items, &mut pinned, &mut open);
            pieces.push(TurnPiece::Exposed(i));
        } else if matches!(block, TurnBlock::Tool(step) if step.tool == "job_wait") {
            close(&mut pieces, &mut items, &mut pinned, &mut open);
            pieces.push(TurnPiece::Block(i));
        } else if is_step(block) {
            open = true;
            items.push(i);
        } else if is_pinned(block) && open {
            pinned.push(i);
        } else {
            close(&mut pieces, &mut items, &mut pinned, &mut open);
            pieces.push(TurnPiece::Block(i));
        }
    }
    close(&mut pieces, &mut items, &mut pinned, &mut open);
    pieces
}

fn segment_stats(turn: &StreamTurn, ordinal: usize, items: &[usize]) -> WorkSegment {
    let blocks = &turn.blocks;
    let (mut added, mut removed, mut failed, mut active_tools) = (0, 0, 0, 0);
    let mut first_changed_path = None;
    for &i in items {
        if let TurnBlock::Tool(step) = &blocks[i] {
            if step.status == ToolStatus::Failed {
                failed += 1;
            }
            if matches!(step.status, ToolStatus::Streaming { .. } | ToolStatus::Queued | ToolStatus::Running) {
                active_tools += 1;
            }
            if let Some(change) = &step.changed {
                added += change.added;
                removed += change.removed;
                first_changed_path.get_or_insert_with(|| change.path.clone());
            }
        }
    }
    let current = if turn.is_live && tail_is_last(turn, items) {
        match items.last().map(|&i| &blocks[i]) {
            Some(TurnBlock::Thought { live: true, .. }) => Some(("Thinking".to_owned(), String::new())),
            Some(TurnBlock::Tool(step))
                if matches!(step.status, ToolStatus::Running | ToolStatus::Streaming { .. } | ToolStatus::Queued) =>
            {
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
        steps: items.len(),
        added,
        removed,
        failed,
        active_tools,
        first_changed_path,
        current,
    }
}

/// Whether the segment ends the turn, apart from cards that never fold.
fn tail_is_last(turn: &StreamTurn, items: &[usize]) -> bool {
    items.last().is_some_and(|&last| turn.blocks[last + 1..].iter().all(is_pinned))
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
    turns: &[StreamTurn],
    hovered_turn: Option<i64>,
    turn_menu: Option<TurnMenuMotion>,
    fold: &mut StreamFold,
    turn_tops: &mut Vec<(i64, f32)>,
    now_ms: u64,
    narrow: bool,
    bottom_pad: f32,
    anchoring: bool,
    read_only: bool,
    keys: Keycaps,
    collect_selection: bool,
    selected_turns: Option<(i64, i64)>,
) -> StreamLayout {
    turn_tops.clear();
    fold.newest_turn = turns.last().map(|t| t.node_id);
    fold.latest_step_id = StreamFold::latest_step_id(turns);
    fold.auto_open_work = turns.last().filter(|t| t.is_live).and_then(|turn| {
        match layout_turn(turn).last() {
            Some(TurnPiece::Work(seg)) if seg.active_tools >= 2 => Some((turn.node_id, seg.ordinal)),
            _ => None,
        }
    });
    fold.deferred_split_menu = None;
    let row_h = crate::tokens::pointer_size(28.0, fold.coarse_pointer);
    fold.approval_collapse.begin_frame();
    fold.pause_collapse.set_reduced_motion(fold.reduced_motion);
    fold.pause_collapse.begin_frame();
    let (axis_x, axis_w) = single_axis_bounds(stage.x, stage.w, narrow);
    let overscan = 240.0;
    let prose_w = axis_w.min(PROSE_MAX_W);
    let revision = measurer.measurement_revision();
    let mut expanded = DefaultHasher::new();
    fold.expanded_previews.hash(&mut expanded);
    let expanded = expanded.finish();
    scene.push_clip(stage);
    if collect_selection {
        scene.begin_selectable_text();
    }

    let mut y = stage.y + 16.0 - scroll_y;
    let mut start_y = y;
    let mut scroll_delta = 0.0_f32;
    let anchor = if anchoring { fold.anchor } else { None };
    fold.piece_tops.clear();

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
    fold.approval_card_bounds.clear();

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
        let top = turn_top - start_y;
        let first_piece = fold.piece_tops.len();
        turn_tops.push((turn.node_id, top));
        let node_offset = if turn.wake.is_some() || turn.is_session_message_row() {
            crate::tokens::pointer_size(28.0, fold.coarse_pointer) * 0.5
        } else if turn.hide_prompt { 16.0 } else { 22.0 };
        let spine = |top, bottom, first_card_top| TurnSpineInfo {
            t_idx, top, bottom, node_cy: top + node_offset, first_card_top,
            is_fork: turn.is_fork, is_live: turn.is_live, is_error: turn.is_error, is_approval: turn.is_approval,
        };
        let layout_key = (!turn.is_live
            && hovered_turn != Some(turn.node_id)
            && !turn_menu.is_some_and(|menu| menu.turn == turn.node_id)
            && !fold.relay_in.contains_key(&turn.node_id)
            && !(fold.newest_turn == Some(turn.node_id) && fold.receipt_in.is_some())
            && !fold.anims.keys().any(|anim| match *anim {
                FoldKey::Work(id, _) => id == turn.node_id,
                FoldKey::Step(id) | FoldKey::LiveTail(id) | FoldKey::Exposed(id) => {
                    (turn.is_session_message_row() && id == turn.node_id)
                        || turn.blocks.iter().any(|b| step_id(b) == Some(id))
                }
                _ => false,
            })
            && !(turn.is_session_message_row() && fold.is_step_open(turn.node_id, fold.latest_step_id))
            && !turn.blocks.iter().any(|b| match b {
                TurnBlock::Thought { node_id, .. } => fold.is_step_open(*node_id, fold.latest_step_id),
                TurnBlock::Tool(step) => fold.live_tool_tails.contains_key(&step.node_id),
                _ => false,
            })
            && !turn.cards().any(|card| !matches!(card, StreamCard::Diff { .. } | StreamCard::ErrorRecovery { .. } | StreamCard::Command { job: None, running: false, .. })))
            .then(|| {
                let mut rows = DefaultHasher::new();
                expanded.hash(&mut rows);
                fold.default_work_open.hash(&mut rows);
                fold.follow_last_step.hash(&mut rows);
                for key in fold.work.range((turn.node_id, 0)..=(turn.node_id, usize::MAX)) {
                    key.hash(&mut rows);
                }
                for (key, open) in fold.work_overrides.range((turn.node_id, 0)..=(turn.node_id, usize::MAX)) {
                    key.hash(&mut rows);
                    open.hash(&mut rows);
                }
                for id in turn.blocks.iter().filter_map(step_id) {
                    fold.is_step_open(id, fold.latest_step_id).hash(&mut rows);
                }
                TurnLayoutKey { width: axis_w.to_bits(), revision, flags: (narrow, read_only, fold.coarse_pointer, fold.prompt_menu), expanded: rows.finish() }
            });
        let cached = layout_key.and_then(|key| fold.turn_layouts.get(&turn.node_id)
            .filter(|entry| entry.key == key && entry.turn == *turn));
        let was_cached = cached.is_some();
        let outside = cached.is_some_and(|entry| y + entry.height < stage.y - overscan || y > stage.bottom() + overscan)
            && !anchor.is_some_and(|(piece, _)| piece.0 == turn.node_id);
        let keep_selection = selected_turns.is_some_and(|(lo, hi)| (lo..=hi).contains(&turn.node_id));
        if let Some(entry) = cached.filter(|_| outside && !keep_selection) {
            fold.piece_tops.extend(entry.piece_offs.iter().map(|&(piece, offset)| ((turn.node_id, piece), top + offset)));
            let bottom = y + entry.height;
            spine_infos.push(spine(y, bottom, entry.first_card_off.map(|off| y + off)));
            for b in &turn.blocks {
                if let TurnBlock::Prose(text) = b {
                    crate::prose::keep_stream_layout(text, prose_w, revision);
                }
            }
            y = bottom + crate::layout_row::TURN_GAP_Y;
            continue;
        }

        // Scene rollback keeps the captured text spans for a range that crosses the window.
        let selection_only = outside.then(|| scene.checkpoint());
        scene.set_selectable_owner(turn.node_id, 0);
        // 1. Prompt block. Hidden for `Implement` turns where the Plan row stands in as proxy.
        let prompt_bottom = if turn.hide_prompt {
            turn_top
        } else {
            let arrival = fold.first_prompt.filter(|(id, _)| *id == turn.node_id)
                .map_or(1.0, |(_, alpha)| alpha);
            let relay = fold.relay_alpha(turn.node_id, now_ms).min(arrival);
            if relay < 0.999 {
                scene.push_layer(relay, 1.0, (axis_x, turn_top), (0.0, 0.0));
            }
            let pb = if let Some(wake) = &turn.wake {
                render_wake_row(scene, pal, measurer, turn.node_id, wake, axis_x, turn_top,
                    axis_w, hovered_turn == Some(turn.node_id), fold.coarse_pointer,
                    fold.prompt_menu, read_only)
            } else if let Some(tm) = turn.team_message() {
                render_team_message_block(
                    scene, pal, measurer, turn, tm, axis_x, turn_top, axis_w,
                    narrow, fold,
                )
            } else if let Some(msg) = &turn.session_message {
                render_session_message_row(
                    scene, pal, measurer, turn, msg, axis_x, turn_top, axis_w,
                    hovered_turn == Some(turn.node_id), fold, stage, now_ms, read_only,
                )
            } else { render_prompt_block(
                scene,
                pal,
                measurer,
                turn,
                axis_x,
                turn_top,
                axis_w,
                hovered_turn == Some(turn.node_id),
                turn_menu.filter(|menu| menu.turn == turn.node_id),
                narrow,
                fold.coarse_pointer,
                fold.prompt_menu,
                fold.copy_check(turn.node_id, now_ms),
                read_only,
                fold.inspected_turn == Some(turn.node_id),
            ) };
            if relay < 0.999 {
                scene.pop_layer();
            }
            pb
        };
        y = prompt_bottom;

        if turn.is_live {
            for b in &turn.blocks {
                if let Some(id) = step_id(b) && id > 0 {
                    fold.live_seen_steps.insert(id);
                }
            }
        }
        // 2. Reply pieces in the order the run produced them. Steps fold into work rows.
        let mut first_card_top: Option<f32> = None;
        let last_prose = turn.blocks.iter().rposition(|b| matches!(b, TurnBlock::Prose(_)));
        let mut prev = (!turn.hide_prompt).then_some(PieceKind::Prompt);
        let mut gap = |next: PieceKind| -> f32 {
            let g = piece_gap(prev, next);
            prev = Some(next);
            g
        };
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
                            y = render_reply(scene, pal, measurer, (turn.node_id, bi), text, axis_x, y, prose_w, caret);
                        }
                        TurnBlock::LiveStage { label, elapsed_ms } => {
                            y = render_live_stage_row(scene, pal, measurer, label, *elapsed_ms,
                                StepRow::new(axis_x, y, axis_w, row_h),
                                if fold.reduced_motion { 0 } else { now_ms });
                        }
                        TurnBlock::Images(images) => y = render_tool_images(
                            scene, pal, measurer, images, Rect::new(axis_x, y, prose_w, 0.0), narrow,
                        ),
                        TurnBlock::Card(card) => {
                            scene.set_selectable_owner(turn.node_id, (bi + 1) as u32);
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
                                StreamCard::Approval { approval_id, .. } => {
                                    if let Some(cid) = approval_id.split(':').next().and_then(|id| id.parse().ok()) {
                                        fold.approval_card_bounds.insert(cid, (card_start_y - start_y, y - start_y));
                                    }
                                }
                                StreamCard::SandboxDenial { call_node_id, .. } => {
                                    fold.approval_card_bounds.insert(*call_node_id, (card_start_y - start_y, y - start_y));
                                }
                                _ => {}
                            }
                        }
                        TurnBlock::TeamSend { call_node_id, to_label, to_peek_uid, body, failed_reason, .. } => {
                            y = render_team_send_block(
                                scene, pal, measurer, turn.node_id, bi, *call_node_id,
                                to_label, to_peek_uid.as_deref(), body, failed_reason.as_deref(),
                                axis_x, y, prose_w, fold,
                            );
                        }
                        TurnBlock::Thought { .. } | TurnBlock::Tool(_) | TurnBlock::Summary { .. } => {
                            y = render_step(scene, pal, measurer, turn, bi, axis_x, y, axis_w, fold, now_ms);
                        }
                    }
                }
                TurnPiece::Step { idx, .. } => {
                    y += gap(PieceKind::Row);
                    y = render_step(scene, pal, measurer, turn, idx, axis_x, y, axis_w, fold, now_ms);
                }
                TurnPiece::Work(seg) => {
                    y += gap(PieceKind::Row);
                    let key = (turn.node_id, seg.ordinal);
                    let opened = fold.is_work_open(key);
                    let current = fold.hold_current(key, seg.current.clone(), now_ms);
                    y = render_work_row(scene, pal, measurer, &seg, current.as_ref(), turn.node_id, axis_x, y, axis_w, opened, row_h);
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
                    } else if let Some(TurnBlock::Tool(step)) = seg.items.iter().rev().find_map(|&bi| {
                        matches!(&turn.blocks[bi], TurnBlock::Tool(_)).then_some(&turn.blocks[bi])
                    }) {
                        y = render_live_tool_tail(scene, pal, measurer, turn, step, axis_x, y, axis_w, fold, now_ms, stage);
                    }
                }
                TurnPiece::Exposed(bi) => match exposed_card(&turn.blocks[bi]) {
                    Some(card) => {
                        scene.set_selectable_owner(turn.node_id, (bi + 1) as u32);
                        y += gap(PieceKind::Card);
                        let id = step_id(&turn.blocks[bi]).unwrap_or(0);
                        if id != 0 && fold.live_seen_steps.contains(&id) && fold.exposed_started.insert(id) {
                            fold.start_fold(FoldKey::Exposed(id), true, now_ms);
                        }
                        let shown = if id != 0 { fold.revealed(FoldKey::Exposed(id), true, now_ms) } else { 1.0 };
                        let top = y;
                        let (bottom, settle) = reveal_body(scene, stage, top, shown, true, |scene| {
                            render_stream_card(scene, pal, measurer, &card, turn.node_id, axis_x, top, axis_w, fold, now_ms, narrow, keys)
                        });
                        y = bottom;
                        if settle && id != 0 {
                            fold.settle(FoldKey::Exposed(id));
                        }
                    }
                    None => {
                        y += gap(PieceKind::Row);
                        y = render_step(scene, pal, measurer, turn, bi, axis_x, y, axis_w, fold, now_ms);
                    }
                },
            }
        }

        if !turn.is_live
            && let Some(receipt) = turn.receipt.as_ref()
        {
            let alpha = fold.receipt_alpha(turn.node_id, now_ms);
            y = render_receipt(scene, pal, measurer, receipt, turn.node_id, axis_x, y + RECEIPT_GAP, axis_w, narrow, fold.coarse_pointer, alpha);
        }

        if let Some(checkpoint) = selection_only {
            scene.rollback(checkpoint);
        }
        spine_infos.push(spine(turn_top, y, first_card_top));
        if let Some(key) = layout_key.filter(|_| !was_cached) {
            let top = turn_top - start_y;
            let entry = TurnLayoutEntry {
                turn: turn.clone(), key, height: y - turn_top, first_card_off: first_card_top.map(|card| card - turn_top),
                piece_offs: fold.piece_tops.iter().skip(first_piece).map(|&((_, piece), y)| (piece, y - top)).collect(),
            };
            Rc::make_mut(&mut fold.turn_layouts).insert(turn.node_id, entry);
        }

        y += crate::layout_row::TURN_GAP_Y;
    }

    // Draw the continuous causal spine, turn nodes and end marks. The spine stops
    // `SPINE_MARK_GAP` short of the visible edge of each node and end mark.
    let spine_x = axis_x - if narrow { SPINE_AXIS_GAP } else { SPINE_OFFSET_X };
    let node_cx = spine_x + SPINE_W * 0.5;
    let spine_view = stage.y - 24.0..=stage.bottom() + 24.0;
    let node_r = |fork: bool| if fork { FORK_NODE_R } else { TURN_NODE_R };
    for (idx, info) in spine_infos.iter().enumerate().filter(|_| !read_only) {
        let next_node = spine_infos.get(idx + 1);
        let spine_start = info.node_cy + node_r(info.is_fork) + SPINE_MARK_GAP;
        let card_y = info.first_card_top.unwrap_or(info.top + 52.0);
        let spine_end = if info.is_error {
            card_y + ERROR_MARK_CY - ERROR_MARK * 0.5 + ERROR_MARK_INSET - SPINE_MARK_GAP
        } else if info.is_approval {
            card_y + APPROVAL_MARK_CY - APPROVAL_MARK_R - SPINE_MARK_GAP
        } else if info.is_live {
            info.bottom - LIVE_MARK_LIFT - LIVE_MARK_R - ICON_STROKE * 0.5 - SPINE_MARK_GAP
        } else if let Some(next) = next_node {
            next.node_cy - node_r(next.is_fork) - SPINE_MARK_GAP
        } else {
            info.bottom - SPINE_MARK_GAP
        };
        let spine_h = (spine_end - spine_start).max(0.0);
        if spine_h > 0.0 && spine_start <= *spine_view.end() && spine_end >= *spine_view.start() {
            let spine_col = if info.is_live && !info.is_approval && !info.is_error {
                pal.activity
            } else {
                pal.line2
            };
            scene.fill_rect(
                Rect::new(spine_x, spine_start, SPINE_W, spine_h),
                spine_col,
                crate::tokens::capsule_radius(2.0),
            );
        }

        // Turn node (circle or rotated 45deg fork diamond)
        let node_cy = info.node_cy;
        let node_visible = spine_view.contains(&node_cy);
        if node_visible && info.is_fork {
            let r = FORK_NODE_R;
            let d = PathData::new()
                .move_to(node_cx, node_cy - r)
                .line_to(node_cx + r, node_cy)
                .line_to(node_cx, node_cy + r)
                .line_to(node_cx - r, node_cy)
                .close();
            scene.path(&d, pal.fg1, None);
        } else if node_visible {
            scene.fill_rect(Rect::new(node_cx - 6.0, node_cy - 6.0, 12.0, 12.0), pal.bg1, R_CHIP);
            let d = TURN_NODE_R * 2.0;
            scene.fill_rect(Rect::new(node_cx - TURN_NODE_R, node_cy - TURN_NODE_R, d, d), pal.fg1, crate::tokens::capsule_radius(d));

        }

        // End mark (priority: error > approval > live spinner)
        let ey = if info.is_error { card_y + ERROR_MARK_CY } else if info.is_approval { card_y + APPROVAL_MARK_CY } else { info.bottom - LIVE_MARK_LIFT };
        if !spine_view.contains(&ey) { continue; }
        if info.is_error {
            scene.fill_rect(Rect::new(node_cx - 8.0, ey - 8.0, 16.0, 16.0), pal.bg1, crate::tokens::R_DECK_BTN);
            let half = ERROR_MARK * 0.5;
            scene.icon(IconId::X, Rect::new(node_cx - half, ey - half, ERROR_MARK, ERROR_MARK), pal.red, ICON_STROKE);
        } else if info.is_approval {
            scene.fill_rect(Rect::new(node_cx - 6.0, ey - 6.0, 12.0, 12.0), pal.bg1, R_CHIP);
            let d = APPROVAL_MARK_R * 2.0;
            scene.fill_rect(Rect::new(node_cx - APPROVAL_MARK_R, ey - APPROVAL_MARK_R, d, d), pal.amber_dot, crate::tokens::capsule_radius(d));
        } else if info.is_live && !fold.waiting_job {
            scene.fill_rect(Rect::new(node_cx - 8.0, ey - 8.0, 16.0, 16.0), pal.bg1, crate::tokens::R_DECK_BTN);
            let phase = ((now_ms as f32 / 900.0) * 360.0) % 360.0;
            scene.spinner(node_cx, ey, LIVE_MARK_R, pal.activity, phase);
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
    if !read_only
        && let Some((t_idx, _, push_up)) = sticky_candidate
        && let Some(turn) = turns.get(t_idx)
        && !turn.hide_prompt
        && turn.wake.is_none()
        && !matches!(turn.blocks.first(), Some(TurnBlock::Summary { .. }))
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
                    x += measurer.measure_width(plain, prompt_tm.size, false, FontWeight::Medium);
                }
                let pw = measurer.measure_width(tok, mono_tm.size, true, FontWeight::Regular) + 8.0;
                let pill_r = Rect::new(x, y + 1.0, pw, 20.0);
                scene.fill_rect(pill_r, pal.sel, R_CHIP - 2.0);
                label_in(scene, pill_r, tok, pal.fg1, mono_tm, FontWeight::Regular, TextAlign::Center);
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
/// Draws attachment thumbnails laid out by `thumb_layout` from `(x, y)`. An image opens the viewer
/// at `{owner}:{index}`, and another file shows its extension.
#[allow(clippy::too_many_arguments)]
pub(crate) fn render_attachment_thumbs(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    attachments: &[StreamAttachment],
    thumbs: &[Rect],
    x: f32,
    y: f32,
    owner: &str,
) {
    for (idx, (att, tr)) in attachments.iter().zip(thumbs).enumerate() {
        let r = Rect::new(x + tr.x, y + tr.y, tr.w, tr.h);
        if att.is_image() {
            let id_payload = format!("{owner}:{idx}");
            let tip = crate::lightbox::tooltip_caption(measurer, &att.viewer_item());
            crate::ui::media::thumb(scene, pal, r, &att.content_hash,
                Some(ButtonHit::new("viewer:open", id_payload).tip(&tip, None)));
        } else {
            scene.fill_rect(r, pal.well, R_CHIP);
            let icon = 16.0;
            scene.icon(IconId::File, Rect::new(r.x + (r.w - icon) * 0.5, r.y + (r.h - icon) * 0.5 - 6.0, icon, icon), pal.fg2, ICON_STROKE);
            let ext = att
                .name
                .rsplit_once('.')
                .map(|(_, e)| e.to_ascii_lowercase())
                .or_else(|| att.mime.split_once('/').map(|(_, sub)| sub.to_owned()))
                .unwrap_or_default();
            let tm = TypeRole::mono_meta();
            let ew = measurer.measure_width(&ext, tm.size, true, FontWeight::Regular);
            if ew < r.w - 4.0 {
                scene.text(r.x + (r.w - ew) * 0.5, r.y + r.h * 0.5 + 4.0, &ext, pal.fg2, tm.size, tm.line_height, true, FontWeight::Regular, false, None);
            }
            crate::ui::hit_with_tooltip(scene, r, "turn:attachment", format!("{owner}:{idx}"), crate::lightbox::tooltip_caption(measurer, &att.viewer_item()), None);
        }
        scene.stroke_rect(r, pal.line, HAIRLINE, R_CHIP, false);
    }
}

/// Maximum lines shown before truncating a team message with an inline `+N lines` toggle.
const TEAM_MSG_MAX_LINES: usize = 6;
/// Gap between a team message header line and its bubble or body.
const TEAM_MSG_HEAD_GAP: f32 = 4.0;
/// Size of the directional or status icon in a team message header.
const TEAM_MSG_ICON: f32 = 12.0;

#[allow(clippy::too_many_arguments)]
fn render_team_message_block(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    turn: &StreamTurn,
    tm: &TeamMessageMeta,
    x: f32,
    y: f32,
    w: f32,
    narrow: bool,
    fold: &StreamFold,
) -> f32 {
    let meta_tm = TypeRole::Meta.metrics();
    let prompt_tm = TypeRole::Prompt.metrics();
    let head_h = meta_tm.line_height;
    let head_cy = y + head_h * 0.5;
    let icon = if tm.is_system { IconId::Warning } else { IconId::Reply };
    scene.icon(
        icon,
        Rect::new(x, head_cy - TEAM_MSG_ICON * 0.5, TEAM_MSG_ICON, TEAM_MSG_ICON),
        pal.fg3,
        ICON_STROKE,
    );
    let label_x = x + TEAM_MSG_ICON + 5.0;
    let label_max_w = (w - TEAM_MSG_ICON - 5.0).max(40.0);
    if tm.is_system {
        label_in(scene, Rect::new(label_x, y, label_max_w, head_h), "System", pal.fg3, meta_tm, FontWeight::Regular, TextAlign::Left);
    } else {
        let prefix = "From ";
        let prefix_w = measurer.measure_width(prefix, meta_tm.size, false, FontWeight::Regular);
        label_in(scene, Rect::new(label_x, y, prefix_w + 2.0, head_h), prefix, pal.fg3, meta_tm, FontWeight::Regular, TextAlign::Left);
        let name_x = label_x + prefix_w;
        let name_room = (label_max_w - prefix_w).max(24.0);
        let name = truncate_end(measurer, &tm.from_label, meta_tm.size, false, FontWeight::Medium, name_room);
        let name_w = measurer.measure_width(&name, meta_tm.size, false, FontWeight::Medium).min(name_room);
        let name_rect = Rect::new(name_x, y, name_w, head_h);
        label_in(scene, name_rect, &name, pal.fg2, meta_tm, FontWeight::Medium, TextAlign::Left);
        if let Some(uid) = &tm.peek_uid {
            let hit_h = crate::tokens::pointer_size(head_h, fold.coarse_pointer);
            let target = Rect::new(name_rect.x - 2.0, head_cy - hit_h * 0.5, name_rect.w + 4.0, hit_h);
            hit(scene, target, "team:peek", uid);
        }
    }

    let bubble_y = y + head_h + TEAM_MSG_HEAD_GAP;
    let insets = CardInsets::prompt(narrow);
    let text_max_w = (w - insets.left - insets.right).max(120.0);
    let all_lines: Vec<_> = wrap_text_lines_with_breaks(
        measurer,
        &tm.body,
        text_max_w,
        prompt_tm.size,
        false,
        FontWeight::Medium,
    )
    .collect();
    let expand_key = format!("team_in:{}", turn.node_id);
    let expanded = fold.expanded_previews.contains(&expand_key);
    let hidden = if expanded { 0 } else { all_lines.len().saturating_sub(TEAM_MSG_MAX_LINES) };
    let shown_count = if hidden > 0 { TEAM_MSG_MAX_LINES } else { all_lines.len().max(1) };
    let text_h = shown_count as f32 * prompt_tm.line_height;
    let more_h = if hidden > 0 { meta_tm.line_height + 4.0 } else { 0.0 };
    let thumbs = thumb_layout(&turn.attachments, text_max_w, narrow);
    let att_h = thumbs.iter().map(|r| r.bottom()).fold(0.0_f32, f32::max);
    let att_h = if att_h > 0.0 { att_h + 8.0 } else { 0.0 };
    let box_h = insets.top + text_h + more_h + att_h + insets.bottom;
    let card = Rect::new(x, bubble_y, w, box_h);

    fill_prompt_card(scene, card, pal);
    scene.push_hit(HitRegion {
        id: format!("turn:prompt:{}", turn.node_id),
        rect: card,
        cursor: CursorKind::Default,
        action: "turn:hover".to_owned(),
        payload: turn.node_id.to_string(),
    });

    let ty = card.y + insets.top;
    let start = scene.selectable_len();
    for (li, (line, after)) in all_lines.into_iter().take(shown_count).enumerate() {
        let line_start = scene.selectable_len();
        render_prompt_line_with_mentions(
            scene,
            pal,
            measurer,
            line,
            card.x + insets.left,
            ty + (li as f32) * prompt_tm.line_height,
        );
        scene.selectable_break(line_start, SpanBreak::from_whitespace(after));
    }
    scene.selectable_break(start, SpanBreak::Block);

    if hidden > 0 {
        let more_label = format!("+{hidden} lines");
        let more_w = measurer.measure_width(&more_label, meta_tm.size, false, FontWeight::Medium);
        let more_y = ty + text_h + 4.0;
        let more_r = Rect::new(card.x + insets.left, more_y, more_w, meta_tm.line_height);
        label_in(scene, more_r, &more_label, pal.link, meta_tm, FontWeight::Medium, TextAlign::Left);
        let hit_h = crate::tokens::pointer_size(meta_tm.line_height, fold.coarse_pointer);
        let target = Rect::new(more_r.x, more_r.center_y() - hit_h * 0.5, more_w.max(64.0), hit_h);
        hit(scene, target, "stream:expand_preview", expand_key);
    }

    render_attachment_thumbs(
        scene,
        pal,
        measurer,
        &turn.attachments,
        &thumbs,
        card.x + insets.left,
        ty + text_h + more_h + 8.0,
        &turn.node_id.to_string(),
    );

    card.bottom()
}

#[allow(clippy::too_many_arguments)]
fn render_team_send_block(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    turn_node: i64,
    block_idx: usize,
    call_node_id: i64,
    to_label: &str,
    to_peek_uid: Option<&str>,
    body: &str,
    failed_reason: Option<&str>,
    x: f32,
    y: f32,
    w: f32,
    fold: &StreamFold,
) -> f32 {
    let meta_tm = TypeRole::Meta.metrics();
    let prose_tm = TypeRole::Prose.metrics();
    let head_h = meta_tm.line_height;
    let head_cy = y + head_h * 0.5;
    scene.icon(
        IconId::External,
        Rect::new(x, head_cy - TEAM_MSG_ICON * 0.5, TEAM_MSG_ICON, TEAM_MSG_ICON),
        pal.fg3,
        ICON_STROKE,
    );
    let mut cx = x + TEAM_MSG_ICON + 5.0;
    let max_right = x + w;
    if !to_label.is_empty() {
        let prefix = "To ";
        let prefix_w = measurer.measure_width(prefix, meta_tm.size, false, FontWeight::Regular);
        label_in(scene, Rect::new(cx, y, prefix_w + 2.0, head_h), prefix, pal.fg3, meta_tm, FontWeight::Regular, TextAlign::Left);
        cx += prefix_w;
        let target_room = (max_right - cx).max(24.0);
        let shown_to = truncate_end(measurer, to_label, meta_tm.size, false, FontWeight::Medium, target_room);
        let shown_to_w = measurer.measure_width(&shown_to, meta_tm.size, false, FontWeight::Medium).min(target_room);
        let to_rect = Rect::new(cx, y, shown_to_w, head_h);
        label_in(scene, to_rect, &shown_to, pal.fg2, meta_tm, FontWeight::Medium, TextAlign::Left);
        if let Some(uid) = to_peek_uid {
            let hit_h = crate::tokens::pointer_size(head_h, fold.coarse_pointer);
            let target = Rect::new(to_rect.x - 2.0, head_cy - hit_h * 0.5, to_rect.w + 4.0, hit_h);
            hit(scene, target, "team:peek", uid);
        }
        cx += shown_to_w;
    }

    if let Some(reason) = failed_reason {
        cx += 8.0;
        if cx + TEAM_MSG_ICON + 4.0 < max_right {
            scene.icon(
                IconId::X,
                Rect::new(cx, head_cy - TEAM_MSG_ICON * 0.5, TEAM_MSG_ICON, TEAM_MSG_ICON),
                pal.red,
                ICON_STROKE,
            );
            cx += TEAM_MSG_ICON + 4.0;
            let err_room = (max_right - cx).max(0.0);
            if err_room > 16.0 {
                let err = truncate_end(measurer, reason, meta_tm.size, false, FontWeight::Regular, err_room);
                label_in(scene, Rect::new(cx, y, err_room, head_h), &err, pal.red, meta_tm, FontWeight::Regular, TextAlign::Left);
            }
        }
    }

    let mut cur_y = y + head_h + TEAM_MSG_HEAD_GAP;
    if !body.trim().is_empty() {
        let all_lines: Vec<_> = wrap_text_lines_with_breaks(
            measurer,
            body,
            w,
            prose_tm.size,
            false,
            FontWeight::Regular,
        )
        .collect();
        let expand_key = format!("team_out:{call_node_id}");
        let expanded = fold.expanded_previews.contains(&expand_key);
        let hidden = if expanded { 0 } else { all_lines.len().saturating_sub(TEAM_MSG_MAX_LINES) };
        let shown_count = if hidden > 0 { TEAM_MSG_MAX_LINES } else { all_lines.len() };
        let start = scene.selectable_len();
        scene.set_selectable_owner(turn_node, (block_idx + 1) as u32);
        for (li, (line, after)) in all_lines.into_iter().take(shown_count).enumerate() {
            let line_start = scene.selectable_len();
            scene.selectable_text(
                Rect::new(x, cur_y + li as f32 * prose_tm.line_height, 0.0, prose_tm.line_height),
                line,
                pal.fg1,
                measurer,
                prose_tm,
                FontWeight::Regular,
                false,
                Some(w),
            );
            scene.selectable_break(line_start, SpanBreak::from_whitespace(after));
        }
        scene.selectable_break(start, SpanBreak::Block);
        cur_y += shown_count as f32 * prose_tm.line_height;
        if hidden > 0 {
            let more_label = format!("+{hidden} lines");
            let more_w = measurer.measure_width(&more_label, meta_tm.size, false, FontWeight::Medium);
            cur_y += 4.0;
            let more_r = Rect::new(x, cur_y, more_w, meta_tm.line_height);
            label_in(scene, more_r, &more_label, pal.link, meta_tm, FontWeight::Medium, TextAlign::Left);
            let hit_h = crate::tokens::pointer_size(meta_tm.line_height, fold.coarse_pointer);
            let target = Rect::new(more_r.x, more_r.center_y() - hit_h * 0.5, more_w.max(64.0), hit_h);
            hit(scene, target, "stream:expand_preview", expand_key);
            cur_y += meta_tm.line_height;
        }
    }
    cur_y
}

fn render_prompt_block(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    turn: &StreamTurn,
    x: f32,
    y: f32,
    w: f32,
    is_hovered: bool,
    menu: Option<TurnMenuMotion>,
    narrow: bool,
    coarse: bool,
    prompt_menu: bool,
    copied: Option<f32>,
    read_only: bool,
    inspected: bool,
) -> f32 {
    let prompt_tm = TypeRole::Prompt.metrics();
    let insets = CardInsets::prompt(narrow);
    let pad_l = insets.left;
    let pad_r = insets.right;
    let pad_v = insets.top;

    // Right aux cluster width
    let label = format!("{}/{}", turn.sibling_idx, turn.sibling_total);
    let sib_size = crate::tokens::pointer_size(22.0, coarse);
    let count_w = badge_width(measurer, &label, BadgeStyle::new(pal.fg3, TypeRole::mono_meta())).max(sib_size);
    let sib_w = if !read_only && turn.sibling_total > 1 { sib_size * 2.0 + count_w } else { 0.0 };
    let more_w = if prompt_menu { if narrow && sib_w == 0.0 { 26.0 } else { 44.0 } } else { 0.0 };
    let branch_footer = sib_w > 0.0 && (scene.viewport_width() < crate::tokens::PHONE_BREAKPOINT
        || (prompt_menu && w - pad_l - pad_r - sib_w - more_w - 12.0 < 120.0));
    let aux_w = more_w + if branch_footer { 0.0 } else { sib_w };

    let text_max_w = (w - pad_l - pad_r - aux_w - 12.0).max(120.0);
    let lines: Vec<_> = wrap_text_lines_with_breaks(
        measurer,
        &turn.prompt,
        text_max_w,
        prompt_tm.size,
        false,
        FontWeight::Medium,
    )
    .collect();
    let text_h = (lines.len().max(1) as f32) * prompt_tm.line_height;
    let thumbs = thumb_layout(&turn.attachments, w - pad_l - pad_r, narrow);
    let att_h = thumbs.iter().map(|r| r.bottom()).fold(0.0_f32, f32::max);
    let att_h = if att_h > 0.0 { att_h + 8.0 } else { 0.0 };
    let extra_h = menu.map_or(0.0, |menu| 44.0 * menu.surface.alpha);
    let box_h = pad_v * 2.0 + text_h + att_h + extra_h + if branch_footer { sib_size } else { 0.0 };
    let card = Rect::new(x, y, w, box_h);

    let hit_id = format!("turn:prompt:{}", turn.node_id);

    fill_prompt_card(scene, card, pal);
    if inspected { scene.stroke_rect(card, pal.line3, HAIRLINE, R_CARD, false); }
    scene.push_hit(HitRegion {
        id: hit_id,
        rect: card,
        cursor: CursorKind::Default,
        action: "turn:hover".to_owned(),
        payload: turn.node_id.to_string(),
    });

    let ty = card.y + pad_v;
    let start = scene.selectable_len();
    for (li, (line, after)) in lines.into_iter().enumerate() {
        let line_start = scene.selectable_len();
        let lx = card.x + pad_l;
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
    render_attachment_thumbs(scene, pal, measurer, &turn.attachments, &thumbs, card.x + pad_l, ty + text_h + 8.0,
        &turn.node_id.to_string());

    // The menu button and sibling switcher use adjacent touch targets.
    let mut rx = card.right() - if prompt_menu { 44.0 } else { pad_r };
    if !read_only && turn.sibling_total > 1 {
        let meta_tm = TypeRole::mono_meta();
        let size = sib_size;
        let (right, top) = if branch_footer {
            (card.right(), card.bottom() - extra_h - size)
        } else {
            (rx, ty + 11.0 - size / 2.0)
        };
        let next_r = Rect::new(right - size, top, size, size);
        let icon = (size - 12.0) / 2.0;
        scene.icon(IconId::ChevRight, Rect::new(next_r.x + icon, next_r.y + icon, 12.0, 12.0), pal.fg3, ICON_STROKE);
        hit(scene, next_r, "branch:next_sibling", turn.node_id.to_string());
        let count = Rect::new(next_r.x - count_w, next_r.y, count_w, size);
        let fg = if scene.motion(&format!("nav:fork:{}", turn.node_id)).hover > 0.0 { pal.fg2 } else { pal.fg3 };
        badge(scene, measurer, count, &label, BadgeStyle::new(fg, meta_tm));
        hit_with_tooltip(scene, count, "nav:fork", turn.node_id.to_string(), "Show fork in tree", None);
        let prev_r = Rect::new(count.x - size, next_r.y, size, size);
        scene.icon(IconId::ChevLeft, Rect::new(prev_r.x + icon, prev_r.y + icon, 12.0, 12.0), pal.fg3, ICON_STROKE);
        hit(scene, prev_r, "branch:prev_sibling", turn.node_id.to_string());
        rx = prev_r.x - 4.0;
    }

    if prompt_menu {
        let mr = Rect::new(card.right() - 33.0, card.y + 11.0, 22.0, 22.0);
        let target = Rect::new(card.right() - 44.0, card.y, 44.0, 44.0);
        if menu.is_some_and(|menu| menu.surface.open) {
            let style = ButtonStyle { selected: true, ..ButtonKind::Ghost.style().compact() };
            icon_button(scene, pal, mr, style, IconId::More,
                ButtonHit { target: Some(target), ..ButtonHit::new("turn:more_menu", turn.node_id.to_string()) },
                ("Prompt actions", None));
        } else {
            scene.icon(IconId::More, Rect::new(mr.x + 4.0, mr.y + 4.0, 14.0, 14.0), pal.fg3, ICON_STROKE);
            hit(scene, target, "turn:more_menu", turn.node_id.to_string());
        }
    }
    let mut paint_actions = |scene: &mut SceneBuilder| {
        // A read-only view keeps only copy, which changes nothing.
        let acts = [
            (IconId::Copy, "turn:copy", "Copy"),
            (IconId::Inspector, "turn:details", "Details"),
            (IconId::Undo, "turn:rewind", "Rewind"),
            (IconId::Branch, "nav:show", "Show in tree"),
        ];
        for (i, (ic, act, name)) in acts.into_iter().take(if read_only { 2 } else { 4 }).enumerate() {
            let ar = if prompt_menu {
                Rect::new(card.right() - 44.0 * (i + 1) as f32 + 11.0, card.bottom() - 33.0, 22.0, 22.0)
            } else { Rect::new(rx - 22.0, ty, 22.0, 22.0) };
            let keycap = match act { "turn:rewind" => Some("z"), "turn:details" => Some("i"), _ => None };
            let target = if prompt_menu { Rect::new(ar.x - 11.0, ar.y - 11.0, 44.0, 44.0) } else { ar };
            let key = ButtonHit { target: Some(target), ..ButtonHit::new(act, turn.node_id.to_string()) };
            let style = ButtonStyle { tinted: true, ..ButtonKind::Ghost.style().compact() };
            let icon = match copied.filter(|_| act == "turn:copy") {
                Some(progress) => ButtonIcon::Crossfade { from: ic, to: IconId::Check, progress },
                None => ic.into(),
            };
            icon_button(scene, pal, ar, style, icon, key, (name, keycap));
            rx = ar.x - 2.0;
        }
    };
    if prompt_menu {
        if let Some(menu) = menu {
            let animating = menu.surface.alpha < 1.0;
            if animating { scene.push_clip(card); }
            menu.surface.paint(scene, paint_actions);
            if animating { scene.pop_clip(); }
        }
    } else if is_hovered {
        paint_actions(scene);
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
    coarse: bool,
    prompt_menu: bool,
    read_only: bool,
) -> f32 {
    use crate::perm_rules::truncate_middle;
    // The wake row sits in the prompt slot, so its hover fill spans the text column and its
    // content keeps the step row bleed as an inner pad.
    let mut line = StepRow::new(x + STEP_ROW_BLEED, y, w - STEP_ROW_BLEED * 2.0, crate::tokens::pointer_size(28.0, coarse));
    let row = line.row;
    let cy = line.cy;
    scene.push_hit(HitRegion {
        id: format!("turn:hover:{node_id}"),
        rect: row,
        cursor: CursorKind::Default,
        action: "turn:hover".to_owned(),
        payload: node_id.to_string(),
    });
    hit_styled(scene, row, "proc:wake", wake.call_node_id.to_string(), HitHoverStyle::Solid { radius: 6.0 });
    line.icon(scene, IconId::Terminal, WAKE_ICON, pal.fg3);
    let actions = (hovered || prompt_menu) && !read_only;
    let touch = coarse;
    if actions {
        // The keys sit in the bleed at the row's right end and carry their own inner space,
        // so the text stops `WAKE_KEY_GAP` before their press area, which is the whole key box.
        let keys_w = if touch { 88.0 } else { 50.0 };
        line.right = row.right() - keys_w - WAKE_KEY_GAP;
    }
    let content_w = line.room();
    let meta_tm = TypeRole::Meta.metrics();
    let mono_tm = TypeRole::Mono.metrics();
    let reason = truncate_end(measurer, &wake.reason, meta_tm.size, false, FontWeight::Regular, content_w * 0.52);
    let reason_w = measurer.measure_width(&reason, meta_tm.size, false, FontWeight::Regular);
    let cmd_w = (content_w - reason_w - STEP_GAP).max(0.0);
    let cmd = truncate_middle(measurer, &wake.command, mono_tm.size, mono_tm.mono, FontWeight::Regular, cmd_w);
    line.text(scene, measurer, &cmd, pal.fg2, mono_tm, FontWeight::Regular, cmd_w, STEP_GAP);
    line.text(scene, measurer, &reason, pal.fg3, meta_tm, FontWeight::Regular, reason_w, 0.0);
    if actions {
        for (idx, (icon, action, label)) in [
            (IconId::Undo, "turn:rewind", "Rewind"),
            (IconId::Branch, "nav:show", "Show in tree"),
        ].into_iter().enumerate() {
            let target = Rect::new(row.right() - 88.0 + 44.0 * idx as f32, cy - 22.0, 44.0, 44.0);
            let rect = if touch { target.inset(10.0, 10.0) }
                else { Rect::new(row.right() - 50.0 + 24.0 * idx as f32, y + 2.0, 24.0, 24.0) };
            icon_button(scene, pal, rect, ButtonKind::Ghost.style().compact(), icon,
                ButtonHit { target: Some(if touch { target } else { rect }), ..ButtonHit::new(action, node_id.to_string()) }, (label, None));
        }
    }
    row.bottom()
}

#[allow(clippy::too_many_arguments)]
fn render_session_message_row(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    turn: &StreamTurn,
    msg: &SessionMessageMeta,
    x: f32,
    y: f32,
    w: f32,
    hovered: bool,
    fold: &mut StreamFold,
    stage: Rect,
    now_ms: u64,
    read_only: bool,
) -> f32 {
    let node_id = turn.node_id;
    let coarse = fold.coarse_pointer;
    let row_h = crate::tokens::pointer_size(28.0, coarse);
    let opened = fold.steps.contains(&node_id);
    let mut line = StepRow::new(x + STEP_ROW_BLEED, y, w - STEP_ROW_BLEED * 2.0, row_h);
    let row = line.row;
    let cy = line.cy;
    scene.push_hit(HitRegion {
        id: format!("turn:hover:{node_id}"),
        rect: row,
        cursor: CursorKind::Default,
        action: "turn:hover".to_owned(),
        payload: node_id.to_string(),
    });
    hit_styled(scene, row, "turn:toggle_step", node_id.to_string(), HitHoverStyle::Solid { radius: 6.0 });
    line.chevron(scene, pal, Some(opened));
    line.icon(scene, IconId::External, 16.0, pal.fg3);
    let actions = (hovered || fold.prompt_menu) && !read_only;
    if actions {
        let keys_w = if coarse { 88.0 } else { 50.0 };
        line.right = row.right() - keys_w - WAKE_KEY_GAP;
    }
    let content_w = line.room();
    let ui_tm = TypeRole::Ui.metrics();
    let full_label = session_message_source_label(&msg.from_title);
    let preview_src = msg.message.lines().map(str::trim).find(|l| !l.is_empty()).unwrap_or("");
    if opened || preview_src.is_empty() {
        let label = truncate_end(measurer, &full_label, ui_tm.size, false, FontWeight::Regular, content_w);
        line.text(scene, measurer, &label, pal.fg2, ui_tm, FontWeight::Regular, content_w, 0.0);
    } else {
        let min_label_w = measurer.measure_width("From 12345678", ui_tm.size, false, FontWeight::Regular);
        let max_label_w = (content_w * 0.48).max(min_label_w).min(content_w);
        let label = truncate_end(measurer, &full_label, ui_tm.size, false, FontWeight::Regular, max_label_w);
        let label_w = measurer.measure_width(&label, ui_tm.size, false, FontWeight::Regular);
        line.text(scene, measurer, &label, pal.fg2, ui_tm, FontWeight::Regular, label_w, STEP_GAP);
        let prev_room = (content_w - label_w - STEP_GAP).max(0.0);
        if prev_room > 16.0 {
            let preview = truncate_end(measurer, preview_src, ui_tm.size, false, FontWeight::Regular, prev_room);
            line.text(scene, measurer, &preview, pal.fg3, ui_tm, FontWeight::Regular, prev_room, 0.0);
        }
    }
    if actions {
        for (idx, (icon, action, label)) in [
            (IconId::Undo, "turn:rewind", "Rewind"),
            (IconId::Branch, "nav:show", "Show in tree"),
        ].into_iter().enumerate() {
            let target = Rect::new(row.right() - 88.0 + 44.0 * idx as f32, cy - 22.0, 44.0, 44.0);
            let rect = if coarse { target.inset(10.0, 10.0) }
                else { Rect::new(row.right() - 50.0 + 24.0 * idx as f32, y + 2.0, 24.0, 24.0) };
            icon_button(scene, pal, rect, ButtonKind::Ghost.style().compact(), icon,
                ButtonHit { target: Some(if coarse { target } else { rect }), ..ButtonHit::new(action, node_id.to_string()) }, (label, None));
        }
    }
    let mut bottom = row.bottom();
    let shown = fold.revealed(FoldKey::Step(node_id), opened, now_ms);
    if shown > 0.0 {
        let mut body_text = msg.message.clone();
        for att in &turn.attachments {
            let name = att.name.trim();
            if !name.is_empty() {
                if !body_text.is_empty() {
                    body_text.push('\n');
                }
                body_text.push_str(name);
            }
        }
        let key_size = if coarse { 44.0 } else { 20.0 };
        let line_h = ui_tm.line_height;
        let max_lines = ((stage.h * 0.40) / line_h).floor().clamp(4.0, 12.0) as usize;
        let text_w = (w - key_size - STEP_CHEVRON_SLOT).min(PROSE_MAX_W).max(120.0);
        let (total_lines, view_h, total_h, max_scroll, offset_px, scrollbar_alpha) = if !body_text.is_empty() {
            let cache = fold.thought_wraps.entry(node_id).or_default();
            cache.update(&body_text, text_w, ui_tm, measurer);
            let total_lines = cache.lines.len();
            let visible_lines = total_lines.min(max_lines);
            let view_h = visible_lines as f32 * line_h;
            let total_h = total_lines as f32 * line_h;
            let max_scroll = (total_h - view_h).max(0.0);
            let scroll = fold
                .thought_scrolls
                .entry(node_id)
                .or_insert_with(|| ThoughtScroll::at_top(max_scroll));
            scroll.max_scroll = max_scroll;
            scroll.offset_px = scroll.offset_px.clamp(0.0, max_scroll);
            let offset_px = scroll.offset_px;
            let scrollbar_alpha = if coarse || max_scroll <= 0.5 {
                0.0
            } else {
                scroll.scrollbar_alpha(now_ms, fold.reduced_motion)
            };
            (total_lines, view_h, total_h, max_scroll, offset_px, scrollbar_alpha)
        } else {
            (0, 0.0, 0.0, 0.0, 0.0, 0.0)
        };
        let cache = fold.thought_wraps.get(&node_id);
        let top = bottom;
        bottom = reveal_body(scene, stage, top, shown, opened, |scene| {
            let mut cur_y = top;
            if let Some(cache) = cache
                && !body_text.is_empty()
                && total_lines > 0
            {
                let r = Rect::new(x + w - key_size, cur_y, key_size, key_size);
                scene.icon(IconId::Maximize, Rect::new(r.x + (key_size - 14.0) / 2.0, r.y + (key_size - 14.0) / 2.0, 14.0, 14.0), pal.fg3, ICON_STROKE);
                crate::ui::hit_with_tooltip(scene, r, "turn:details", format!("{node_id}:{node_id}"), "Open in details", Some("i"));
                let view_rect = Rect::new(x + STEP_CHEVRON_SLOT, cur_y, text_w, view_h);
                scene.push_clip(view_rect);
                let first = (offset_px / line_h).floor().max(0.0) as usize;
                let last = ((offset_px + view_h) / line_h).ceil().max(0.0).min(total_lines as f32) as usize;
                let start = scene.selectable_len();
                for i in first..last {
                    let line_str = body_text.get(cache.lines[i].clone()).unwrap_or("");
                    let ly = view_rect.y + i as f32 * line_h - offset_px;
                    let line_start = scene.selectable_len();
                    let line_w = cache.widths.get(i).copied().unwrap_or(0.0);
                    let fixed = FixedWidthMeasurer(line_w);
                    scene.selectable_text(
                        Rect::new(view_rect.x, ly, 0.0, line_h),
                        line_str,
                        pal.fg2,
                        &fixed,
                        ui_tm,
                        FontWeight::Regular,
                        false,
                        None,
                    );
                    if let Some(br) = cache.breaks.get(i) {
                        scene.selectable_break(line_start, br.clone());
                    }
                }
                scene.selectable_break(start, SpanBreak::Block);
                let fade_h = 16.0_f32.min(view_h);
                if offset_px > 0.5 && fade_h > 0.0 {
                    scene.gradient_fill(
                        Rect::new(view_rect.x, view_rect.y, view_rect.w, fade_h),
                        pal.bg1,
                        pal.bg1.faded(0.0),
                    );
                }
                if !coarse && offset_px + view_h < total_h - 0.5 && fade_h > 0.0 {
                    scene.gradient_fill(
                        Rect::new(view_rect.x, view_rect.bottom() - fade_h, view_rect.w, fade_h),
                        pal.bg1.faded(0.0),
                        pal.bg1,
                    );
                }
                if scrollbar_alpha > 0.01 && max_scroll > 0.5 {
                    crate::ui::surface::vertical_scrollbar(
                        scene,
                        view_rect,
                        offset_px,
                        max_scroll,
                        total_h,
                        pal.line2.faded(scrollbar_alpha),
                    );
                }
                scene.pop_clip();
                if coarse {
                    hit(scene, view_rect, "turn:details", format!("{node_id}:{node_id}"));
                } else if max_scroll > 0.5 {
                    let hit_id = format!("thought:scroll:{node_id}");
                    scene.set_hit_hover(&hit_id, vf_gpui::scene::HitHoverStyle::None);
                    scene.push_hit(HitRegion {
                        id: hit_id,
                        rect: view_rect,
                        cursor: CursorKind::Text,
                        action: "thought:scroll".to_owned(),
                        payload: node_id.to_string(),
                    });
                }
                cur_y = view_rect.bottom().max(r.bottom()) + 6.0;
            }
            cur_y
        }).0;
    }
    bottom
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
    scene.line(bar.x, bar.bottom() - 0.5, bar.right(), bar.bottom() - 0.5, pal.line, HAIRLINE);

    let spine_x = axis_x - if narrow { SPINE_AXIS_GAP } else { SPINE_OFFSET_X } + SPINE_W * 0.5;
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
        scene.fill_rect(Rect::new(spine_x - 4.5, cy - 4.5, 9.0, 9.0), pal.fg1, crate::tokens::capsule_radius(9.0));
    }

    let ui_tm = TypeRole::Ui.metrics();
    let meta_tm = TypeRole::mono_meta();
    let plan_prog = turn.plan_progress();
    let show_plan_right = turn.is_live
        && plan_prog
            .as_ref()
            .is_some_and(|(_, _, _, total)| *total > 0);
    let right_reserve = if show_plan_right { 92.0 } else { 80.0 };
    let text_room = (axis_w - right_reserve).max(80.0);
    if let Some(tm) = turn.team_message() {
        let mut line = StepRow::new(axis_x, bar.y, text_room, bar.h);
        line.icon(scene, if tm.is_system { IconId::Warning } else { IconId::Reply }, 14.0, pal.fg3);
        let rem = line.room();
        let full_label = if tm.is_system { "System".to_owned() } else { format!("From {}", tm.from_label) };
        let preview_src = tm.body.lines().map(str::trim).find(|l| !l.is_empty()).unwrap_or("");
        if preview_src.is_empty() {
            let label = truncate_end(measurer, &full_label, ui_tm.size, false, FontWeight::Regular, rem);
            line.text(scene, measurer, &label, pal.fg2, ui_tm, FontWeight::Regular, rem, 0.0);
        } else {
            let label = truncate_end(measurer, &full_label, ui_tm.size, false, FontWeight::Medium, rem * 0.48);
            let label_w = measurer.measure_width(&label, ui_tm.size, false, FontWeight::Medium);
            line.text(scene, measurer, &label, pal.fg2, ui_tm, FontWeight::Medium, label_w, STEP_GAP);
            let prev_room = line.room();
            if prev_room > 16.0 {
                let preview = truncate_end(measurer, preview_src, ui_tm.size, false, FontWeight::Regular, prev_room);
                line.text(scene, measurer, &preview, pal.fg3, ui_tm, FontWeight::Regular, prev_room, 0.0);
            }
        }
    } else if let Some(msg) = &turn.session_message {
        let mut line = StepRow::new(axis_x, bar.y, text_room, bar.h);
        line.icon(scene, IconId::External, 16.0, pal.fg3);
        let rem = line.room();
        let full_label = session_message_source_label(&msg.from_title);
        let preview_src = msg.message.lines().map(str::trim).find(|l| !l.is_empty()).unwrap_or("");
        if preview_src.is_empty() {
            let label = truncate_end(measurer, &full_label, ui_tm.size, false, FontWeight::Regular, rem);
            line.text(scene, measurer, &label, pal.fg2, ui_tm, FontWeight::Regular, rem, 0.0);
        } else {
            let min_label_w = measurer.measure_width("From 12345678", ui_tm.size, false, FontWeight::Regular);
            let max_label_w = (rem * 0.48).max(min_label_w).min(rem);
            let label = truncate_end(measurer, &full_label, ui_tm.size, false, FontWeight::Regular, max_label_w);
            let label_w = measurer.measure_width(&label, ui_tm.size, false, FontWeight::Regular);
            line.text(scene, measurer, &label, pal.fg2, ui_tm, FontWeight::Regular, label_w, STEP_GAP);
            let prev_room = line.room();
            if prev_room > 16.0 {
                let preview = truncate_end(measurer, preview_src, ui_tm.size, false, FontWeight::Regular, prev_room);
                line.text(scene, measurer, &preview, pal.fg3, ui_tm, FontWeight::Regular, prev_room, 0.0);
            }
        }
    } else {
        let title_src = if turn.hide_prompt {
            plan_prog
                .as_ref()
                .map_or(turn.prompt.as_str(), |(_, title, _, _)| title.as_str())
        } else {
            turn.prompt.as_str()
        };
        let clipped = truncate_end(measurer, title_src, ui_tm.size, false, FontWeight::Medium, text_room);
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
            Some(text_room),
        );
    }
    // The bar spans the stage edge to edge, so its hover is square.
    hit_styled(scene, bar, "turn:scroll_to", turn.node_id.to_string(), HitHoverStyle::Neutral { radius: 0.0 });
    if show_plan_right
        && let Some((plan_node_id, _, done, total)) = plan_prog
    {
        let ratio = format!("{done}/{total}");
        let style = BadgeStyle::new(pal.fg2, meta_tm).icon(IconId::Checklist);
        let btn_w = badge_width(measurer, &ratio, style);
        let btn_r = Rect::new(axis_x + axis_w - btn_w, cy - 11.0, btn_w, 22.0);
        badge(scene, measurer, btn_r, &ratio, style);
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

fn render_live_stage_row(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    label: &str,
    elapsed_ms: Option<u64>,
    mut line: StepRow,
    now_ms: u64,
) -> f32 {
    line.chevron(scene, pal, None);
    let spinner = line.take_icon(STEP_ICON);
    let phase = ((now_ms as f32 / 900.0) * 360.0) % 360.0;
    scene.spinner(spinner.x + spinner.w * 0.5, line.cy, LIVE_MARK_R, pal.activity, phase);
    if let Some(ms) = elapsed_ms {
        line.right_text(scene, measurer, &format_duration_ms(ms), pal.fg3, TypeRole::mono_meta());
    }
    let room = line.room();
    line.text(scene, measurer, label, pal.fg2, TypeRole::Ui.metrics(), FontWeight::Regular, room, 0.0);
    line.row.bottom()
}

#[allow(clippy::too_many_arguments)]
fn render_thought_row(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    node_id: i64,
    duration_ms: Option<u64>,
    live: bool,
    expandable: bool,
    axis_x: f32,
    y: f32,
    axis_w: f32,
    expanded: bool,
    row_h: f32,
) -> f32 {
    let mut line = StepRow::new(axis_x, y, axis_w, row_h);
    line.chevron(scene, pal, expandable.then_some(expanded));
    // The spine end carries the turn's only spinner.
    line.icon(scene, IconId::Spark, STEP_ICON, pal.fg2);
    let label = match (live, duration_ms) {
        (true, _) => "Thinking".to_owned(),
        (false, Some(ms)) => format!("Thought {}", format_duration_ms(ms)),
        (false, None) => "Thought".to_owned(),
    };
    let room = line.room();
    line.text(scene, measurer, &label, pal.fg2, TypeRole::Ui.metrics(), FontWeight::Regular, room, 0.0);
    if expandable {
        hit(scene, line.row, "turn:toggle_step", node_id.to_string());
    }
    line.row.bottom()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PieceKind {
    /// The prompt block or wake row at the top of a turn. Only ever the piece before the first.
    Prompt,
    Row,
    Prose,
    Card,
    Media,
}

/// Gap above a step row that follows the prompt block. The row's own 6 px inset above its
/// content makes it read as `CARD_GAP_Y`, the gap above every other piece after the prompt.
const PROMPT_ROW_GAP: f32 = 6.0;

/// The gap between the reply piece `prev` and the next piece of kind `next`. `prev` is `None`
/// at the top of a turn whose prompt is hidden.
fn piece_gap(prev: Option<PieceKind>, next: PieceKind) -> f32 {
    use crate::layout_row::CARD_GAP_Y;
    match (prev, next) {
        (None, PieceKind::Prose) => 6.0,
        (None, _) => 2.0,
        (Some(PieceKind::Prompt), PieceKind::Row) => PROMPT_ROW_GAP,
        (Some(PieceKind::Prompt), _) => CARD_GAP_Y,
        (Some(PieceKind::Row), PieceKind::Row) => 0.0,
        (Some(_), PieceKind::Card) | (Some(PieceKind::Card), _) => CARD_GAP_Y,
        _ => 8.0,
    }
}

impl PieceKind {
    fn of(block: &TurnBlock) -> Self {
        match block {
            TurnBlock::Prose(_) | TurnBlock::TeamSend { .. } => Self::Prose,
            TurnBlock::Images(_) => Self::Media,
            TurnBlock::Card(StreamCard::PlanRow(_) | StreamCard::AskRow(_)) => Self::Row,
            TurnBlock::Card(_) => Self::Card,
            _ => Self::Row,
        }
    }
}

impl StreamFold {
    /// Returns the last step node id (`Thought`, `Tool` or `Summary`) across all turns.
    pub fn latest_step_id(turns: &[StreamTurn]) -> Option<i64> {
        turns.iter().rev().find_map(|turn| {
            turn.blocks.iter().rev().find_map(|b| match b {
                TurnBlock::Tool(step)
                    if matches!(step.status, ToolStatus::Streaming { .. } | ToolStatus::Queued) =>
                {
                    None
                }
                _ => step_id(b),
            })
        })
    }

    /// Whether a work segment row is open, honoring any reader override before the default policy.
    pub fn is_work_open(&self, key: (i64, usize)) -> bool {
        if let Some(&open) = self.work_overrides.get(&key) {
            open
        } else if self.work.contains(&key) {
            true
        } else {
            self.default_work_open || self.auto_open_work == Some(key)
        }
    }

    /// Whether a step row is open, honoring any reader override before `follow_last_step`.
    pub fn is_step_open(&self, step_id: i64, latest_step_id: Option<i64>) -> bool {
        if let Some(&open) = self.step_overrides.get(&step_id) {
            open
        } else if self.steps.contains(&step_id) {
            true
        } else {
            self.follow_last_step && Some(step_id) == latest_step_id
        }
    }

    /// Marks a work segment row open without starting a fold animation (used by locate/reveal).
    pub fn open_work(&mut self, key: (i64, usize)) {
        self.work_overrides.insert(key, true);
        self.work.insert(key);
    }

    /// Where the piece `key` was drawn last frame: its top and the next piece's key and top, as
    /// offsets from the start of the stream content. `key` is `(turn, -1)` for a prompt and
    /// `(turn, index)` for a piece of its reply.
    pub fn piece_span(&self, key: (i64, i64)) -> Option<(f32, Option<((i64, i64), f32)>)> {
        let at = self.piece_tops.iter().position(|(k, _)| *k == key)?;
        let top = self.piece_tops.get(at)?.1;
        Some((top, self.piece_tops.get(at + 1).copied()))
    }

    /// Opens or closes a work row immediately without starting a fold animation.
    pub fn toggle_work_instant(&mut self, key: (i64, usize)) {
        let opening = !self.is_work_open(key);
        self.work_overrides.insert(key, opening);
        if opening {
            self.work.insert(key);
        } else {
            self.work.remove(&key);
        }
        self.anims.remove(&FoldKey::Work(key.0, key.1));
    }

    /// Opens or closes a work row and starts its reveal.
    pub fn toggle_work(&mut self, key: (i64, usize), now_ms: u64) {
        let opening = !self.is_work_open(key);
        self.work_overrides.insert(key, opening);
        if opening {
            self.work.insert(key);
        } else {
            self.work.remove(&key);
        }
        self.start_fold(FoldKey::Work(key.0, key.1), opening, now_ms);
    }

    /// Opens or closes a step row and starts its reveal.
    pub fn toggle_step(&mut self, node_id: i64, now_ms: u64) {
        let opening = !self.is_step_open(node_id, self.latest_step_id);
        self.step_overrides.insert(node_id, opening);
        if opening {
            self.steps.insert(node_id);
            // Every expand starts fresh at the bottom of a reasoning viewport.
            self.thought_scrolls.remove(&node_id);
            self.live_tool_tails.remove(&node_id);
            self.anims.remove(&FoldKey::LiveTail(node_id));
        } else {
            self.steps.remove(&node_id);
        }
        self.start_fold(FoldKey::Step(node_id), opening, now_ms);
    }

    /// Collects step node ids whose body is currently open or animating closed.
    pub(crate) fn collect_open_steps(&self, out: &mut BTreeSet<i64>) {
        out.clear();
        out.extend(self.steps.iter().copied());
        for (&id, &open) in &self.step_overrides {
            if open {
                out.insert(id);
            } else {
                out.remove(&id);
            }
        }
        if self.follow_last_step
            && let Some(latest) = self.latest_step_id
            && self.step_overrides.get(&latest).copied().unwrap_or(true)
        {
            out.insert(latest);
        }
        for key in self.anims.keys() {
            if let FoldKey::Step(id) = *key {
                out.insert(id);
            }
        }
    }

    /// Migrates streaming reasoning state from sentinel `0` to the committed reasoning `node_id`.
    pub(crate) fn migrate_streaming_thought(&mut self, committed_node_id: i64) {
        if committed_node_id == 0 {
            return;
        }
        if self.steps.remove(&0) {
            self.steps.insert(committed_node_id);
        }
        if let Some(open) = self.step_overrides.remove(&0) {
            self.step_overrides.insert(committed_node_id, open);
        }
        if self.latest_step_id == Some(0) {
            self.latest_step_id = Some(committed_node_id);
        }
        if let Some(cache) = self.thought_wraps.remove(&0) {
            self.thought_wraps.insert(committed_node_id, cache);
        }
        if let Some(scroll) = self.thought_scrolls.remove(&0) {
            self.thought_scrolls.insert(committed_node_id, scroll);
        }
        if let Some(anim) = self.anims.remove(&FoldKey::Step(0)) {
            self.anims.insert(FoldKey::Step(committed_node_id), anim);
        }
    }

    /// Scrolls an expanded reasoning viewport by `dy` pixels and updates stick-to-bottom tracking.
    pub(crate) fn scroll_thought(&mut self, node_id: i64, dy: f32, now_ms: u64) -> bool {
        let Some(scroll) = self.thought_scrolls.get_mut(&node_id) else {
            return false;
        };
        let line_h = TypeRole::Ui.metrics().line_height;
        let before = scroll.offset_px;
        scroll.offset_px = (scroll.offset_px + dy).clamp(0.0, scroll.max_scroll);
        let dist = (scroll.max_scroll - scroll.offset_px).max(0.0);
        if dy < 0.0 && dist >= line_h {
            scroll.stick_bottom = false;
        } else if dy > 0.0 && dist < line_h {
            scroll.stick_bottom = true;
        }
        scroll.last_scroll_ms = Some(now_ms);
        (scroll.offset_px - before).abs() > 0.001
    }

    /// Returns `(offset_px, max_scroll)` for an expanded reasoning viewport that overflows.
    pub(crate) fn thought_scroll_bounds(&self, node_id: i64) -> Option<(f32, f32)> {
        let s = self.thought_scrolls.get(&node_id)?;
        (s.max_scroll > 0.5).then_some((s.offset_px, s.max_scroll))
    }

    /// Starts a Workbench frame so unvisited `live_tool_tails` can be pruned in `end_frame`.
    pub(crate) fn begin_frame(&mut self) {
        if !self.live_tool_tails.is_empty() {
            self.frame_gen = self.frame_gen.wrapping_add(1).max(1);
        }
    }

    /// Drops `live_tool_tails` entries that were not rendered during the current frame.
    /// Returns `true` if any orphaned entry was removed.
    pub(crate) fn end_frame(&mut self) -> bool {
        if self.live_tool_tails.is_empty() {
            self.frame_gen = 0;
            return false;
        }
        let fgen = self.frame_gen;
        let mut removed = Vec::new();
        self.live_tool_tails.retain(|&id, tail| {
            let keep = tail.last_seen_gen == fgen;
            if !keep {
                removed.push(id);
            }
            keep
        });
        for id in &removed {
            self.anims.remove(&FoldKey::LiveTail(*id));
        }
        if self.live_tool_tails.is_empty() {
            self.frame_gen = 0;
        }
        !removed.is_empty()
    }

    /// Clears transient stream fold caches when switching sessions or branches.
    pub(crate) fn clear_for_navigation(&mut self, session_changed: bool) {
        self.commands.clear();
        self.expanded_previews.clear();
        self.split_menu_for = None;
        self.live_tool_tails.clear();
        self.thought_wraps.clear();
        self.thought_scrolls.clear();
        self.live_seen_steps.clear();
        self.exposed_started.clear();
        self.auto_open_work = None;
        self.frame_gen = 0;
        self.anims.retain(|k, _| !matches!(k, FoldKey::LiveTail(_) | FoldKey::Exposed(_)));
        if session_changed {
            self.steps.clear();
            self.work.clear();
            self.step_overrides.clear();
            self.work_overrides.clear();
            self.latest_step_id = None;
            self.turn_layouts = Rc::default();
            self.anims.clear();
        }
    }

    /// Returns whether any expanded reasoning scrollbar is currently in its 200 ms fade-out window.
    pub(crate) fn is_scrollbar_fading(&self, now_ms: u64) -> bool {
        if self.reduced_motion {
            return false;
        }
        self.thought_scrolls.values().any(|scroll| {
            scroll.last_scroll_ms.is_some_and(|started| {
                let elapsed = now_ms.saturating_sub(started);
                elapsed >= THOUGHT_SCROLLBAR_HOLD_MS
                    && elapsed < THOUGHT_SCROLLBAR_HOLD_MS + THOUGHT_SCROLLBAR_FADE_MS
            })
        })
    }

    /// Computes reliable elapsed ms for a running `bash` step and schedules its whole-second wake.
    fn bash_running_elapsed_ms(&mut self, step: &ToolStep, now_ms: u64) -> Option<u64> {
        if step.tool != "bash" || step.status != ToolStatus::Running {
            return None;
        }
        let fgen = self.frame_gen;
        let entry = self.live_tool_tails.entry(step.node_id).or_insert_with(|| LiveToolTail {
            first_seen_now_ms: now_ms,
            opened_at_ms: None,
            hold_until_ms: None,
            text: Arc::from(""),
            open: false,
            pending_open: false,
            next_deadline_ms: None,
            last_seen_gen: fgen,
        });
        entry.last_seen_gen = fgen;
        let wall_elapsed = if step.started_ms > 0 && self.wall_ms >= step.started_ms {
            self.wall_ms - step.started_ms
        } else {
            0
        };
        let elapsed = wall_elapsed.max(now_ms.saturating_sub(entry.first_seen_now_ms));
        let next_sec_due = now_ms.saturating_add(1000 - (elapsed % 1000));
        entry.next_deadline_ms = Some(next_sec_due);
        (elapsed >= 1000).then_some(elapsed)
    }

    /// Next timer delay in ms for live `bash` tail deadlines and thought scrollbar fade-outs.
    pub(crate) fn next_timer_ms(&self, now_ms: u64) -> Option<u64> {
        let mut next: Option<u64> = None;
        let mut at = |d: u64| {
            next = Some(next.map_or(d, |cur| cur.min(d)));
        };
        for tail in self.live_tool_tails.values() {
            if let Some(due) = tail.next_deadline_ms {
                at(due.saturating_sub(now_ms).max(1));
            }
        }
        for scroll in self.thought_scrolls.values() {
            if let Some(started) = scroll.last_scroll_ms {
                let elapsed = now_ms.saturating_sub(started);
                if elapsed < THOUGHT_SCROLLBAR_HOLD_MS {
                    at((THOUGHT_SCROLLBAR_HOLD_MS - elapsed).max(1));
                } else if !self.reduced_motion && elapsed < THOUGHT_SCROLLBAR_HOLD_MS + THOUGHT_SCROLLBAR_FADE_MS {
                    at(16);
                }
            }
        }
        next
    }

    fn update_live_tool_tail(
        &mut self,
        step: &ToolStep,
        now_ms: u64,
    ) -> Option<(Arc<str>, f32, bool)> {
        if self.is_step_open(step.node_id, self.latest_step_id) {
            if step.status != ToolStatus::Running {
                self.live_tool_tails.remove(&step.node_id);
            }
            self.anims.remove(&FoldKey::LiveTail(step.node_id));
            return None;
        }
        if step.tool != "bash" {
            return None;
        }
        let fgen = self.frame_gen;
        if step.status == ToolStatus::Running {
            let first_seen = self
                .live_tool_tails
                .get(&step.node_id)
                .map_or(now_ms, |e| e.first_seen_now_ms);
            let wall_elapsed = if step.started_ms > 0 && self.wall_ms >= step.started_ms {
                self.wall_ms - step.started_ms
            } else {
                0
            };
            let elapsed = wall_elapsed.max(now_ms.saturating_sub(first_seen));
            let next_sec_due = now_ms.saturating_add(1000 - (elapsed % 1000));
            if let Some(tail) = step.live_tail.as_ref().filter(|t| !t.trim().is_empty()) {
                if elapsed >= LIVE_TOOL_OPEN_DELAY_MS {
                    let prev_pending = self
                        .live_tool_tails
                        .get(&step.node_id)
                        .is_some_and(|e| e.pending_open);
                    let first_open = self
                        .live_tool_tails
                        .get(&step.node_id)
                        .is_none_or(|e| e.opened_at_ms.is_none());
                    if first_open {
                        self.live_tool_tails.insert(
                            step.node_id,
                            LiveToolTail {
                                first_seen_now_ms: first_seen,
                                opened_at_ms: Some(now_ms),
                                hold_until_ms: Some(now_ms.saturating_add(LIVE_TOOL_MIN_HOLD_MS)),
                                text: tail.clone(),
                                open: true,
                                pending_open: false,
                                next_deadline_ms: Some(next_sec_due),
                                last_seen_gen: fgen,
                            },
                        );
                        // Animate open when crossing the 400 ms threshold live. A restored run
                        // already well past the threshold opens immediately without re-animating.
                        if prev_pending || elapsed < LIVE_TOOL_OPEN_DELAY_MS + FOLD_OPEN_MS {
                            self.start_fold(FoldKey::LiveTail(step.node_id), true, now_ms);
                        }
                    } else if let Some(entry) = self.live_tool_tails.get_mut(&step.node_id) {
                        entry.text = tail.clone();
                        entry.open = true;
                        entry.pending_open = false;
                        entry.next_deadline_ms = Some(next_sec_due);
                        entry.last_seen_gen = fgen;
                    }
                } else {
                    let open_due = now_ms.saturating_add(LIVE_TOOL_OPEN_DELAY_MS - elapsed);
                    let due = open_due.min(next_sec_due);
                    let entry = self.live_tool_tails.entry(step.node_id).or_insert_with(|| {
                        LiveToolTail {
                            first_seen_now_ms: first_seen,
                            opened_at_ms: None,
                            hold_until_ms: None,
                            text: tail.clone(),
                            open: false,
                            pending_open: true,
                            next_deadline_ms: Some(due),
                            last_seen_gen: fgen,
                        }
                    });
                    entry.last_seen_gen = fgen;
                    if entry.opened_at_ms.is_none() {
                        entry.text = tail.clone();
                        entry.pending_open = true;
                        entry.next_deadline_ms = Some(due);
                        return None;
                    }
                }
            }
        } else if let Some(entry) = self.live_tool_tails.get_mut(&step.node_id) {
            entry.last_seen_gen = fgen;
            if entry.opened_at_ms.is_none() {
                self.live_tool_tails.remove(&step.node_id);
                return None;
            }
            let hold_until = entry.hold_until_ms.unwrap_or(0);
            if now_ms < hold_until {
                entry.open = true;
                entry.next_deadline_ms = Some(hold_until);
            } else if entry.open {
                entry.open = false;
                entry.next_deadline_ms = None;
                self.start_fold(FoldKey::LiveTail(step.node_id), false, now_ms);
            } else {
                entry.next_deadline_ms = None;
            }
        }

        let (text, open) = match self.live_tool_tails.get(&step.node_id) {
            Some(entry) if entry.opened_at_ms.is_some() => (entry.text.clone(), entry.open),
            _ => return None,
        };
        let shown = self.revealed(FoldKey::LiveTail(step.node_id), open, now_ms);
        if shown > 0.0 {
            Some((text, shown, open))
        } else {
            if !open {
                self.live_tool_tails.remove(&step.node_id);
            }
            None
        }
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

    pub(crate) fn paint_is_time_dependent(&self, now_ms: u64) -> bool {
        // Draw the final state before gc clears each completed transition.
        !self.anims.is_empty()
            || !self.relay_in.is_empty()
            || self.receipt_in.is_some()
            || self.copied.is_some()
            || self.approval_collapse.is_animating(now_ms)
            || self.pause_collapse.is_animating(now_ms)
            || self.commands.values().any(|tail| tail.animating(now_ms))
            || self.live_tool_tails.values().any(|tail| tail.next_deadline_ms.is_some())
            || self.thought_scrolls.values().any(|scroll| scroll.last_scroll_ms.is_some())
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
        let bar_end = if self.reduced_motion {
            THOUGHT_SCROLLBAR_HOLD_MS
        } else {
            THOUGHT_SCROLLBAR_HOLD_MS + THOUGHT_SCROLLBAR_FADE_MS
        };
        for scroll in self.thought_scrolls.values_mut() {
            if scroll.last_scroll_ms.is_some_and(|at| now_ms >= at.saturating_add(bar_end)) {
                scroll.last_scroll_ms = None;
            }
        }
        let fgen = self.frame_gen;
        let mut expired = Vec::new();
        self.live_tool_tails.retain(|&id, tail| {
            let orphan_expired = tail.last_seen_gen != fgen
                && tail.next_deadline_ms.is_some_and(|due| now_ms >= due);
            if orphan_expired {
                expired.push(id);
                false
            } else {
                true
            }
        });
        for id in expired {
            self.anims.remove(&FoldKey::LiveTail(id));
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

fn step_id(block: &TurnBlock) -> Option<i64> {
    match block {
        TurnBlock::Thought { node_id, .. } | TurnBlock::Summary { node_id, .. } => Some(*node_id),
        TurnBlock::Tool(step) => Some(step.node_id),
        _ => None,
    }
}

fn step_open(block: &TurnBlock, fold: &StreamFold) -> bool {
    match block {
        TurnBlock::Thought { node_id, .. } | TurnBlock::Summary { node_id, .. } => {
            fold.is_step_open(*node_id, fold.latest_step_id)
        }
        TurnBlock::Tool(step) => {
            step.changed.is_none()
                && !matches!(step.status, ToolStatus::Streaming { .. } | ToolStatus::Queued)
                && fold.is_step_open(step.node_id, fold.latest_step_id)
        }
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
    (step.tool == "bash" && matches!(step.status, ToolStatus::Running | ToolStatus::Done)).then(|| {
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

/// Draws one step row at `x`, and below it, when the reader opened it, its output.
#[allow(clippy::too_many_arguments)]
fn render_step(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    turn: &StreamTurn,
    idx: usize,
    x: f32,
    mut y: f32,
    w: f32,
    fold: &mut StreamFold,
    now_ms: u64,
) -> f32 {
    let block = &turn.blocks[idx];
    let opened = step_open(block, fold);
    let stage = scene_stage(scene);
    let row_h = crate::tokens::pointer_size(28.0, fold.coarse_pointer);
    let key_size = if fold.coarse_pointer { 44.0 } else { 20.0 };
    let detail_key = |scene: &mut SceneBuilder, top: f32, step: i64| {
        let r = Rect::new(x + w - key_size, top, key_size, key_size);
        scene.icon(IconId::Maximize, Rect::new(r.x + (key_size - 14.0) / 2.0, r.y + (key_size - 14.0) / 2.0, 14.0, 14.0), pal.fg3, ICON_STROKE);
        crate::ui::hit_with_tooltip(scene, r, "turn:details", format!("{}:{step}", turn.node_id), "Open in details", Some("i"));
    };
    match block {
        TurnBlock::Thought { node_id, duration_ms, detail, live } => {
            let expandable = !detail.is_empty();
            y = render_thought_row(scene, pal, measurer, *node_id, *duration_ms, *live, expandable, x, y, w, opened, row_h);
            let shown = fold.revealed(FoldKey::Step(*node_id), opened, now_ms);
            if shown > 0.0 {
                let text = detail.as_str();
                let tm = TypeRole::Ui.metrics();
                let line_h = tm.line_height;
                let max_lines = ((stage.h * 0.40) / line_h).floor().clamp(4.0, 12.0) as usize;
                let text_w = (w - key_size - STEP_CHEVRON_SLOT).min(PROSE_MAX_W).max(120.0);
                let (total_lines, view_h, total_h, max_scroll, offset_px, scrollbar_alpha) = if !text.is_empty() {
                    let cache = fold.thought_wraps.entry(*node_id).or_default();
                    cache.update(text, text_w, tm, measurer);
                    let total_lines = cache.lines.len();
                    let visible_lines = total_lines.min(max_lines);
                    let view_h = visible_lines as f32 * line_h;
                    let total_h = total_lines as f32 * line_h;
                    let max_scroll = (total_h - view_h).max(0.0);
                    let scroll = fold
                        .thought_scrolls
                        .entry(*node_id)
                        .or_insert_with(|| ThoughtScroll::at_bottom(max_scroll));
                    scroll.max_scroll = max_scroll;
                    if fold.coarse_pointer || scroll.stick_bottom {
                        scroll.offset_px = max_scroll;
                    } else {
                        scroll.offset_px = scroll.offset_px.clamp(0.0, max_scroll);
                    }
                    let offset_px = scroll.offset_px;
                    let scrollbar_alpha = if fold.coarse_pointer || max_scroll <= 0.5 {
                        0.0
                    } else {
                        scroll.scrollbar_alpha(now_ms, fold.reduced_motion)
                    };
                    (total_lines, view_h, total_h, max_scroll, offset_px, scrollbar_alpha)
                } else {
                    (0, 0.0, 0.0, 0.0, 0.0, 0.0)
                };
                let cache = fold.thought_wraps.get(node_id);
                let coarse = fold.coarse_pointer;
                let top = y;
                y = reveal_body(scene, stage, top, shown, opened, |scene| {
                    let mut y = top;
                    if let Some(cache) = cache
                        && !text.is_empty()
                        && total_lines > 0
                    {
                        scene.set_selectable_owner(turn.node_id, (idx + 1) as u32);
                        detail_key(scene, y, *node_id);
                        let view_rect = Rect::new(x + STEP_CHEVRON_SLOT, y, text_w, view_h);
                        scene.push_clip(view_rect);
                        let first = (offset_px / line_h).floor().max(0.0) as usize;
                        let last = ((offset_px + view_h) / line_h)
                            .ceil()
                            .max(0.0)
                            .min(total_lines as f32) as usize;
                        let start = scene.selectable_len();
                        for i in first..last {
                            let line_str = text.get(cache.lines[i].clone()).unwrap_or("");
                            let ly = view_rect.y + i as f32 * line_h - offset_px;
                            let line_start = scene.selectable_len();
                            let line_w = cache.widths.get(i).copied().unwrap_or(0.0);
                            let fixed = FixedWidthMeasurer(line_w);
                            scene.selectable_text(
                                Rect::new(view_rect.x, ly, 0.0, line_h),
                                line_str,
                                pal.fg2,
                                &fixed,
                                tm,
                                FontWeight::Regular,
                                false,
                                None,
                            );
                            if let Some(br) = cache.breaks.get(i) {
                                scene.selectable_break(line_start, br.clone());
                            }
                        }
                        scene.selectable_break(start, SpanBreak::Block);
                        let fade_h = 16.0_f32.min(view_h);
                        if offset_px > 0.5 && fade_h > 0.0 {
                            scene.gradient_fill(
                                Rect::new(view_rect.x, view_rect.y, view_rect.w, fade_h),
                                pal.bg1,
                                pal.bg1.faded(0.0),
                            );
                        }
                        if !coarse && offset_px + view_h < total_h - 0.5 && fade_h > 0.0 {
                            scene.gradient_fill(
                                Rect::new(view_rect.x, view_rect.bottom() - fade_h, view_rect.w, fade_h),
                                pal.bg1.faded(0.0),
                                pal.bg1,
                            );
                        }
                        if scrollbar_alpha > 0.01 && max_scroll > 0.5 {
                            crate::ui::surface::vertical_scrollbar(
                                scene,
                                view_rect,
                                offset_px,
                                max_scroll,
                                total_h,
                                pal.line2.faded(scrollbar_alpha),
                            );
                        }
                        scene.pop_clip();
                        if coarse {
                            hit(scene, view_rect, "turn:details", format!("{}:{node_id}", turn.node_id));
                        } else if max_scroll > 0.5 {
                            let hit_id = format!("thought:scroll:{node_id}");
                            scene.set_hit_hover(&hit_id, vf_gpui::scene::HitHoverStyle::None);
                            scene.push_hit(HitRegion {
                                id: hit_id,
                                rect: view_rect,
                                cursor: CursorKind::Text,
                                action: "thought:scroll".to_owned(),
                                payload: node_id.to_string(),
                            });
                        }
                        y = view_rect.bottom() + 6.0;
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
            let expandable = step.changed.is_none()
                && !matches!(step.status, ToolStatus::Streaming { .. } | ToolStatus::Queued)
                && (step.request_preview.is_some()
                    || step.sandbox.is_some()
                    || step.status.stopped_sentence().is_some()
                    || !step.output.is_empty()
                    || step.live_tail.as_ref().is_some_and(|t| !t.trim().is_empty()));
            let running_elapsed = fold.bash_running_elapsed_ms(step, now_ms);
            if collapse_t > 0.001 {
                let h = row_h + (122.0 - row_h) * collapse_t;
                let _ = render_tool_row(scene, pal, measurer, step, x, y, w, opened, expandable, now_ms, row_h, running_elapsed);
                let overlay_r = Rect::new(x, y, w, h);
                scene.with_hits_inert(|scene| {
                    scene.fill_rect(overlay_r, pal.amber_bg.faded(collapse_t), R_CARD);
                });
                y += h;
            } else {
                y = render_tool_row(scene, pal, measurer, step, x, y, w, opened, expandable, now_ms, row_h, running_elapsed);
                let shown = if step.changed.is_none() {
                    fold.revealed(FoldKey::Step(step.node_id), opened, now_ms)
                } else {
                    0.0
                };
                if shown > 0.0 {
                    let top = y;
                    let narrow = scene.viewport_width() < crate::tokens::NARROW_BREAKPOINT;
                    let coarse = fold.coarse_pointer;
                    let copy_sandbox = step.sandbox.is_some() && !fold.frame_read_only;
                    y = reveal_body(scene, stage, top, shown, opened, |scene| {
                        let mut y = top;
                        let body_text = if !step.output.is_empty() {
                            step.output.as_str()
                        } else {
                            step.live_tail.as_deref().unwrap_or("")
                        };
                        let stopped = step.status.stopped_sentence();
                        let has_body = step.request_preview.is_some() || step.sandbox.is_some() || stopped.is_some() || !body_text.is_empty();
                        if has_body {
                            scene.set_selectable_owner(turn.node_id, (idx + 1) as u32);
                            detail_key(scene, y, step.node_id);
                        }
                        if let Some(sentence) = stopped {
                            y = render_step_sentence(scene, pal, measurer, sentence, x + STEP_CHEVRON_SLOT, y, w - STEP_CHEVRON_SLOT - key_size) + 6.0;
                        }
                        if let Some(sandbox) = &step.sandbox {
                            y = render_sandbox_row(scene, pal, measurer, sandbox, x + STEP_CHEVRON_SLOT, y, w - STEP_CHEVRON_SLOT - key_size);
                        }
                        if let Some(preview) = &step.request_preview {
                            let expand_key = format!("step:{}", step.node_id);
                            let expanded = fold.expanded_previews.contains(&expand_key);
                            let box_w = w - STEP_CHEVRON_SLOT - key_size;
                            let layout = layout_preview_box(pal, measurer, preview, box_w, narrow, expanded);
                            y = render_preview_box(scene, pal, measurer, &layout, pal.well, x + STEP_CHEVRON_SLOT, y + 2.0, box_w, &expand_key, narrow) + 6.0;
                        }
                        if !body_text.is_empty() {
                            let detail = format!("{}:{}", turn.node_id, step.node_id);
                            y = render_tool_output(scene, pal, measurer, body_text, step.tool == "bash",
                                x + STEP_CHEVRON_SLOT, y, w - STEP_CHEVRON_SLOT - key_size, Some(&detail), key_size.max(20.0), 14);
                        }
                        if copy_sandbox {
                            let copy = ButtonSpec::new(ButtonKind::Ghost.style(), "Copy details");
                            let r = Rect::new(x + STEP_CHEVRON_SLOT, y + if coarse { 8.0 } else { 0.0 }, copy.width(measurer), 28.0);
                            copy.render(scene, pal, measurer, r, Some(ButtonHit {
                                target: Some(button_target(r, coarse)),
                                ..ButtonHit::new("sandbox:copy_details", step.node_id.to_string())
                            }));
                            y = r.bottom() + if coarse { 8.0 } else { 6.0 };
                        }
                        y
                    })
                    .0;
                } else if step.changed.is_none() {
                    y = render_live_tool_tail(scene, pal, measurer, turn, step, x, y, w, fold, now_ms, stage);
                }
            }
        }
        TurnBlock::Summary { node_id, text, tokens, handoff } => {
            let row = SummaryRow { node_id: *node_id, text, tokens: *tokens, handoff: handoff.as_ref() };
            y = render_summary_row(scene, pal, measurer, &row, x, y, w, opened, row_h);
            let shown = fold.revealed(FoldKey::Step(*node_id), opened, now_ms);
            if shown > 0.0 {
                let top = y;
                y = reveal_body(scene, stage, top, shown, opened, |scene| {
                    scene.set_selectable_owner(turn.node_id, (idx + 1) as u32);
                    crate::prose::render(scene, pal, measurer, text, x + STEP_CHEVRON_SLOT, top + 2.0, (w - STEP_CHEVRON_SLOT).min(PROSE_MAX_W), None, crate::prose::Surface::Stream) + 6.0
                })
                .0;
            }
        }
        _ => {}
    }
    y
}

/// Paints a reply block and marks it for `Copy message` and `Rewind to here…`.
#[allow(clippy::too_many_arguments)]
fn render_reply(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    (turn, block): (i64, usize),
    text: &str,
    x: f32,
    y: f32,
    w: f32,
    caret: Option<f32>,
) -> f32 {
    let z = scene.hit_count();
    let bottom = crate::prose::render(scene, pal, measurer, text, x, y, w, caret, crate::prose::Surface::Stream);
    scene.push_context(Rect::new(x, y, w, bottom - y), vf_gpui::scene::ContextKind::Message, format!("{turn}:{block}"), z);
    bottom
}

struct SummaryRow<'a> {
    node_id: i64,
    text: &'a str,
    tokens: Option<(u64, u64)>,
    handoff: Option<&'a HandoffRow>,
}

/// The row of a summary: its first line, the context a hand off left, and the whole text when
/// opened. A requested hand off shows `Writing handoff` here, or why it failed with `Retry`.
#[allow(clippy::too_many_arguments)]
fn render_summary_row(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    summary: &SummaryRow<'_>,
    axis_x: f32,
    y: f32,
    axis_w: f32,
    expanded: bool,
    row_h: f32,
) -> f32 {
    let mut line = StepRow::new(axis_x, y, axis_w, row_h);
    let ui_tm = TypeRole::Ui.metrics();
    let title = |line: &mut StepRow, scene: &mut SceneBuilder, text: &str| {
        let room = line.room();
        line.text(scene, measurer, text, pal.fg1, ui_tm, FontWeight::Medium, room, STEP_GAP);
    };
    // The secondary text on the left, in whatever room the right cluster left.
    let detail = |line: &mut StepRow, scene: &mut SceneBuilder, text: &str| {
        let avail = line.room();
        if avail > STEP_MIN_TEXT {
            let shown = truncate_end(measurer, text, ui_tm.size, false, FontWeight::Regular, avail);
            line.text(scene, measurer, &shown, pal.fg2, ui_tm, FontWeight::Regular, avail, 0.0);
        }
    };
    match summary.handoff {
        Some(HandoffRow::Writing) => {
            line.chevron(scene, pal, None);
            line.icon(scene, IconId::Handoff, STEP_ICON, pal.fg2);
            title(&mut line, scene, "Writing handoff");
            return line.row.bottom();
        }
        Some(HandoffRow::Failed(reason)) => {
            line.chevron(scene, pal, None);
            line.icon(scene, IconId::Warning, STEP_ICON, pal.amber);
            title(&mut line, scene, "Hand off failed");
            let retry_w = measurer.measure_width("Retry", ui_tm.size, false, FontWeight::Regular) + 16.0;
            let retry = line.take_right(retry_w).centered(retry_w, 22.0);
            crate::ui::button(scene, pal, retry, ButtonKind::Ghost.style().compact().link_ink(), "Retry", ButtonHit::new("composer:handoff_now", ""));
            detail(&mut line, scene, reason);
            return line.row.bottom();
        }
        None => {}
    }
    line.chevron(scene, pal, Some(expanded));
    line.icon(scene, IconId::Handoff, STEP_ICON, pal.fg2);
    title(&mut line, scene, "Summary");
    if let Some((before, after)) = summary.tokens {
        let drop = format!("{} → {}", crate::composer::format_tokens(before), crate::composer::format_tokens(after));
        let mono = TypeRole::mono_meta();
        if line.room() - measurer.measure_width(&drop, mono.size, mono.mono, FontWeight::Regular) > STEP_MIN_TEXT {
            line.right_text(scene, measurer, &drop, pal.fg3, mono);
        }
    }
    // Opened, the whole text shows below, so the row does not repeat its first line.
    if !expanded {
        detail(&mut line, scene, &crate::bridge::plain_preview_line(summary.text));
    }
    hit(scene, line.row, "turn:toggle_step", summary.node_id.to_string());
    line.row.bottom()
}

/// The viewport a step body may fill before its reveal jumps to the end.
fn scene_stage(scene: &SceneBuilder) -> Rect {
    Rect::new(0.0, 0.0, scene.viewport_width(), scene.viewport_height())
}

/// The steps of an open work row in time order, on a thin rail.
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
    let x0 = axis_x + STEP_CHEVRON_SLOT;
    let w = axis_w - STEP_CHEVRON_SLOT;
    let mut y = top;
    for &i in items {
        y = render_step(scene, pal, measurer, turn, i, x0, y, w, fold, now_ms);
    }
    let rail_h = y - 6.0 - (top + 2.0);
    if rail_h > 0.0 {
        let x = axis_x + 5.5;
        scene.line(x, top + 2.0, x, top + 2.0 + rail_h, pal.line, crate::tokens::TREE_GUIDE_STROKE);
    }
    y
}

/// The `+A −D` labels of a change, from left to right. A zero count has no label.
fn change_count_labels(pal: &Palette2026, added: usize, removed: usize) -> Vec<(String, vf_gpui::theme::Color)> {
    [(added, '+', pal.green), (removed, '−', pal.red)]
        .into_iter()
        .filter(|(n, ..)| *n > 0)
        .map(|(n, sign, color)| (format!("{sign}{n}"), color))
        .collect()
}

/// Width of the `+A −D` labels of a change.
fn change_counts_width(pal: &Palette2026, measurer: &dyn TextMeasurer, added: usize, removed: usize) -> f32 {
    let tm = TypeRole::Mono.metrics();
    let labels = change_count_labels(pal, added, removed);
    let gaps = labels.len().saturating_sub(1) as f32 * CHANGE_COUNT_GAP;
    labels.iter().map(|(text, _)| measurer.measure_width(text, tm.size, tm.mono, FontWeight::Regular)).sum::<f32>() + gaps
}

/// Draws `+A −D` from the left edge of `slot`, centered on its height.
fn draw_change_counts(scene: &mut SceneBuilder, pal: &Palette2026, measurer: &dyn TextMeasurer, added: usize, removed: usize, slot: Rect) {
    let tm = TypeRole::Mono.metrics();
    let mut x = slot.x;
    for (text, color) in change_count_labels(pal, added, removed) {
        let w = measurer.measure_width(&text, tm.size, tm.mono, FontWeight::Regular);
        label_in(scene, Rect::new(x, slot.y, slot.right() - x, slot.h), text, color, tm, FontWeight::Regular, TextAlign::Left);
        x += w + CHANGE_COUNT_GAP;
    }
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
    row_h: f32,
) -> f32 {
    let mut line = StepRow::new(axis_x, y, axis_w, row_h);
    let row = line.row;
    let payload = format!("{turn_node}:{}", seg.ordinal);
    let hit_id = format!("turn:toggle_work:{payload}");
    let motion = scene.motion(&hit_id);
    scene.mark_hit_styled(&hit_id);
    if motion.hover > 0.0 {
        scene.fill_rect(row, pal.hover.faded(motion.hover), R_CHIP);
    }
    let ui_tm = TypeRole::Ui.metrics();
    let mono_tm = TypeRole::Mono.metrics();
    let meta_tm = TypeRole::Meta.metrics();
    line.chevron(scene, pal, Some(opened));
    line.icon(scene, IconId::Steps, STEP_ICON, pal.fg2);
    let room = line.room();
    line.text(scene, measurer, &seg.steps.to_string(), pal.fg2, ui_tm, FontWeight::Regular, room, STEP_PAIR_GAP);
    let room = line.room();
    line.text(scene, measurer, "steps", pal.fg2, ui_tm, FontWeight::Regular, room, STEP_GAP);

    // Right side, from the edge inward: failures, then the change pill. The turn's receipt
    // carries its time.
    if seg.failed > 0 {
        // A count above one sits right of the mark as a tight pair.
        let count = (seg.failed > 1).then(|| seg.failed.to_string());
        let count_w = count.as_deref().map_or(0.0, |n| measurer.measure_width(n, meta_tm.size, meta_tm.mono, FontWeight::Regular) + STEP_PAIR_GAP);
        let pair = line.take_right(FAIL_MARK + count_w);
        scene.icon(IconId::X, Rect::new(pair.x, line.cy - FAIL_MARK * 0.5, FAIL_MARK, FAIL_MARK), pal.red, ICON_STROKE);
        if let Some(n) = count {
            label_in(scene, pair, n, pal.red, meta_tm, FontWeight::Regular, TextAlign::Right);
        }
    }
    let mut pill: Option<(Rect, String)> = None;
    if seg.added > 0 || seg.removed > 0 {
        let path = seg.first_changed_path.clone().unwrap_or_default();
        let pill_id = format!("topbar:changes:{path}");
        let pm = scene.motion(&pill_id);
        scene.mark_hit_styled(&pill_id);
        let counts_w = change_counts_width(pal, measurer, seg.added, seg.removed);
        let rect = line.take_right(counts_w + CHANGE_PILL_PAD_X * 2.0).centered(counts_w + CHANGE_PILL_PAD_X * 2.0, CHANGE_PILL_H);
        // Paint the hover fill under the text.
        if pm.hover > 0.0 {
            scene.fill_rect(rect, pal.hover.faded(pm.hover), R_CHIP);
        }
        draw_change_counts(scene, pal, measurer, seg.added, seg.removed, Rect::new(rect.x + CHANGE_PILL_PAD_X, row.y, counts_w, row.h));
        pill = Some((rect, path));
    }
    if let Some((tool, arg)) = current {
        let avail = line.room();
        if avail > STEP_MIN_TEXT {
            let shown_tool = truncate_end(measurer, tool, ui_tm.size, false, FontWeight::Regular, avail);
            line.text(scene, measurer, &shown_tool, pal.fg3, ui_tm, FontWeight::Regular, avail, STEP_GAP);
            let avail = line.room();
            if !arg.is_empty() && avail > STEP_MIN_TEXT {
                let shown = truncate_end(measurer, arg, mono_tm.size, mono_tm.mono, FontWeight::Regular, avail);
                line.text(scene, measurer, &shown, pal.fg3, mono_tm, FontWeight::Regular, avail, 0.0);
            }
        }
    }
    hit(scene, row, "turn:toggle_work", payload);
    if let Some((rect, path)) = pill {
        hit(scene, rect, "topbar:changes", path);
    }
    row.bottom()
}


fn render_tool_images(
    scene: &mut SceneBuilder, pal: &Palette2026, measurer: &dyn TextMeasurer,
    block: &ToolImageBlock, axis: Rect, narrow: bool,
) -> f32 {
    const GAP: f32 = 6.0;
    const MAX_EDGE: f32 = 320.0;
    let images = &block.images;
    let shown = images.len().min(4);
    let columns = if narrow { shown.min(2) } else { shown };
    let side = ((axis.w - GAP * (columns - 1) as f32) / columns as f32).min(MAX_EDGE);
    let mut bottom = axis.y;
    for (idx, image) in images.iter().take(shown).enumerate() {
        let rect = if shown == 1 {
            let [w, h] = image.size.filter(|[w, h]| *w > 0 && *h > 0).unwrap_or([320, 320]).map(|v| v as f32);
            let scale = (axis.w / w).min(MAX_EDGE / h).min(1.0);
            Rect::new(axis.x, axis.y, w * scale, h * scale)
        } else {
            Rect::new(axis.x + (idx % columns) as f32 * (side + GAP),
                axis.y + (idx / columns) as f32 * (side + GAP), side, side)
        };
        let overflow = (idx == 3 && images.len() > shown).then(|| images.len() - shown);
        let tip = crate::lightbox::tooltip_caption(measurer, &image.viewer_item());
        let hit = ButtonHit::new("viewer:open", format!("{}:{idx}", block.call_node_id)).tip(&tip, None);
        crate::ui::media::framed_thumb_contain(scene, pal, measurer, rect, &image.content_hash, overflow, hit);
        bottom = rect.bottom();
    }
    let size = images[0].size.filter(|[w, h]| *w > 0 && *h > 0)
        .filter(|size| images.iter().all(|image| image.size == Some(*size)));
    let items = [block.duration_ms.map(format_duration_ms),
        (images.len() > 1).then(|| format!("{} images", images.len())),
        size.map(|[w, h]| format!("{w}×{h}"))];
    if items.iter().all(Option::is_none) { return bottom; }
    let tm = TypeRole::mono_meta();
    meta_row(scene, measurer, Rect::new(axis.x, bottom + GAP, axis.w, tm.line_height), tm,
        items.iter().flatten().map(|item| (item, pal.fg3)), MetaOverflow::Omit, false, FontWeight::Regular);
    bottom + GAP + tm.line_height
}

/// The receipt line under a finished turn. Returns its bottom, or the old position if empty.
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
    coarse: bool,
    alpha: f32,
) -> f32 {
    let items = receipt.items(narrow);
    if items.is_empty() {
        return y - RECEIPT_GAP;
    }
    let tm = TypeRole::mono_meta();
    let id = format!("turn:details:{turn_node}");
    let color = if scene.motion(&id).hover > 0.0 { pal.fg2 } else { pal.fg3 };
    let right = meta_row(
        scene, measurer, Rect::new(axis_x, y, axis_w, tm.line_height), tm,
        items.iter().map(|item| (item, color.faded(alpha))), MetaOverflow::Omit, false, FontWeight::Regular,
    );
    let h = if coarse { 44.0 } else { tm.line_height };
    let line = Rect::new(axis_x, y - if coarse { RECEIPT_GAP } else { 0.0 }, (right - axis_x).max(44.0), h);
    crate::ui::hit_with_tooltip(scene, line, "turn:details", turn_node.to_string(), "Details", Some("i"));
    y + tm.line_height
}

pub(crate) fn tool_icon(tool: &str) -> IconId {
    match tool {
        "read" | "memory_read" => IconId::Eye,
        "bash" | "job_start" => IconId::Terminal,
        "job_wait" => IconId::Clock,
        "edit" | "memory_write" => IconId::Pencil,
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
    row_h: f32,
    running_elapsed_ms: Option<u64>,
) -> f32 {
    let mut line = StepRow::new(axis_x, y, axis_w, row_h);
    let row = line.row;
    let ui_tm = TypeRole::Ui.metrics();
    let mono_tm = TypeRole::Mono.metrics();
    let meta_tm = TypeRole::mono_meta();
    line.chevron(scene, pal, expandable.then_some(expanded));
    let icon_col = if step.status == ToolStatus::Failed { pal.red } else { pal.fg2 };
    line.icon(scene, tool_icon(&step.tool), STEP_ICON, icon_col);
    if step.tool != "job_wait" {
        let room = line.room();
        let tool_label = if step.tool.is_empty() { "tool" } else { &step.tool };
        line.text(scene, measurer, tool_label, pal.fg1, ui_tm, FontWeight::Medium, room, STEP_GAP);
    }

    // Right status: spinner while running, the failure mark, the changed lines, then the time.
    let plugin_button = step.plugin_page.as_ref().map(|page| (line.take_right(STEP_KEY), page));
    if let Some(ms) = step.duration_ms {
        let elapsed = if step.tool == "job_wait" && step.status == ToolStatus::Running {
            crate::proc_popover::elapsed_text(ms)
        } else {
            format_duration_ms(ms)
        };
        line.right_text(scene, measurer, &elapsed, pal.fg3, meta_tm);
    }
    // The sandbox takes the failure mark over, with the outcome as its tooltip.
    let (fail_icon, fail_tip) = match step.sandbox {
        Some(SandboxRow::PolicyDenied { .. }) => (IconId::Shield, "Blocked by sandbox"),
        Some(SandboxRow::Failure { .. }) => (IconId::X, "Sandbox failed"),
        None => (IconId::X, ""),
    };
    let (mut fail_rect, mut stopped) = (None, None);
    let status_mark = |line: &mut StepRow, scene: &mut SceneBuilder, id: IconId| {
        let r = line.take_right(STATUS_MARK).centered(STATUS_MARK, STATUS_MARK);
        scene.icon(id, r, pal.fg3, ICON_STROKE);
        r
    };
    let plan_blocked_rect = step.policy_blocked.then(|| status_mark(&mut line, scene, IconId::Eye));
    let rule_shield_rect = step.approved_by_rule.as_ref().map(|_| status_mark(&mut line, scene, IconId::ShieldCheck));
    let allowed_rect = (step.sandbox_allowed_once && step.approved_by_rule.is_none())
        .then(|| status_mark(&mut line, scene, IconId::ShieldCheck));
    if let Some(change) = &step.changed
        && (change.added > 0 || change.removed > 0)
    {
        let slot = line.take_right(change_counts_width(pal, measurer, change.added, change.removed));
        draw_change_counts(scene, pal, measurer, change.added, change.removed, slot);
    }
    match step.status {
        ToolStatus::Streaming { arg_bytes } => {
            use crate::ui::status::{STATUS_DOT_W, StatusDot, status_dot};
            let r = line.take_right(STATUS_MARK).centered(STATUS_MARK, STATUS_MARK);
            status_dot(scene, pal, r.x + (STATUS_MARK - STATUS_DOT_W) * 0.5, line.cy, StatusDot::Active);
            if arg_bytes >= 64 {
                let size = crate::ui::format_bytes(arg_bytes);
                line.right_text(scene, measurer, &size, pal.fg3, meta_tm);
            }
        }
        ToolStatus::Queued => {
            use crate::ui::status::{STATUS_DOT_W, StatusDot, status_dot};
            let r = line.take_right(STATUS_MARK).centered(STATUS_MARK, STATUS_MARK);
            status_dot(scene, pal, r.x + (STATUS_MARK - STATUS_DOT_W) * 0.5, line.cy, StatusDot::Inactive);
        }
        ToolStatus::Running if step.tool == "job_wait" => {}
        ToolStatus::Running => {
            let slot = line.take_right(STATUS_MARK);
            let phase = ((now_ms as f32 / 900.0) * 360.0) % 360.0;
            scene.spinner(slot.x + slot.w * 0.5, line.cy, 4.5, pal.activity, phase);
            if let Some(ms) = running_elapsed_ms {
                let elapsed = crate::proc_popover::elapsed_text(ms);
                line.right_text(scene, measurer, &elapsed, pal.fg3, meta_tm);
            }
        }
        ToolStatus::Failed => {
            let r = line.take_right(FAIL_MARK).centered(FAIL_MARK, FAIL_MARK);
            scene.icon(fail_icon, r, pal.red, ICON_STROKE);
            fail_rect = step.sandbox.is_some().then_some(r);
        }
        ToolStatus::Unknown | ToolStatus::Skipped => {
            use crate::ui::status::{STATUS_DOT_W, status_dot};
            let r = line.take_right(STATUS_MARK).centered(STATUS_MARK, STATUS_MARK);
            if let Some((dot, tip)) = step.status.stopped_mark() {
                status_dot(scene, pal, r.x + (STATUS_MARK - STATUS_DOT_W) * 0.5, line.cy, dot);
                let action = if step.status == ToolStatus::Unknown { "step:unknown" } else { "step:skipped" };
                stopped = Some((r, action, tip));
            }
        }
        ToolStatus::Done => {}
    }
    if !step.summary.is_empty() {
        let avail = line.room();
        if avail > STEP_MIN_TEXT {
            let shown = truncate_end(measurer, &step.summary, mono_tm.size, mono_tm.mono, FontWeight::Regular, avail);
            let summary_col = if matches!(step.status, ToolStatus::Streaming { .. }) { pal.fg3 } else { pal.fg2 };
            line.text(scene, measurer, &shown, summary_col, mono_tm, FontWeight::Regular, avail, 0.0);
        }
    }
    if let Some(change) = &step.changed {
        hit(scene, row, "topbar:changes", &change.path);
    } else if expandable {
        hit(scene, row, "turn:toggle_step", step.node_id.to_string());
    }
    if let Some((rect, page)) = plugin_button {
        crate::ui::icon_button(scene, pal, rect, crate::ui::ButtonKind::Ghost.style().compact(), IconId::External,
            // The compact face is smaller than the row, so the key's whole slot takes the press.
            crate::ui::ButtonHit { target: Some(rect), ..crate::ui::ButtonHit::new("view:page", page) }, ("Open plugin receipts", None));
    }
    for (rect, action, tip) in [
        plan_blocked_rect.map(|rect| (rect, "step:plan_blocked", "Blocked in Plan")),
        fail_rect.map(|rect| (rect, "step:sandbox", fail_tip)),
        allowed_rect.map(|rect| (rect, "step:allowed_once", "Allowed once")),
        stopped,
    ].into_iter().flatten() {
        crate::ui::inert_with_tooltip(scene, rect, &format!("{action}:{}", step.node_id), action, tip);
    }
    if let (Some(shield_r), Some(rule)) = (rule_shield_rect, &step.approved_by_rule) {
        crate::ui::hit_with_tooltip(scene, shield_r, "composer:perm_menu", "", rule.clone(), None);
    }
    row.bottom()
}

/// The hit target of a 28 px button, 44 px high for touch.
fn button_target(r: Rect, coarse: bool) -> Rect {
    if coarse { Rect::new(r.x, r.y - 8.0, r.w, 44.0) } else { r }
}

/// A sentence that explains an open step.
fn render_step_sentence(
    scene: &mut SceneBuilder, pal: &Palette2026, measurer: &dyn TextMeasurer, sentence: &str, x: f32, mut y: f32, w: f32,
) -> f32 {
    let tm = TypeRole::Ui.metrics();
    for line in measurer.wrap_lines(sentence, w, tm.size, false, FontWeight::Regular) {
        crate::ui::label(scene, x, y, line, pal.fg1, tm, FontWeight::Regular, w);
        y += tm.line_height;
    }
    y
}

/// What the sandbox did, above the output of an open step.
fn render_sandbox_row(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    row: &SandboxRow,
    x: f32,
    mut y: f32,
    w: f32,
) -> f32 {
    let (mono_tm, meta_tm) = (TypeRole::Mono.metrics(), TypeRole::Meta.metrics());
    let (SandboxRow::PolicyDenied { sentence, .. } | SandboxRow::Failure { sentence }) = row;
    y = render_step_sentence(scene, pal, measurer, sentence, x, y, w);
    if let SandboxRow::PolicyDenied { path, protected, policy_line, .. } = row {
        if let Some(path) = path {
            let tag_w = if *protected { measurer.measure_width(PROTECTED, meta_tm.size, false, FontWeight::Regular) } else { 0.0 };
            let path_w = w - if *protected { tag_w + 8.0 } else { 0.0 };
            let shown = crate::perm_rules::truncate_middle(measurer, path, mono_tm.size, mono_tm.mono, FontWeight::Regular, path_w);
            crate::ui::label(scene, x, y, shown, pal.fg2, mono_tm, FontWeight::Regular, path_w);
            if *protected {
                label_in(scene, Rect::new(x + w - tag_w - 2.0, y, tag_w + 2.0, mono_tm.line_height), PROTECTED, pal.red, meta_tm, FontWeight::Regular, TextAlign::Right);
            }
            y += mono_tm.line_height;
        }
        for line in measurer.wrap_lines(policy_line, w, meta_tm.size, false, FontWeight::Regular) {
            crate::ui::label(scene, x, y, line, pal.fg2, meta_tm, FontWeight::Regular, w);
            y += meta_tm.line_height;
        }
    }
    y + 6.0
}

/// Marks a path the sandbox policy protects, such as a key folder.
const PROTECTED: &str = "protected";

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
    detail: Option<&str>,
    note_h: f32,
    max_lines: usize,
) -> f32 {
    let mono_tm = TypeRole::Mono.metrics();
    let lines: Vec<&str> = output.lines().collect();
    let hidden = lines.len().saturating_sub(max_lines);
    let shown: &[&str] = if tail { &lines[hidden..] } else { &lines[..lines.len() - hidden] };
    let note = (hidden > 0).then(|| if tail { format!("{hidden} earlier lines") } else { format!("{hidden} more lines") });
    let note_h = if note.is_some() { note_h } else { 0.0 };
    let meta_tm = TypeRole::Meta.metrics();
    let note_y_offset = (note_h - meta_tm.line_height) * 0.5;
    let h = 12.0 + (shown.len().max(1) as f32) * 20.0 + note_h;
    let card = Rect::new(x, y + 2.0, w, h);
    scene.fill_rect(card, pal.well, R_CHIP);
    scene.stroke_rect(card, pal.line, HAIRLINE, R_CHIP, false);
    scene.push_clip(card.inset(1.0, 1.0));
    let mut ly = card.y + 6.0;
    if tail && let Some(n) = &note {
        scene.text(card.x + WELL_PAD_X, ly + note_y_offset, n, pal.fg3, meta_tm.size, meta_tm.line_height, false, FontWeight::Regular, false, None);
        if let Some(id) = detail { hit(scene, Rect::new(card.x + WELL_PAD_X, ly, w - WELL_PAD_X * 2.0, note_h), "turn:details", id); }
        ly += note_h;
    }
    let start = scene.selectable_len();
    for line in shown {
        let line_start = scene.selectable_len();
        let clipped = truncate_end(measurer, line, mono_tm.size, true, FontWeight::Regular, w - WELL_PAD_X * 2.0);
        scene.selectable_text(Rect::new(card.x + WELL_PAD_X, ly, 0.0, mono_tm.line_height), &clipped,
            pal.fg2, measurer, mono_tm, FontWeight::Regular, false, None);
        scene.selectable_break(line_start, SpanBreak::Line);
        ly += 20.0;
    }
    scene.selectable_break(start, SpanBreak::Block);
    if !tail && let Some(n) = &note {
        scene.text(card.x + WELL_PAD_X, ly + note_y_offset, n, pal.fg3, meta_tm.size, meta_tm.line_height, false, FontWeight::Regular, false, None);
        if let Some(id) = detail { hit(scene, Rect::new(card.x + WELL_PAD_X, ly, w - WELL_PAD_X * 2.0, note_h), "turn:details", id); }
    }
    scene.pop_clip();
    card.bottom() + 6.0
}

#[allow(clippy::too_many_arguments)]
fn render_live_tool_tail(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    turn: &StreamTurn,
    step: &ToolStep,
    x: f32,
    y: f32,
    w: f32,
    fold: &mut StreamFold,
    now_ms: u64,
    stage: Rect,
) -> f32 {
    let Some((tail_text, shown, open)) = fold.update_live_tool_tail(step, now_ms) else {
        return y;
    };
    let key_size = if fold.coarse_pointer { 44.0 } else { 20.0 };
    let detail = format!("{}:{}", turn.node_id, step.node_id);
    let top = y;
    let (bottom, settle) = reveal_body(scene, stage, top, shown, open, |scene| {
        render_tool_output(
            scene,
            pal,
            measurer,
            &tail_text,
            true,
            x + STEP_CHEVRON_SLOT,
            top,
            w - STEP_CHEVRON_SLOT - key_size,
            Some(&detail),
            key_size.max(20.0),
            5,
        )
    });
    if settle {
        fold.settle(FoldKey::LiveTail(step.node_id));
    }
    bottom
}

fn fill_prompt_card(scene: &mut SceneBuilder, card: Rect, pal: &Palette2026) {
    scene.fill_rect(card, pal.bg2, R_CARD);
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

    let head = Rect::new(x, y, w, COMMAND_HEAD_H);
    let tail_h = state.height_at(now_ms, reduced);
    let card = Rect::new(x, y, w, head.h + tail_h);
    scene.fill_rect(card, pal.bg1, R_CARD);
    if tail_h > 0.01 {
        let inset = Rect::new(x + 1.0, head.bottom(), w - 2.0, (tail_h - 1.0).max(0.0));
        if inset.h > 0.0 {
            scene.push_clip(inset);
            scene.fill_rect(inset, pal.well, 0.0);
            let line_bottom = if state.expanded { state.offset_from_bottom } else { 0.0 };
            let text_top = card.bottom() - 6.0 - (tail.len() as f32) * 20.0 + line_bottom;
            let lines_to_draw = if state.expanded {
                max_lines + (line_bottom / 20.0).ceil() as usize
            } else {
                ((tail_h - 12.0).max(0.0) / 20.0).ceil() as usize
            };
            let first = tail.len().saturating_sub(lines_to_draw);
            let start = scene.selectable_len();
            let tm = TypeRole::Mono.metrics();
            for (idx, line) in tail.iter().enumerate().skip(first) {
                let ly = text_top + idx as f32 * tm.line_height;
                if ly + tm.line_height > inset.y && ly < inset.bottom() {
                    let clipped = truncate_end(measurer, line, tm.size, true, FontWeight::Regular, w - WELL_PAD_X * 2.0);
                    let line_start = scene.selectable_len();
                    scene.selectable_text(Rect::new(x + WELL_PAD_X, ly, 0.0, tm.line_height), &clipped,
                        pal.fg2, measurer, tm, FontWeight::Regular, false, Some(w - WELL_PAD_X * 2.0));
                    scene.selectable_break(line_start, SpanBreak::Line);
                }
            }
            scene.selectable_break(start, SpanBreak::Block);
            if state.expanded {
                let fade = 16.0_f32.min(inset.h * 0.5);
                let well = pal.well_on(pal.bg1);
                if state.scroll_max - state.offset_from_bottom > 0.5 {
                    scene.gradient_fill(Rect::new(inset.x, inset.y, inset.w, fade), well, well.faded(0.0));
                }
                if state.offset_from_bottom > 0.5 {
                    scene.gradient_fill(Rect::new(inset.x, inset.bottom() - fade, inset.w, fade), well.faded(0.0), well);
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
        scene.line(x, head.bottom(), head.right(), head.bottom(), pal.line, HAIRLINE);
    }
    scene.stroke_rect(card, pal.line, HAIRLINE, R_CARD, false);

    let mut hdr = CommandCardHead::new(head);
    if !tail.is_empty() {
        hit(scene, head, "proc:toggle_output", call_node_id.to_string());
        let arrow = if state.expanded { IconId::ChevDown } else { IconId::ChevRight };
        hdr.take_chevron(scene, pal, arrow);
    }
    if running && !read_only {
        let (sw, sh) = if fold.coarse_pointer { (44.0, COMMAND_HEAD_H) } else { (24.0, 24.0) };
        let slot = hdr.take_right(sw);
        let stop = slot.centered(sw, sh);
        crate::proc_popover::stop_button(scene, pal, stop, "proc:stop", &job.id);
    }

    let meta_tm = TypeRole::Meta.metrics();
    hdr.take_elapsed(scene, pal, measurer, elapsed);
    let (status_icon, status_text, status_color) = match job.status {
        JobStatus::Running => {
            let slot = hdr.take_right(6.0);
            scene.fill_rect(slot.centered(6.0, 6.0), pal.activity, crate::tokens::capsule_radius(6.0));
            (None, String::new(), pal.activity)
        }
        JobStatus::Exited { exit_code: Some(0) } => (Some(IconId::Check), String::new(), pal.green),
        JobStatus::Exited { exit_code: Some(code) } => (Some(IconId::X), format!("exited {code}"), pal.red),
        JobStatus::Exited { exit_code: None } => (Some(IconId::X), "terminated".to_owned(), pal.red),
        JobStatus::Stopped => (None, "stopped".to_owned(), pal.fg3),
        JobStatus::Lost => (None, "ended".to_owned(), pal.fg3),
    };
    let status_w = if status_text.is_empty() { 0.0 } else { measurer.measure_width(&status_text, meta_tm.size, false, FontWeight::Regular) };
    let icon_w = if status_icon.is_some() { if status_text.is_empty() { 12.0 } else { 16.0 } } else { 0.0 };
    if status_w + icon_w > 0.0 {
        let slot = hdr.take_right(icon_w + status_w);
        if let Some(icon) = status_icon {
            scene.icon(icon, Rect::new(slot.x, hdr.cy - 6.0, 12.0, 12.0), status_color, ICON_STROKE);
        }
        if !status_text.is_empty() {
            let text_r = Rect::new(slot.x + icon_w, slot.y, status_w, slot.h);
            label_in(scene, text_r, status_text, status_color, meta_tm, FontWeight::Regular, TextAlign::Left);
            if job.status == JobStatus::Lost {
                let rect = Rect::new(text_r.x - 3.0, y + 6.0, status_w + 6.0, 24.0);
                crate::ui::inert_with_tooltip(scene, rect, &format!("proc:lost:{call_node_id}"), "proc:lost", "The harness restarted");
            }
        }
    }
    hdr.finish(scene, pal, measurer, cmd);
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
                historical: false,
                mention_read_only: false,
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
            let head_h = COMMAND_HEAD_H;
            let tail_h = if tail.is_empty() { 0.0 } else { 12.0 + (tail.len() as f32) * 20.0 };
            let head = Rect::new(x, y, w, head_h);
            let card = Rect::new(x, y, w, head_h + tail_h);
            scene.fill_rect(card, pal.bg1, R_CARD);
            scene.stroke_rect(card, pal.line, HAIRLINE, R_CARD, false);

            let mut hdr = CommandCardHead::new(head);
            hdr.take_chevron(scene, pal, IconId::ChevRight);
            hdr.take_elapsed(scene, pal, measurer, elapsed);
            if let Some(passed) = passed_label {
                let passed_tm = TypeRole::Meta.metrics();
                let pw = measurer.measure_width(passed, passed_tm.size, false, FontWeight::Regular);
                let slot = hdr.take_right(16.0 + pw);
                scene.icon(IconId::Check, Rect::new(slot.x, hdr.cy - 6.0, 12.0, 12.0), pal.green, ICON_STROKE);
                label_in(scene, Rect::new(slot.x + 16.0, slot.y, pw, slot.h), passed, pal.green, passed_tm, FontWeight::Regular, TextAlign::Left);
            } else if *running {
                let slot = hdr.take_right(12.0);
                let phase = ((now_ms as f32 / 900.0) * 360.0) % 360.0;
                scene.spinner(slot.x + 6.0, hdr.cy, 4.5, pal.activity, phase);
            }
            hdr.finish(scene, pal, measurer, cmd);

            if tail_h > 0.0 {
                let tail_r = Rect::new(card.x + 1.0, card.y + head_h, card.w - 2.0, tail_h - 1.0);
                scene.fill_rect(tail_r, pal.well, 0.0);
                scene.line(card.x, card.y + head_h, card.right(), card.y + head_h, pal.line, HAIRLINE);
                let start = scene.selectable_len();
                for (idx, line) in tail.iter().take(5).enumerate() {
                    let line_start = scene.selectable_len();
                    let ly = card.y + head_h + 6.0 + (idx as f32) * 20.0;
                    let clipped = truncate_end(measurer, line, mono_tm.size, true, FontWeight::Regular, w - WELL_PAD_X * 2.0);
                    scene.selectable_text(Rect::new(card.x + WELL_PAD_X, ly, 0.0, mono_tm.line_height), &clipped,
                        pal.fg2, measurer, mono_tm, FontWeight::Regular, false, Some(w - WELL_PAD_X * 2.0));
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
            retryable,
        } => {
            let insets = CardInsets::error_recovery();
            let reason_x = insets.title_x(x);
            let reason_w = (x + w - insets.right - reason_x).max(80.0);
            let (summary, detail) = split_error_reason(reason, code);
            let summary_lines = crate::pause_card::wrap_lines(measurer, summary, ui_tm.size, FontWeight::Medium, reason_w, usize::MAX);
            let summary_h = ui_tm.line_height * summary_lines.len().max(1) as f32;
            let code_gap = 8.0;
            let code_w = if code.is_empty() { 0.0 } else { measurer.measure_width(code, meta_tm.size, meta_tm.mono, FontWeight::Regular) };
            let detail_gap = 4.0;
            let mut detail_lines: Vec<String> = Vec::new();
            let mut code_inline_summary = false;
            let mut code_on_own_line = false;
            if !detail.is_empty() {
                let first_w = if code.is_empty() { reason_w } else { (reason_w - code_w - code_gap).max(40.0) };
                detail_lines = wrap_hanging_lines(measurer, detail, first_w, reason_w, meta_tm.size, meta_tm.mono, FontWeight::Regular);
            } else if !code.is_empty() {
                let last_summary_w = summary_lines
                    .last()
                    .map_or(0.0, |line| measurer.measure_width(line, ui_tm.size, false, FontWeight::Medium));
                if last_summary_w + code_gap + code_w <= reason_w {
                    code_inline_summary = true;
                } else {
                    code_on_own_line = true;
                }
            }
            let detail_h = if !detail_lines.is_empty() {
                detail_gap + meta_tm.line_height * detail_lines.len() as f32
            } else if code_on_own_line {
                detail_gap + meta_tm.line_height
            } else {
                0.0
            };
            let text_h = summary_h + detail_h;

            let avail_w = insets.content_w(w).max(80.0);
            let gap = 8.0;
            let icon_ink = pal.fg2;
            let read_only = fold.frame_read_only;
            let mut rows: Vec<Vec<(String, IconId, ButtonKind, bool, ButtonHit, f32)>> = Vec::new();
            if !read_only {
                let buttons = [
                    retryable.then(|| (
                        "Retry",
                        IconId::Retry,
                        ButtonKind::Primary,
                        false,
                        ButtonHit::new("error:retry", turn_node.to_string()),
                    )),
                    Some((
                        "Switch model",
                        IconId::Chip,
                        if *retryable { ButtonKind::Secondary } else { ButtonKind::Primary },
                        true,
                        ButtonHit::new("error:switch_model", ""),
                    )),
                    has_image.then(|| (
                        "Remove image and retry",
                        IconId::Retry,
                        ButtonKind::Secondary,
                        false,
                        ButtonHit::new("error:remove_image_retry", turn_node.to_string()),
                    )),
                    Some((
                        "Edit prompt",
                        IconId::Pencil,
                        ButtonKind::Secondary,
                        false,
                        ButtonHit::new("error:edit_prompt", turn_node.to_string()),
                    )),
                ];
                rows.push(Vec::new());
                let mut row_width = 0.0;
                for (label, icon, kind, chevron, hit) in buttons.into_iter().flatten() {
                    let natural_width = recovery_button(label, icon, kind, chevron, icon_ink).width(measurer);
                    let width = natural_width.min(avail_w);
                    let label = if natural_width > avail_w {
                        let weight = if kind == ButtonKind::Primary { FontWeight::Medium } else { FontWeight::Regular };
                        let chrome = natural_width - measurer.measure_width(label, ui_tm.size, false, weight);
                        truncate_end(measurer, label, ui_tm.size, false, weight, avail_w - chrome)
                    } else {
                        label.to_owned()
                    };
                    if !rows.last().unwrap().is_empty() && row_width + width > avail_w {
                        rows.push(Vec::new());
                        row_width = 0.0;
                    }
                    rows.last_mut().unwrap().push((label, icon, kind, chevron, hit, width));
                    row_width += width + gap;
                }
            }
            let touch = fold.coarse_pointer;
            let btn_gap = 12.0;
            let btn_h = 28.0;
            let buttons_h = if rows.is_empty() {
                0.0
            } else {
                let extra_rows = (rows.len() - 1) as f32;
                let row_step = if touch && extra_rows > 0.0 { 44.0 } else { 36.0 };
                btn_gap + btn_h + extra_rows * row_step
            };
            let card_h = insets.top + text_h + buttons_h + insets.bottom;
            let card = Rect::new(x, y, w, card_h);
            scene.fill_rect(card, pal.red_bg, R_CARD);

            let title_y = card.y + insets.top;
            let title_cy = title_y + ui_tm.line_height * 0.5;
            scene.icon(
                IconId::Warning,
                Rect::new(card.x + insets.left, title_cy - CARD_HEAD_ICON * 0.5, CARD_HEAD_ICON, CARD_HEAD_ICON),
                pal.red,
                ICON_STROKE,
            );
            for (i, line) in summary_lines.iter().enumerate() {
                let ly = title_y + ui_tm.line_height * i as f32;
                label_in(scene, Rect::new(reason_x, ly, reason_w, ui_tm.line_height), line, pal.fg1, ui_tm, FontWeight::Medium, TextAlign::Left);
            }
            if !detail_lines.is_empty() {
                let detail_y = title_y + summary_h + detail_gap;
                if !code.is_empty() {
                    label_in(scene, Rect::new(reason_x, detail_y, code_w + 2.0, meta_tm.line_height), code, pal.fg3, meta_tm, FontWeight::Regular, TextAlign::Left);
                }
                for (i, line) in detail_lines.iter().enumerate() {
                    let lx = if i == 0 && !code.is_empty() { reason_x + code_w + code_gap } else { reason_x };
                    let lw = (reason_x + reason_w - lx).max(40.0);
                    let ly = detail_y + meta_tm.line_height * i as f32;
                    label_in(scene, Rect::new(lx, ly, lw, meta_tm.line_height), line, pal.fg2, meta_tm, FontWeight::Regular, TextAlign::Left);
                }
            } else if code_inline_summary {
                let last_idx = summary_lines.len().saturating_sub(1);
                let last_y = title_y + ui_tm.line_height * last_idx as f32;
                let last_w = summary_lines
                    .last()
                    .map_or(0.0, |line| measurer.measure_width(line, ui_tm.size, false, FontWeight::Medium));
                label_in(
                    scene,
                    Rect::new(reason_x + last_w + code_gap, last_y + 3.0, code_w + 2.0, meta_tm.line_height),
                    code,
                    pal.fg3,
                    meta_tm,
                    FontWeight::Regular,
                    TextAlign::Left,
                );
            } else if code_on_own_line {
                let detail_y = title_y + summary_h + detail_gap;
                label_in(scene, Rect::new(reason_x, detail_y, reason_w, meta_tm.line_height), code, pal.fg3, meta_tm, FontWeight::Regular, TextAlign::Left);
            }

            if !rows.is_empty() {
                let extra_rows = (rows.len() - 1) as f32;
                let row_step = if touch && extra_rows > 0.0 { 44.0 } else { 36.0 };
                let by = title_y + text_h + btn_gap;
                for (idx, row) in rows.into_iter().enumerate() {
                    let row_y = by + (extra_rows - idx as f32) * row_step;
                    let mut bx = card.x + insets.left;
                    for (label, icon, kind, chevron, mut hit, width) in row {
                        let r = Rect::new(bx, row_y, width, btn_h);
                        hit.target = Some(if touch { Rect::new(r.x, r.y - 8.0, r.w, 44.0) } else { r });
                        recovery_button(&label, icon, kind, chevron, icon_ink).render(scene, pal, measurer, r, Some(hit));
                        bx = r.right() + gap;
                    }
                }
            }

            card.bottom()
        }
        StreamCard::Approval {
            approval_id,
            who,
            scope_tags,
            preview,
            reason,
            armed,
            session_rule,
        } => {
            if let Some(cid) = approval_id.split(':').next() {
                fold.approval_collapse.sync(&format!("approval:{cid}"), true, now_ms);
            }
            let expand_key = format!("approval:{approval_id}");
            let expanded = fold.expanded_previews.contains(&expand_key);
            let insets = CardInsets::approval(fold.coarse_pointer);
            let box_w = insets.content_w(w);
            let layout = layout_preview_box(pal, measurer, preview, box_w, narrow, expanded);
            let cmd_h = layout.height;
            let title_tm = TypeRole::Title.metrics();
            let title = format!("{who} wants to run");
            let header_avail = (w - (insets.left + CARD_HEAD_ICON + CARD_HEAD_ICON_GAP) - insets.right).max(60.0);
            let tag_style = BadgeStyle::new(pal.fg2, meta_tm).fill(pal.sel);
            let tags_width = |tags: &[String]| -> f32 {
                if tags.is_empty() { return 0.0; }
                tags.iter().map(|t| badge_width(measurer, t, tag_style)).sum::<f32>()
                    + (tags.len().saturating_sub(1) as f32) * 8.0
            };
            let title_single_w = measurer.measure_width(&title, title_tm.size, false, FontWeight::Medium);
            let all_tags_w = tags_width(scope_tags);
            let fits_one_line = if all_tags_w == 0.0 {
                title_single_w <= header_avail
            } else {
                title_single_w + 8.0 + all_tags_w <= header_avail
            };
            let visible_tags = if fits_one_line { scope_tags.as_slice() } else { scope_tags.get(1..).unwrap_or(&[]) };
            let kept_tags_w = tags_width(visible_tags);
            let title_lines = if fits_one_line {
                vec![title]
            } else {
                let title_max_w = (header_avail - if kept_tags_w > 0.0 { kept_tags_w + 8.0 } else { 0.0 }).max(60.0);
                let wrapped = crate::pause_card::wrap_lines(measurer, &title, title_tm.size, FontWeight::Medium, title_max_w, usize::MAX);
                if wrapped.is_empty() { vec![title] } else { wrapped }
            };
            let header_h = (title_lines.len() as f32 * title_tm.line_height + 10.0).max(30.0);
            let reason_lines = reason.as_deref().map_or_else(Vec::new, |text| measurer.wrap_lines(text, box_w, ui_tm.size, false, FontWeight::Regular));
            let reason_h = if reason_lines.is_empty() { 0.0 } else { reason_lines.len() as f32 * ui_tm.line_height + 6.0 };
            let coarse = fold.coarse_pointer;
            let btn_top_gap = if coarse { 16.0 } else { 12.0 };
            let allow_key = keys.chord("Mod+Enter");
            let style = ButtonKind::Primary.style().disabled(!armed);
            let split_w = if session_rule.is_some() { crate::ui::split_button_tail_width(coarse) } else { 0.0 };
            let keyed = ButtonSpec::new(style, "Allow once").trailing(ButtonTrailing::Keycap(&allow_key));
            // The keycap shows wherever a keyboard is, unless the button would not fit the card.
            let show_keycap = !keys.hide_shortcuts && keyed.width(measurer) + split_w <= box_w;
            let allow = if show_keycap { keyed } else { ButtonSpec::new(style, "Allow once") };
            let allow_w = allow.width(measurer);
            let full_allow_w = allow_w + split_w;
            let deny = ButtonSpec::new(ButtonKind::Secondary.style(), "Deny");
            let deny_w = crate::tokens::pointer_size(deny.width(measurer), coarse);
            // A focused `Deny and steer` draws the focus ring and, with a keyboard, the `↵` that denies and steers.
            let ds_focused = fold.deny_and_steer_focus.as_deref() == Some(approval_id.as_str());
            let ds = fold.has_draft.then(|| {
                let spec = ButtonSpec::new(ButtonKind::Secondary.style().focused(ds_focused), "Deny and steer");
                if ds_focused && !keys.hide_shortcuts { spec.trailing(ButtonTrailing::Keycap("↵")) } else { spec }
            });
            let ds_w = ds.as_ref().map_or(0.0, |btn| crate::tokens::pointer_size(btn.width(measurer), coarse));
            let btn_gap = 8.0;
            let row_step = if coarse { crate::tokens::TOUCH_TARGET + btn_gap } else { 36.0 };
            let deny_wrap = full_allow_w + btn_gap + deny_w > box_w;
            let deny_row = usize::from(deny_wrap);
            let after_deny_x = if deny_wrap { deny_w } else { full_allow_w + btn_gap + deny_w };
            let ds_wrap = ds.is_some() && after_deny_x + btn_gap + ds_w > box_w;
            let ds_row = deny_row + usize::from(ds_wrap);
            let extra_rows = if ds.is_some() { ds_row } else { deny_row } as f32;
            let card_h = insets.top + header_h + reason_h + cmd_h + btn_top_gap + 28.0 + extra_rows * row_step + insets.bottom;
            let card = Rect::new(x, y, w, card_h);
            let hy = shield_card(scene, pal, card, insets);
            for (i, line) in title_lines.iter().enumerate() {
                scene.text(insets.title_x(card.x), hy + 2.0 + i as f32 * title_tm.line_height, line, pal.fg1, title_tm.size, title_tm.line_height, false, FontWeight::Medium, false, None);
            }

            // Scope tags on right (first tag is hidden when single-line header overflows)
            let mut trx = card.right() - insets.right;
            for tag in visible_tags.iter().rev() {
                let tw = badge_width(measurer, tag, tag_style);
                let tr = Rect::new(trx - tw, hy + 5.0, tw, 18.0);
                badge(scene, measurer, tr, tag, tag_style);
                trx = tr.x - 8.0;
            }

            for (i, line) in reason_lines.iter().enumerate() {
                scene.text(card.x + insets.left, hy + header_h + i as f32 * ui_tm.line_height, line, pal.fg2,
                    ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, Some(box_w));
            }
            // Structured preview box
            let cmd_bottom = render_preview_box(
                scene, pal, measurer, &layout, pal.bg1, card.x + insets.left, hy + header_h + reason_h, box_w, &expand_key, narrow,
            );

            // Action buttons (44 px hit targets under coarse pointer, visual height stays 28 px)
            let by = cmd_bottom + btn_top_gap;
            let hit_btn = |r: Rect| button_target(r, coarse);
            let left_x = card.x + insets.left;
            let allow_r = Rect::new(left_x, by, allow_w, 28.0);
            let main = ButtonHit { target: Some(hit_btn(allow_r)), ..ButtonHit::new("approval:allow_once", approval_id) };
            let full_allow_r = Rect::new(left_x, by, full_allow_w, 28.0);
            if session_rule.is_some() {
                let split = Rect::new(allow_r.right(), by, split_w, 28.0);
                let tail = ButtonHit { target: Some(hit_btn(split)), ..ButtonHit::new("approval:split_menu", approval_id) };
                // The split face paints the fill, so lay the label and keycap out with the same row the button uses.
                let (main_r, white) = split_button(scene, pal, full_allow_r, split_w, style, main, tail, !style.disabled);
                let label_w = measurer.measure_width("Allow once", ui_tm.size, false, FontWeight::Medium);
                let key_w = if show_keycap { keycap_width(measurer, &allow_key) } else { 0.0 };
                let gap = if show_keycap { 6.0 } else { 0.0 };
                let mut row = InlineRow::centered(main_r, label_w + gap + key_w, gap);
                if show_keycap {
                    let slot = row.take_right(key_w);
                    keycap(scene, pal, slot.centered(key_w, KEYCAP_H), &allow_key, KeycapStyle::OnAccent { enabled: *armed });
                }
                label_in(scene, row.rest(), "Allow once", white, ui_tm, FontWeight::Medium, TextAlign::Left);
            } else {
                allow.render(scene, pal, measurer, allow_r, Some(main));
            }
            if let Some(rule) = session_rule {
                if fold.split_menu_for.as_deref() == Some(approval_id.as_str()) {
                    let hdr_lbl = "Allow in this session";
                    let hdr_tm = TypeRole::Meta.metrics();
                    let vp_w = scene.viewport_width().max(240.0);
                    let max_menu_w = (vp_w - 16.0).min(440.0).max(200.0);
                    let kbd2_w = if !show_keycap { 0.0 } else { keycap_width(measurer, &keys.chord("Mod+Shift+Enter")) + 8.0 };
                    let hdr_w = measurer.measure_width(hdr_lbl, hdr_tm.size, false, FontWeight::Regular) + 24.0;
                    let rule_w = measurer.measure_width(&rule.label, mono_tm.size, true, FontWeight::Regular) + 52.0 + kbd2_w;
                    let menu_w = hdr_w.max(rule_w).clamp(220.0_f32.min(max_menu_w), max_menu_w);
                    let label_max_w = (menu_w - 46.0 - kbd2_w).max(60.0);
                    let rule_lines = measurer.wrap_lines(&rule.label, label_max_w, mono_tm.size, true, FontWeight::Regular).len().max(1);
                    let touch = coarse;
                    let row_h = crate::menu::menu_row_height(touch);
                    let row1_h = (rule_lines as f32 * mono_tm.line_height + 12.0).max(row_h);
                    let menu_h = 8.0 + row_h + row1_h;
                    let bottom = scene.viewport_height() - 8.0;
                    let limit = if fold.split_menu_deck_top > 0.0 {
                        fold.split_menu_deck_top.min(bottom)
                    } else {
                        bottom
                    };
                    let below = by + 32.0;
                    let menu_y = if below + menu_h <= limit {
                        below
                    } else {
                        ((by - 4.0).min(limit) - menu_h).max(48.0)
                    };
                    let menu_x = card.x.min((vp_w - 8.0 - menu_w).max(8.0));
                    fold.deferred_split_menu = Some(DeferredSplitMenu {
                        rect: Rect::new(menu_x, menu_y, menu_w, menu_h),
                        approval_id: approval_id.clone(),
                        rule: rule.clone(),
                        keycap: show_keycap,
                        touch,
                    });
                }
            }
            let deny_x = if deny_wrap { left_x } else { full_allow_r.right() + btn_gap };
            let deny_y = by + deny_row as f32 * row_step;
            let deny_r = Rect::new(deny_x, deny_y, deny_w, 28.0);
            deny.render(scene, pal, measurer, deny_r,
                Some(ButtonHit { target: Some(hit_btn(deny_r)), ..ButtonHit::new("approval:deny", approval_id) }));

            if let Some(ds) = ds {
                let ds_x = if ds_wrap { left_x } else { deny_r.right() + btn_gap };
                let ds_y = by + ds_row as f32 * row_step;
                let ds_r = Rect::new(ds_x, ds_y, ds_w, 28.0);
                ds.render(scene, pal, measurer, ds_r,
                    Some(ButtonHit { target: Some(hit_btn(ds_r)), ..ButtonHit::new("approval:deny_and_steer", approval_id) }));
            }

            card.bottom()
        }
        StreamCard::SandboxDenial { call_node_id, tool, path, protected, allow_elevation, busy } => {
            fold.approval_collapse.sync(&format!("approval:{call_node_id}"), true, now_ms);
            let coarse = fold.coarse_pointer;
            let insets = CardInsets::approval(coarse);
            let box_w = insets.content_w(w);
            let left_x = x + insets.left;
            let title_tm = TypeRole::Title.metrics();
            let (mono_tm, tag_tm) = (TypeRole::Mono.metrics(), TypeRole::Meta.metrics());
            let tag_w = if *protected { measurer.measure_width(PROTECTED, tag_tm.size, false, FontWeight::Regular) } else { 0.0 };
            let title_w = (x + w - insets.right - insets.title_x(x) - if *protected { tag_w + 8.0 } else { 0.0 }).max(60.0);
            let title = crate::pause_card::wrap_lines(measurer, &format!("{tool} was blocked by the sandbox"),
                title_tm.size, FontWeight::Medium, title_w, usize::MAX);
            let header_h = (title.len() as f32 * title_tm.line_height + 10.0).max(30.0);
            let path = path.as_deref().map_or_else(Vec::new, |path| wrap_segments(measurer, path, box_w, box_w, mono_tm.size));
            let body_h = header_h + path.len() as f32 * mono_tm.line_height;

            // The answer that lets the run go on comes first. A protected path never gets the accent.
            let allow_kind = if *protected { ButtonKind::Secondary } else { ButtonKind::Primary };
            let mut buttons = Vec::new();
            if !fold.frame_read_only {
                if *allow_elevation {
                    buttons.push((allow_kind.style().disabled(*busy), "Allow once…", "sandbox:open_elevation"));
                }
                buttons.push((ButtonKind::Secondary.style().disabled(*busy), "Keep denied", "sandbox:keep_denied"));
                buttons.push((ButtonKind::Ghost.style(), "Copy details", "sandbox:copy_details"));
            }
            let row_step = if coarse { crate::tokens::TOUCH_TARGET + 8.0 } else { 36.0 };
            let (mut bx, mut by) = (left_x, y + insets.top + body_h + if coarse { 16.0 } else { 12.0 });
            let buttons: Vec<_> = buttons.into_iter().map(|(style, label, action)| {
                let spec = ButtonSpec::new(style, label);
                let width = crate::tokens::pointer_size(spec.width(measurer), coarse);
                if bx > left_x && bx + width > left_x + box_w {
                    (bx, by) = (left_x, by + row_step);
                }
                let r = Rect::new(bx, by, width, 28.0);
                bx = r.right() + 8.0;
                (spec, action, r)
            }).collect();
            let bottom = buttons.last().map_or(y + insets.top + body_h, |(_, _, r)| r.bottom()) + insets.bottom;
            let hy = shield_card(scene, pal, Rect::new(x, y, w, bottom - y), insets);
            for (i, line) in title.iter().enumerate() {
                crate::ui::label(scene, insets.title_x(x), hy + 2.0 + i as f32 * title_tm.line_height, line.as_str(), pal.fg1,
                    title_tm, FontWeight::Medium, title_w);
            }
            if *protected {
                label_in(scene, Rect::new(x + w - insets.right - tag_w - 2.0, hy + 2.0, tag_w + 2.0, title_tm.line_height), PROTECTED,
                    pal.red, tag_tm, FontWeight::Regular, TextAlign::Right);
            }
            for (i, (line, end)) in path.into_iter().enumerate() {
                let start = scene.selectable_len();
                scene.selectable_text(Rect::new(left_x, hy + header_h + i as f32 * mono_tm.line_height, 0.0, mono_tm.line_height),
                    &line, pal.fg2, measurer, mono_tm, FontWeight::Regular, false, None);
                scene.selectable_break(start, end);
            }
            for (spec, action, r) in buttons {
                spec.render(scene, pal, measurer, r, Some(ButtonHit {
                    target: Some(button_target(r, coarse)),
                    ..ButtonHit::new(action, call_node_id.to_string())
                }));
            }
            bottom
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
            crate::pause_card::render_plan_card(scene, pal, measurer, &card_data, x, y, w, keys)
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
                    fold.prompt_menu,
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
            crate::pause_card::render_ask_card(
                scene, pal, measurer, &card_data, x, y, w, fold.coarse_pointer, !keys.hide_shortcuts,
            )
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
                    scene.fill_rect(card, pal.pause_card.faded(collapse_t), radius);
                    scene.push_clip(card);
                    let _ = crate::pause_card::render_ask_row(
                        scene, pal, measurer, data, x, y, w, false, 0.0,
                    );
                    scene.pop_clip();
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

struct VisualPreviewRow {
    left: Option<(String, vf_gpui::theme::Color, SpanBreak)>,
    right: String,
    right_offset: f32,
    right_color: vf_gpui::theme::Color,
    end_break: SpanBreak,
}

struct PreviewLayout {
    head_lines: Vec<(String, SpanBreak)>,
    head_verb: Option<(String, bool)>,
    rows: Vec<VisualPreviewRow>,
    hidden: usize,
    height: f32,
}

fn wrap_segments(measurer: &dyn TextMeasurer, line: &str, first_w: f32, cont_w: f32, size: f32) -> Vec<(String, SpanBreak)> {
    if line.is_empty() { return vec![(String::new(), SpanBreak::Line)]; }
    let mut first_it = wrap_text_lines_with_breaks(measurer, line, first_w, size, true, FontWeight::Regular);
    let Some((head, after)) = first_it.next() else { return vec![(String::new(), SpanBreak::Line)]; };
    if first_it.next().is_none() {
        return vec![(head.to_owned(), SpanBreak::Line)];
    }
    let mut out = vec![(head.to_owned(), SpanBreak::from_whitespace(after))];
    let rest = &line[(head.len() + after.len()).min(line.len())..];
    if !rest.is_empty() {
        out.extend(wrap_text_lines_with_breaks(measurer, rest, cont_w, size, true, FontWeight::Regular)
            .map(|(seg, ws)| (seg.to_owned(), SpanBreak::from_whitespace(ws))));
    }
    if let Some(last) = out.last_mut() { last.1 = SpanBreak::Line; }
    out
}

fn layout_preview_box(pal: &Palette2026, measurer: &dyn TextMeasurer, preview: &ApprovalPreview, box_w: f32, narrow: bool, expanded: bool) -> PreviewLayout {
    let mono_tm = TypeRole::Mono.metrics();
    let inner_w = (box_w - WELL_PAD_X * 2.0).max(40.0);
    let two_sp = measurer.measure_width("  ", mono_tm.size, true, FontWeight::Regular);
    let gutter_w = measurer.measure_width("+ ", mono_tm.size, true, FontWeight::Regular);
    let char_w = measurer.measure_width("M", mono_tm.size, true, FontWeight::Regular).max(1.0);
    let (head_lines, head_verb) = if let Some((obj, verb)) = &preview.head {
        let lines = wrap_segments(measurer, obj, inner_w, inner_w, mono_tm.size);
        let v = (!verb.is_empty()).then(|| {
            let last_w = measurer.measure_width(lines.last().map(|(s, _)| s.as_str()).unwrap_or(""), mono_tm.size, true, FontWeight::Regular);
            (verb.clone(), last_w + two_sp + measurer.measure_width(verb, mono_tm.size, true, FontWeight::Regular) <= inner_w)
        });
        (lines, v)
    } else {
        (Vec::new(), None)
    };
    let max_key_chars = preview.rows.iter().filter_map(|r| match r { PreviewRow::Field { key, .. } => Some(key.chars().count()), _ => None }).max().unwrap_or(0).clamp(1, if narrow { 12 } else { 24 });
    let key_col_w = (max_key_chars as f32 * char_w).min(inner_w * 0.45);
    let val_offset = key_col_w + two_sp;
    let (val_w, marked_w, cont_w) = ((inner_w - val_offset).max(40.0), (inner_w - gutter_w).max(40.0), (inner_w - two_sp).max(40.0));
    let mut rows = Vec::new();
    for row in &preview.rows {
        match row {
            PreviewRow::Line { mark: Some(m), text } => {
                let (sym, col) = match m { PreviewMark::Add => ("+", pal.green), PreviewMark::Remove => ("\u{2212}", pal.red) };
                for (i, (seg, brk)) in wrap_segments(measurer, text, marked_w, marked_w, mono_tm.size).into_iter().enumerate() {
                    rows.push(VisualPreviewRow { left: (i == 0).then(|| (sym.to_owned(), col, SpanBreak::Space)), right: seg, right_offset: gutter_w, right_color: pal.fg1, end_break: brk });
                }
            }
            PreviewRow::Line { mark: None, text } => {
                for (i, (seg, brk)) in wrap_segments(measurer, text, inner_w, cont_w, mono_tm.size).into_iter().enumerate() {
                    rows.push(VisualPreviewRow { left: None, right: seg, right_offset: if i == 0 { 0.0 } else { two_sp }, right_color: pal.fg1, end_break: brk });
                }
            }
            PreviewRow::Field { key, value } => {
                let k_lines = measurer.wrap_lines(key, key_col_w.max(char_w), mono_tm.size, true, FontWeight::Regular);
                let k_lines = if k_lines.is_empty() { vec![String::new()] } else { k_lines };
                let mut v_lines = Vec::new();
                for raw in value.split('\n') {
                    v_lines.extend(wrap_segments(measurer, raw, val_w, val_w, mono_tm.size));
                }
                for i in 0..k_lines.len().max(v_lines.len()) {
                    let (v_seg, v_brk) = v_lines.get(i).cloned().unwrap_or_else(|| (String::new(), SpanBreak::Line));
                    rows.push(VisualPreviewRow { left: k_lines.get(i).cloned().map(|k| (k, pal.fg2, SpanBreak::Whitespace("  ".to_owned()))), right: v_seg, right_offset: val_offset, right_color: pal.fg1, end_break: v_brk });
                }
            }
            PreviewRow::Note(text) => {
                for (seg, brk) in wrap_segments(measurer, text, inner_w, inner_w, mono_tm.size) {
                    rows.push(VisualPreviewRow { left: None, right: seg, right_offset: 0.0, right_color: pal.fg2, end_break: brk });
                }
            }
        }
    }
    let hidden = if expanded { 0 } else { preview.cap.map_or(0, |cap| rows.len().saturating_sub(cap)) };
    let total = head_lines.len() + usize::from(matches!(head_verb, Some((_, false)))) + (rows.len() - hidden) + usize::from(hidden > 0);
    PreviewLayout { head_lines, head_verb, rows, hidden, height: (total.max(1) as f32 * mono_tm.line_height + 12.0).max(32.0) }
}

#[allow(clippy::too_many_arguments)]
fn render_preview_box(scene: &mut SceneBuilder, pal: &Palette2026, measurer: &dyn TextMeasurer, layout: &PreviewLayout, bg: vf_gpui::theme::Color, x: f32, y: f32, w: f32, expand_key: &str, narrow: bool) -> f32 {
    let mono_tm = TypeRole::Mono.metrics();
    let two_sp = measurer.measure_width("  ", mono_tm.size, true, FontWeight::Regular);
    let box_r = Rect::new(x, y, w, layout.height);
    scene.fill_rect(box_r, bg, R_CHIP);
    scene.stroke_rect(box_r, pal.line, HAIRLINE, R_CHIP, false);
    let start = scene.selectable_len();
    let mut ry = box_r.y + 6.0;
    for (i, (line, brk)) in layout.head_lines.iter().enumerate() {
        let ls = scene.selectable_len();
        scene.selectable_text(Rect::new(box_r.x + WELL_PAD_X, ry, 0.0, mono_tm.line_height), line, pal.fg1, measurer, mono_tm, FontWeight::Regular, false, None);
        if i + 1 == layout.head_lines.len() && let Some((verb, true)) = &layout.head_verb {
            scene.selectable_break(ls, SpanBreak::Whitespace("  ".to_owned()));
            let vx = box_r.x + WELL_PAD_X + measurer.measure_width(line, mono_tm.size, true, FontWeight::Regular) + two_sp;
            scene.selectable_text(Rect::new(vx, ry, 0.0, mono_tm.line_height), verb, pal.fg2, measurer, mono_tm, FontWeight::Regular, false, None);
        }
        scene.selectable_break(ls, brk.clone());
        ry += mono_tm.line_height;
    }
    if let Some((verb, false)) = &layout.head_verb {
        let ls = scene.selectable_len();
        scene.selectable_text(Rect::new(box_r.x + WELL_PAD_X, ry, 0.0, mono_tm.line_height), verb, pal.fg2, measurer, mono_tm, FontWeight::Regular, false, None);
        scene.selectable_break(ls, SpanBreak::Line);
        ry += mono_tm.line_height;
    }
    for row in &layout.rows[..layout.rows.len() - layout.hidden] {
        let ls = scene.selectable_len();
        if let Some((sym, col, sep)) = &row.left {
            scene.selectable_text(Rect::new(box_r.x + WELL_PAD_X, ry, 0.0, mono_tm.line_height), sym, *col, measurer, mono_tm, FontWeight::Regular, false, None);
            if !row.right.is_empty() {
                scene.selectable_break(ls, sep.clone());
            }
        }
        if !row.right.is_empty() {
            scene.selectable_text(Rect::new(box_r.x + WELL_PAD_X + row.right_offset, ry, 0.0, mono_tm.line_height), &row.right, row.right_color, measurer, mono_tm, FontWeight::Regular, false, None);
        }
        scene.selectable_break(ls, row.end_break.clone());
        ry += mono_tm.line_height;
    }
    scene.selectable_break(start, SpanBreak::Block);
    if layout.hidden > 0 {
        let more_lbl = format!("{} more lines", layout.hidden);
        scene.text(box_r.x + WELL_PAD_X, ry, &more_lbl, pal.fg2, mono_tm.size, mono_tm.line_height, true, FontWeight::Regular, false, None);
        let more_r = if narrow {
            Rect::new(box_r.x + 1.0, (ry + mono_tm.line_height - 44.0).max(box_r.y), box_r.w - 2.0, 44.0)
        } else {
            Rect::new(box_r.x + 1.0, ry, box_r.w - 2.0, mono_tm.line_height)
        };
        hit(scene, more_r, "approval:expand_preview", expand_key);
    }
    box_r.bottom()
}

/// Renders the deferred approval split-button dropdown on `LayerId::Overlay` after the Command Deck.
pub(crate) fn render_deferred_split_menu(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    menu: &DeferredSplitMenu,
    keys: Keycaps,
    plates: &mut crate::ui::surface::Plates,
) {
    let menu_r = menu.rect;
    let approval_id = &menu.approval_id;
    let rule = &menu.rule;
    let mono_tm = TypeRole::Mono.metrics();
    let hdr_lbl = "Allow in this session";
    let session_key = keys.chord("Mod+Shift+Enter");
    let show_keycap = menu.keycap;
    let kbd2_w = if !show_keycap { 0.0 } else { keycap_width(measurer, &session_key) };
    let row_h = crate::menu::menu_row_height(menu.touch);

    let prev_layer = scene.layer();
    scene.set_layer(vf_gpui::scene::LayerId::Overlay);
    float(scene, pal, menu_r, FloatKind::Menu, FloatDepth::Base, plates);
    crate::ui::block_hits(scene, menu_r, "approval:split_menu_bg");

    let row0 = Rect::new(menu_r.x + 4.0, menu_r.y + 4.0, menu_r.w - 8.0, row_h);
    crate::menu::menu_header(scene, pal, row0, hdr_lbl);

    let row1_h = (menu_r.h - 8.0 - row_h).max(row_h);
    let row1 = Rect::new(menu_r.x + 4.0, row0.bottom(), menu_r.w - 8.0, row1_h);
    let r1_cy = row1.y + row1_h * 0.5;
    let row_hit_id = format!("approval:allow_session:{approval_id}");
    crate::menu::menu_row_hover(scene, pal, row1, &row_hit_id);
    let kind_icon = if rule.id.starts_with("mcp:") {
        IconId::Plugins
    } else {
        match rule.kind {
            vf_harness_proto::events::SessionRuleKind::Command => IconId::Terminal,
            vf_harness_proto::events::SessionRuleKind::Dir => IconId::Folder,
            vf_harness_proto::events::SessionRuleKind::File => IconId::File,
        }
    };
    scene.icon(
        kind_icon,
        Rect::new(row1.x + 8.0, r1_cy - 8.0, 16.0, 16.0),
        pal.fg2,
        ICON_STROKE,
    );
    let label_x = row1.x + 30.0;
    let label_max_w = if !show_keycap {
        (row1.right() - 8.0 - label_x).max(40.0)
    } else {
        let kbd2_r = Rect::new(row1.right() - 8.0 - kbd2_w, r1_cy - KEYCAP_H * 0.5, kbd2_w, KEYCAP_H);
        crate::ui::keycap(scene, pal, kbd2_r, &session_key, crate::ui::KeycapStyle::Default);
        (kbd2_r.x - 8.0 - label_x).max(40.0)
    };
    let wrapped = measurer.wrap_lines(&rule.label, label_max_w, mono_tm.size, true, FontWeight::Regular);
    let lines = if wrapped.is_empty() { vec![rule.label.clone()] } else { wrapped };
    let text_y0 = r1_cy - lines.len() as f32 * mono_tm.line_height * 0.5;
    for (i, line) in lines.iter().enumerate() {
        scene.text(label_x, text_y0 + i as f32 * mono_tm.line_height, line, pal.fg1, mono_tm.size, mono_tm.line_height, true, FontWeight::Regular, false, None);
    }
    hit(scene, row1, "approval:allow_session", approval_id);
    scene.set_layer(prev_layer);
}

/// Splits an error message into a plain summary and technical detail after the first ` (` or `: `.
pub(crate) fn split_error_reason<'a>(reason: &'a str, code: &str) -> (&'a str, &'a str) {
    let mut trimmed = reason.trim();
    if !code.is_empty() {
        let prefix = format!("{code}: ");
        while let Some(rest) = trimmed.strip_prefix(&prefix) {
            trimmed = rest.trim_start();
        }
    }
    let paren = trimmed.ends_with(')').then(|| trimmed.find(" (")).flatten();
    let colon = trimmed.find(": ");
    match (paren, colon) {
        (Some(p), Some(c)) if p <= c => {
            let summary = trimmed[..p].trim_end();
            let mut detail = trimmed[p + 2..].trim();
            if let Some(stripped) = detail.strip_suffix(')')
                && !stripped.contains('(')
            {
                detail = stripped.trim_end();
            }
            (summary, detail)
        }
        (Some(p), None) => {
            let summary = trimmed[..p].trim_end();
            let mut detail = trimmed[p + 2..].trim();
            if let Some(stripped) = detail.strip_suffix(')')
                && !stripped.contains('(')
            {
                detail = stripped.trim_end();
            }
            (summary, detail)
        }
        (_, Some(c)) => (trimmed[..c].trim_end(), trimmed[c + 2..].trim()),
        (None, None) => (trimmed, ""),
    }
}

/// Wraps `text` with `first_w` on line 0 and `rest_w` on all following lines without truncation.
fn wrap_hanging_lines(
    measurer: &dyn TextMeasurer,
    text: &str,
    first_w: f32,
    rest_w: f32,
    size: f32,
    mono: bool,
    weight: FontWeight,
) -> Vec<String> {
    let mut lines = Vec::new();
    let mut first_iter = wrap_text_lines_with_breaks(measurer, text, first_w, size, mono, weight);
    let Some((first_line, after)) = first_iter.next() else {
        return lines;
    };
    lines.push(first_line.to_owned());
    let base = text.as_ptr() as usize;
    let consumed = (after.as_ptr() as usize + after.len()).saturating_sub(base);
    if consumed < text.len() {
        let rest = &text[consumed..];
        for (line, _) in wrap_text_lines_with_breaks(measurer, rest, rest_w, size, mono, weight) {
            lines.push(line.to_owned());
        }
    }
    lines
}

/// A recovery action: a leading icon, the label and an optional trailing menu chevron.
fn recovery_button(
    label: &str,
    icon: IconId,
    kind: ButtonKind,
    chevron: bool,
    icon_ink: vf_gpui::theme::Color,
) -> ButtonSpec<'_> {
    let filled = matches!(kind, ButtonKind::Primary | ButtonKind::Reversed);
    let spec = ButtonSpec::new(kind.style(), label).leading(ButtonLeading::Icon {
        id: icon,
        color: (!filled).then_some(icon_ink),
        size: 16.0,
    });
    if chevron { spec.trailing(ButtonTrailing::Chevron) } else { spec }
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
                    B::T | B::Live => TurnBlock::Thought { node_id: id, duration_ms: Some(100), detail: ThoughtText::open("why"), live: matches!(b, B::Live) },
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
                        sandbox: None,
                        sandbox_allowed_once: false,
                        request_preview: None,
                        plugin_page: None,
                        live_tail: None,
                        started_ms: 0,
                    }),
                    B::Approval => TurnBlock::Card(StreamCard::Approval {
                        reason: None,
                        approval_id: "a".to_owned(),
                        who: "bash".to_owned(),
                        scope_tags: Vec::new(),
                        preview: ApprovalPreview::command("rm"),
                        armed: true,
                        session_rule: None,
                    }),
                    B::Error => TurnBlock::Card(StreamCard::ErrorRecovery { reason: "r".to_owned(), code: String::new(), has_image: false, retryable: false }),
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
            wake: None,
            session_message: None,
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
            allow_exposed: !is_live,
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
                TurnPiece::Step { idx, .. } => format!("row {}", name(turn, idx)),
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
        use ToolStatus::{Done, Failed, Running, Skipped, Unknown};
        const LONG: &str = "## Plan\n\n- one\n- two";
        let cases: Vec<(&str, Vec<B>, bool, Vec<&str>)> = vec![
            ("text only", vec![Text("answer")], false, vec!["answer"]),
            ("one thought", vec![T, Text("answer")], false, vec!["row T", "answer"]),
            ("a run of consecutive steps", vec![T, Tool("bash", Done, false), T, Tool("read", Done, false), Text("answer")], false,
                vec!["4 steps", "answer"]),
            ("short text between steps splits them", vec![T, Tool("bash", Done, false), Text("look"), T, Tool("read", Done, false), Text("answer")], false,
                vec!["2 steps", "look", "2 steps", "answer"]),
            ("short text before a single step stays body prose", vec![Text("look"), Tool("read", Done, false), Text("answer")], false,
                vec!["look", "row read", "answer"]),
            ("edits and failures show on the row", vec![T, Tool("edit", Done, true), Tool("edit", Done, true), Tool("bash", Failed, false),
                Tool("bash", Done, false), Text("answer")], false, vec!["5 steps +6 −2 x1", "answer"]),
            ("long text between steps splits them", vec![T, Tool("read", Done, false), Text(LONG), Tool("bash", Done, false), Text("answer")], false,
                vec!["2 steps", LONG, "row bash", "answer"]),
            ("a turn without text shows its last step", vec![T, Tool("read", Done, false), Tool("bash", Done, false)], false,
                vec!["2 steps", "command card"]),
            ("one step before the last", vec![T, Tool("bash", Done, false)], false, vec!["row T", "command card"]),
            ("a failed run keeps its error card", vec![T, Tool("read", Done, false), Error], false, vec!["2 steps", "error"]),
            ("an approval never folds", vec![T, Tool("read", Done, false), Text("next I delete it"), Approval], false,
                vec!["2 steps", "next I delete it", "approval"]),
            ("a live row names the running step", vec![T, Tool("bash", Running, false)], true,
                vec!["2 steps now:bash arg"]),
            ("a live thought", vec![Tool("read", Done, false), Live], true, vec!["2 steps now:Thinking "]),
            ("a written file without text", vec![T, Tool("write", Done, true)], false, vec!["row T", "diff card"]),
            ("a last command that may have run", vec![T, Tool("bash", Unknown, false)], false, vec!["row T", "row bash"]),
            ("a last command that did not run", vec![T, Tool("bash", Skipped, false)], false, vec!["row T", "row bash"]),
            ("stopped calls are no failures", vec![Tool("edit", Unknown, false), Tool("bash", Skipped, false), Text(LONG_REPLY)], false,
                vec!["2 steps", LONG_REPLY]),
        ];
        for (label, spec, live, want) in cases {
            let t = turn(&spec, live);
            assert_eq!(visible(&t), want, "{label}");
        }
    }

    #[test]
    fn a_segment_keeps_its_index_when_the_run_ends() {
        use B::*;
        let live = turn(&[T, Tool("bash", ToolStatus::Running, false)], true);
        let done = turn(&[T, Tool("bash", ToolStatus::Done, false), Text("## Done\n\n- ok")], false);
        let ordinal = |t: &StreamTurn| layout_turn(t).into_iter().find_map(|p| match p {
            TurnPiece::Work(seg) => Some(seg.ordinal),
            _ => None,
        });
        assert_eq!(ordinal(&live), Some(0));
        assert_eq!(ordinal(&done), Some(0), "an opened row stays open after the run ends");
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
        fn measure_width(&self, text: &str, size: f32, _mono: bool, _weight: FontWeight) -> f32 {
            text.chars().count() as f32 * size * 0.55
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
        let layout = render_work_stream(&mut scene, &pal, &Fixed, stage, scroll_y, turns, None, None, fold, &mut tops, now_ms, false, 100.0, anchoring, false, Keycaps::default(), false, None);
        (layout, tops, scene.finish())
    }

    #[test]
    fn prompt_file_pills_and_command_results_center_their_text() {
        use crate::ui::centering_tests::assert_centered;
        let mut t = turn(&[], false);
        t.prompt = "Read @src/net.rs first".to_owned();
        t.blocks = vec![TurnBlock::Card(StreamCard::Command {
            call_node_id: 10,
            job: None,
            cmd: "cargo test".to_owned(),
            passed_label: Some("12 passed".to_owned()),
            elapsed: "4.2s".to_owned(),
            running: false,
            tail: Vec::new(),
        })];
        t.ends_ms = vec![0];
        let pal = Palette2026::for_mode(vf_gpui::theme::ThemeMode::Light);
        let measurer = vf_gpui::text::CachedTextMeasurer::new();
        for dpr in [1.0, 2.0] {
            let mut scene = SceneBuilder::new(1280.0, 600.0, dpr);
            let mut fold = StreamFold::default();
            let mut tops = Vec::new();
            render_work_stream(&mut scene, &pal, &measurer, Rect::new(0.0, 40.0, 1280.0, 560.0), 0.0,
                std::slice::from_ref(&t), None, None, &mut fold, &mut tops, 0, false, 100.0, false, false,
                Keycaps::default(), false, None);
            let frame = scene.finish();
            assert_centered(&frame, &["@src/net.rs"], dpr, true, "file pill");
            assert_centered(&frame, &["12 passed"], dpr, false, "command result");
        }
    }

    #[test]
    fn read_only_member_activity_has_no_sticky_prompt_near_the_tail() {
        let mut long = turn(&[B::Text("reply")], false);
        long.blocks = vec![TurnBlock::Prose((0..60).map(|i| format!("Result {i}.\n\n")).collect())];
        let pal = Palette2026::for_mode(vf_gpui::theme::ThemeMode::Light);
        let stage = Rect::new(0.0, 40.0, 390.0, 360.0);
        let render = |turn: &StreamTurn, read_only, scroll| {
            let mut scene = SceneBuilder::new(390.0, 400.0, 1.0);
            let layout = render_work_stream(
                &mut scene, &pal, &Fixed, stage, scroll, std::slice::from_ref(turn),
                None, None, &mut StreamFold::default(), &mut Vec::new(), 1_000,
                true, 28.0, false, read_only, Keycaps::default(), false, None,
            );
            (layout, scene.finish())
        };
        let tail = (render(&long, true, 0.0).0.total_h - stage.h).max(0.0);
        assert!(tail > stage.h);
        let (solo, _) = render(&long, false, tail);
        assert!(solo.sticky_bottom > stage.y);
        long.hide_prompt = true;
        long.prompt.clear();
        let (peek, frame) = render(&long, true, tail);
        assert_eq!(peek.sticky_bottom, stage.y);
        assert!(!frame.hit_regions.iter().any(|hit| hit.action == "turn:scroll_to"));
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
            &mut scene, &pal, &Fixed, stage, 0.0, &[turn], None, None, &mut fold,
            &mut Vec::new(), 0, false, 100.0, false, false, Keycaps::default(), true, None,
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
            frame.tooltips.get("turn:details:1").map(|t| t.label.as_str()),
            Some("Details")
        );
        assert!(frame.hit_regions.iter().any(|h| h.id == "turn:details:1" && h.cursor == CursorKind::Pointer));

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
    fn settled_stream_motion_still_paints_its_last_frame() {
        let mut fold = StreamFold::default();
        fold.toggle_work((1, 0), 1_000);
        fold.relay_in.insert(1, 1_000);
        fold.receipt_in = Some(1_000);
        fold.copied = Some((1, 1_000));
        let end = 1_000 + COPIED_MS.max(FOLD_OPEN_MS).max(crate::tokens::M_ENTER);
        assert!(!fold.is_animating(end));
        assert!(fold.paint_is_time_dependent(end));
        let (settled, _, _) = draw(&mut fold, &two_turns(), 0.0, end, false);
        assert!(!fold.paint_is_time_dependent(end));
        let (resting, _, _) = draw(&mut fold, &two_turns(), 0.0, end + 1, false);
        assert_eq!(settled.total_h, resting.total_h);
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

    #[test]
    fn awaiting_approval_spine_uses_neutral_line2_while_live_uses_activity() {
        let stage = Rect::new(0.0, 40.0, 1280.0, 600.0);
        let (axis_x, _) = single_axis_bounds(stage.x, stage.w, false);
        let expected_spine_x = axis_x - SPINE_OFFSET_X;
        for mode in [vf_gpui::theme::ThemeMode::Light, vf_gpui::theme::ThemeMode::Dark] {
            let pal = Palette2026::for_mode(mode);
            let render = |turns: &[StreamTurn]| {
                let mut scene = SceneBuilder::new(1280.0, 640.0, 1.0);
                render_work_stream(
                    &mut scene, &pal, &Fixed, stage, 0.0, turns, None, None,
                    &mut StreamFold::default(), &mut Vec::new(), 0,
                    false, 100.0, false, false, Keycaps::default(), false, None,
                );
                scene.finish()
            };
            let spine_color = |frame: &vf_gpui::scene::SceneFrame| {
                frame.all_commands().find_map(|c| match c {
                    vf_gpui::scene::DrawCommand::FillRect { rect, color, .. }
                        if (rect.x - expected_spine_x).abs() < 0.01
                            && (rect.w - SPINE_W).abs() < 0.01
                            && rect.h > 8.0 => Some(color.clone()),
                    _ => None,
                })
            };

            let approval_turn = turn(&[B::Text("Need permission."), B::Approval], false);
            assert!(approval_turn.is_approval && !approval_turn.is_live);
            let approval_frame = render(&[approval_turn]);
            assert_eq!(spine_color(&approval_frame), Some(pal.line2.to_css()));
            assert!(
                approval_frame.all_commands().any(|c| match c {
                    vf_gpui::scene::DrawCommand::FillRect { rect, color, .. } => {
                        (rect.w - 7.0).abs() < 0.01
                            && (rect.h - 7.0).abs() < 0.01
                            && *color == pal.amber_dot.to_css()
                    }
                    _ => false,
                }),
                "awaiting approval turn must keep 7px amber end dot"
            );

            let live_approval = turn(&[B::Text("Need permission."), B::Approval], true);
            assert!(live_approval.is_approval && live_approval.is_live);
            assert_eq!(spine_color(&render(&[live_approval])), Some(pal.line2.to_css()));

            let live_turn = turn(&[B::Live, B::Text("Working...")], true);
            assert!(live_turn.is_live && !live_turn.is_approval);
            assert_eq!(spine_color(&render(&[live_turn])), Some(pal.activity.to_css()));
        }
    }

    #[test]
    fn stream_minor_card_spacing_and_well_padding_stay_aligned() {
        let pal = Palette2026::for_mode(vf_gpui::theme::ThemeMode::Light);
        let stage = Rect::new(0.0, 40.0, 1280.0, 600.0);
        let (axis_x, axis_w) = single_axis_bounds(stage.x, stage.w, false);
        let find_x = |frame: &vf_gpui::scene::SceneFrame, needle: &str| {
            frame.all_commands().find_map(|c| match c {
                vf_gpui::scene::DrawCommand::Text { x, text, .. } if text == needle => Some(*x),
                _ => None,
            })
        };

        // Command card header: 12 px horizontal padding, 8 px icon-to-title gap (text at card_left + 36)
        // and 12 px elapsed-to-chevron gap.
        let mut cmd_turn = turn(&[], false);
        cmd_turn.blocks = vec![TurnBlock::Card(StreamCard::Command {
            call_node_id: 1,
            job: None,
            cmd: "cargo test".to_owned(),
            passed_label: Some("passed".to_owned()),
            elapsed: "1.2s".to_owned(),
            running: false,
            tail: Vec::new(),
        })];
        let mut scene = SceneBuilder::new(1280.0, 640.0, 1.0);
        render_work_stream(
            &mut scene, &pal, &Fixed, stage, 0.0, &[cmd_turn], None, None,
            &mut StreamFold::default(), &mut Vec::new(), 0,
            false, 100.0, false, false, Keycaps::default(), false, None,
        );
        let frame = scene.finish();
        let cmd_text_x = find_x(&frame, "cargo test").expect("command text");
        assert!((cmd_text_x - (axis_x + 36.0)).abs() < 0.01);

        let elapsed_right = find_x(&frame, "1.2s").expect("elapsed text");
        let chev_x = axis_x + axis_w - CARD_PAD_X - 12.0;
        assert!(((chev_x - elapsed_right) - 12.0).abs() < 0.01);

        // Job card header (text at card_left + 36) and tail horizontal inset (12 px).
        let mut job_turn = turn(&[], false);
        job_turn.blocks = vec![TurnBlock::Card(StreamCard::Command {
            call_node_id: 2,
            job: Some(CommandJob {
                id: "job-1".to_owned(),
                status: vf_harness_proto::jobs::JobStatus::Running,
                tail_base: 0,
            }),
            cmd: "cargo watch".to_owned(),
            passed_label: None,
            elapsed: "3s".to_owned(),
            running: true,
            tail: vec!["line 1".to_owned()],
        })];
        let mut jscene = SceneBuilder::new(1280.0, 640.0, 1.0);
        render_work_stream(
            &mut jscene, &pal, &Fixed, stage, 0.0, &[job_turn], None, None,
            &mut StreamFold::default(), &mut Vec::new(), 0,
            false, 100.0, false, false, Keycaps::default(), false, None,
        );
        let jframe = jscene.finish();
        let job_cmd_x = find_x(&jframe, "cargo watch").expect("job command text");
        assert!((job_cmd_x - (axis_x + 36.0)).abs() < 0.01);
        let tail_x = find_x(&jframe, "line 1").expect("job tail text");
        assert!((tail_x - (axis_x + WELL_PAD_X)).abs() < 0.01);

        // PreviewBox horizontal padding is 12 px.
        let preview = ApprovalPreview {
            head: Some(("bash".to_owned(), "run".to_owned())),
            rows: vec![PreviewRow::Line { mark: None, text: "echo ok".to_owned() }],
            cap: None,
        };
        let layout = layout_preview_box(&pal, &Fixed, &preview, 400.0, false, false);
        let mut pscene = SceneBuilder::new(600.0, 200.0, 1.0);
        render_preview_box(&mut pscene, &pal, &Fixed, &layout, pal.well, 20.0, 10.0, 400.0, "k", false);
        let pframe = pscene.finish();
        let line_x = find_x(&pframe, "echo ok").expect("preview line");
        assert!((line_x - (20.0 + WELL_PAD_X)).abs() < 0.01);
    }

    #[test]
    fn error_recovery_card_uses_explicit_top_bottom_and_button_gaps() {
        let pal = Palette2026::for_mode(vf_gpui::theme::ThemeMode::Light);
        let stage = Rect::new(0.0, 40.0, 1280.0, 600.0);
        let (axis_x, axis_w) = single_axis_bounds(stage.x, stage.w, false);

        let mut err_turn = turn(&[], false);
        err_turn.blocks = vec![TurnBlock::Card(StreamCard::ErrorRecovery {
            reason: "Model does not support image input".to_owned(),
            code: "HTTP 501".to_owned(),
            has_image: false,
            retryable: false,
        })];
        let mut scene = SceneBuilder::new(1280.0, 640.0, 1.0);
        render_work_stream(
            &mut scene, &pal, &Fixed, stage, 0.0, &[err_turn], None, None,
            &mut StreamFold::default(), &mut Vec::new(), 0,
            false, 100.0, false, false, Keycaps::default(), false, None,
        );
        let frame = scene.finish();
        let red_bg = pal.red_bg.to_css();
        let card = frame.all_commands().find_map(|c| match c {
            vf_gpui::scene::DrawCommand::FillRect { rect, color, .. } if *color == red_bg => Some(*rect),
            _ => None,
        }).expect("error recovery card rect");
        let (reason_x, reason_y) = frame.all_commands().find_map(|c| match c {
            vf_gpui::scene::DrawCommand::Text { x, y, text, .. } if text == "Model does not support image input" => Some((*x, *y)),
            _ => None,
        }).expect("error reason text");
        let (code_x, _) = frame.all_commands().find_map(|c| match c {
            vf_gpui::scene::DrawCommand::Text { x, y, text, .. } if text == "HTTP 501" => Some((*x, *y)),
            _ => None,
        }).expect("error code text");
        let switch_btn = frame.hit_regions.iter()
            .find(|h| h.action == "error:switch_model")
            .expect("switch model button")
            .rect;

        let ui_tm = TypeRole::Ui.metrics();
        let summary_w = Fixed.measure_width("Model does not support image input", ui_tm.size, false, FontWeight::Medium);
        assert!((reason_x - (axis_x + 36.0)).abs() < 0.01);
        assert!((reason_y - (card.y + 10.0)).abs() < 1.5);
        assert!((code_x - (reason_x + summary_w + 8.0)).abs() < 1.0, "inline code follows summary by 8px");
        assert!(((switch_btn.y - (card.y + 10.0 + ui_tm.line_height)) - 12.0).abs() < 0.01);
        assert!(((card.bottom() - switch_btn.bottom()) - 12.0).abs() < 0.01);
        assert!((switch_btn.x - (axis_x + CARD_PAD_X)).abs() < 0.01);
        assert!((card.w - axis_w).abs() < 0.01);
    }

    #[test]
    fn error_recovery_card_splits_detail_respects_retryable_and_read_only() {
        let pal = Palette2026::for_mode(vf_gpui::theme::ThemeMode::Light);
        let stage = Rect::new(0.0, 40.0, 1280.0, 600.0);
        let mut err_turn = turn(&[], false);
        err_turn.blocks = vec![TurnBlock::Card(StreamCard::ErrorRecovery {
            reason: "HTTP 503: Request timed out waiting in queue (short wired 0 MiB, peak 0 MiB, os 3371 MiB with 25407 MiB available)".to_owned(),
            code: "HTTP 503".to_owned(),
            has_image: false,
            retryable: true,
        })];

        // Interactive retryable error card: Retry + Switch model + Edit prompt.
        let mut scene = SceneBuilder::new(1280.0, 640.0, 1.0);
        render_work_stream(
            &mut scene, &pal, &Fixed, stage, 0.0, std::slice::from_ref(&err_turn), None, None,
            &mut StreamFold::default(), &mut Vec::new(), 0,
            false, 100.0, false, false, Keycaps::default(), false, None,
        );
        let interactive = scene.finish();
        let drawn = texts(&interactive);
        assert!(drawn.iter().any(|t| t == "Request timed out waiting in queue"));
        assert!(drawn.iter().any(|t| t == "HTTP 503"));
        assert!(drawn.iter().any(|t| t.contains("short wired 0 MiB")));
        assert!(interactive.hit_regions.iter().any(|h| h.action == "error:retry"));
        assert!(interactive.hit_regions.iter().any(|h| h.action == "error:switch_model"));
        assert!(interactive.hit_regions.iter().any(|h| h.action == "error:edit_prompt"));

        // Read-only error card: zero buttons, zero error hits, shorter card height.
        let mut ro_scene = SceneBuilder::new(1280.0, 640.0, 1.0);
        render_work_stream(
            &mut ro_scene, &pal, &Fixed, stage, 0.0, std::slice::from_ref(&err_turn), None, None,
            &mut StreamFold::default(), &mut Vec::new(), 0,
            false, 100.0, false, true, Keycaps::default(), false, None,
        );
        let ro_frame = ro_scene.finish();
        assert!(!ro_frame.hit_regions.iter().any(|h| h.action.starts_with("error:")));
        let red_bg = pal.red_bg.to_css();
        let card_h = |frame: &vf_gpui::scene::SceneFrame| frame.all_commands().find_map(|c| match c {
            vf_gpui::scene::DrawCommand::FillRect { rect, color, .. } if *color == red_bg => Some(rect.h),
            _ => None,
        }).expect("card rect");
        assert!(card_h(&ro_frame) + 30.0 < card_h(&interactive), "read-only card omits button row");
    }

    #[test]
    fn stream_fold_sidebar_follow_and_human_overrides_do_not_animate_auto_shift() {
        let mut fold = StreamFold {
            default_work_open: true,
            follow_last_step: true,
            ..StreamFold::default()
        };
        let t1 = turn(&[B::T, B::Tool("read", ToolStatus::Done, false)], false);
        let (_, _, f1) = draw(&mut fold, std::slice::from_ref(&t1), 0.0, 1_000, false);
        assert!(fold.is_work_open((1, 0)));
        assert!(!fold.is_step_open(10, Some(11)));
        assert!(fold.is_step_open(11, Some(11)));
        assert!(texts(&f1).iter().any(|t| t == "out"), "latest step body opens by default");
        assert!(fold.anims.is_empty(), "auto-follow starts no animation");

        // New step arrives: latest shifts from 11 to 12 with zero animation.
        let t2 = turn(&[B::T, B::Tool("read", ToolStatus::Done, false), B::Tool("bash", ToolStatus::Done, false)], false);
        let (_, _, _) = draw(&mut fold, std::slice::from_ref(&t2), 0.0, 1_100, false);
        assert!(!fold.is_step_open(11, Some(12)));
        assert!(fold.is_step_open(12, Some(12)));
        assert!(fold.anims.is_empty(), "auto-shift to newer step starts no animation");

        // Human manually closes latest step 12: starts 140ms animation and stays closed.
        fold.toggle_step(12, 1_200);
        assert!(!fold.is_step_open(12, Some(12)));
        assert!(fold.anims.contains_key(&FoldKey::Step(12)));

        // Human manually opens older step 10: stays open even when step 13 arrives.
        fold.toggle_step(10, 1_400);
        assert!(fold.is_step_open(10, Some(12)));
        let t3 = turn(&[
            B::T,
            B::Tool("read", ToolStatus::Done, false),
            B::Tool("bash", ToolStatus::Done, false),
            B::Tool("grep", ToolStatus::Done, false),
        ], false);
        let (_, _, _) = draw(&mut fold, std::slice::from_ref(&t3), 0.0, 2_000, false);
        assert!(fold.is_step_open(10, Some(13)), "human-opened old step stays open");
        assert!(!fold.is_step_open(12, Some(13)), "human-closed step stays closed");
        assert!(fold.is_step_open(13, Some(13)), "newest step follows automatically");
    }

    #[test]
    fn team_incoming_and_outgoing_messages_render_headers_truncation_and_split_steps() {
        let mut t = turn(&[B::T, B::Tool("read", ToolStatus::Done, false)], false);
        t.node_id = 7;
        t.session_message = Some(SessionMessageMeta {
            from_session: "lead".to_owned(),
            from_title: "Lead".to_owned(),
            message: (1..=9).map(|i| format!("Incoming line {i}")).collect::<Vec<_>>().join("\n"),
            team: Some(TeamMessageMeta {
                from: "lead".to_owned(),
                from_label: "Lead".to_owned(),
                peek_uid: Some("s-lead".to_owned()),
                is_system: false,
                body: (1..=9).map(|i| format!("Incoming line {i}")).collect::<Vec<_>>().join("\n"),
            }),
        });
        t.blocks.push(TurnBlock::TeamSend {
            call_node_id: 50,
            to: vec!["worker-a".to_owned()],
            to_label: "Reviewer".to_owned(),
            to_peek_uid: Some("worker-a".to_owned()),
            body: (1..=8).map(|i| format!("Outgoing line {i}")).collect::<Vec<_>>().join("\n"),
            failed_reason: Some("Mailbox closed".to_owned()),
        });
        t.blocks.push(TurnBlock::Tool(ToolStep {
            node_id: 51,
            tool: "bash".to_owned(),
            summary: "cargo test".to_owned(),
            status: ToolStatus::Done,
            duration_ms: Some(20),
            output: "ok".to_owned(),
            changed: None,
            approved_by_rule: None,
            policy_blocked: false,
            sandbox: None,
            sandbox_allowed_once: false,
            request_preview: None,
            plugin_page: None,
            live_tail: None,
            started_ms: 0,
        }));
        t.ends_ms = vec![0; t.blocks.len()];
        // TeamSend must split the steps before and after it.
        let pieces = layout_turn(&t);
        assert!(matches!(pieces.as_slice(), [TurnPiece::Work(_), TurnPiece::Block(2), TurnPiece::Exposed(3)]));

        let mut fold = StreamFold::default();
        let (_, _, frame) = draw(&mut fold, std::slice::from_ref(&t), 0.0, 0, false);
        let drawn = texts(&frame);
        assert!(drawn.iter().any(|s| s == "Lead"));
        assert!(drawn.iter().any(|s| s == "Reviewer"));
        assert!(drawn.iter().any(|s| s == "Mailbox closed"));
        assert!(drawn.iter().any(|s| s == "+3 lines"), "incoming truncated after 6 lines: {drawn:?}");
        assert!(drawn.iter().any(|s| s == "+2 lines"), "outgoing truncated after 6 lines: {drawn:?}");
        assert!(frame.hit_regions.iter().any(|h| h.action == "team:peek" && h.payload == "s-lead"));
        assert!(frame.hit_regions.iter().any(|h| h.action == "team:peek" && h.payload == "worker-a"));
        assert!(frame.hit_regions.iter().any(|h| h.action == "stream:expand_preview" && h.payload == "team_in:7"));
        let (_, _, frame_scrolled) = draw(&mut fold, std::slice::from_ref(&t), 200.0, 0, false);
        assert!(frame_scrolled.hit_regions.iter().any(|h| h.action == "stream:expand_preview" && h.payload == "team_out:50"));

        // Expanding both local preview keys reveals all lines.
        fold.expanded_previews.insert("team_in:7".to_owned());
        fold.expanded_previews.insert("team_out:50".to_owned());
        let (_, _, expanded) = draw(&mut fold, std::slice::from_ref(&t), 0.0, 0, false);
        let expanded_texts = texts(&expanded);
        assert!(expanded_texts.iter().any(|s| s == "Incoming line 9"));
        assert!(expanded_texts.iter().any(|s| s == "Outgoing line 8"));
    }

    #[test]
    fn split_error_reason_keeps_mid_sentence_parens_intact() {
        assert_eq!(
            split_error_reason("The request (id 5) failed", ""),
            ("The request (id 5) failed", "")
        );
        assert_eq!(
            split_error_reason("The request (id 5) failed: backend closed", ""),
            ("The request (id 5) failed", "backend closed")
        );
        assert_eq!(
            split_error_reason("Request timed out waiting in queue (short wired 0 MiB)", "HTTP 503"),
            ("Request timed out waiting in queue", "short wired 0 MiB")
        );
    }

    #[test]
    fn toggle_work_instant_collapses_row_opened_by_open_work() {
        let mut fold = StreamFold::default();
        fold.open_work((10, 0));
        assert!(fold.is_work_open((10, 0)));
        fold.toggle_work_instant((10, 0));
        assert!(!fold.is_work_open((10, 0)));
        assert_eq!(fold.work_overrides.get(&(10, 0)), Some(&false));
        assert!(!fold.work.contains(&(10, 0)));
    }

    #[test]
    fn approval_split_targets_follow_pointer_modality() {
        let pal = Palette2026::for_mode(vf_gpui::theme::ThemeMode::Light);
        let amber_bg = pal.amber_bg.to_css();
        for (vw, vh) in [(390.0_f32, 844.0_f32), (640.0, 844.0), (800.0, 900.0), (1024.0, 768.0)] {
            let narrow = vw < crate::tokens::NARROW_BREAKPOINT;
            for coarse in [true, false] {
                let mut approval_turn = turn(&[], false);
                approval_turn.is_approval = true;
                approval_turn.blocks = vec![TurnBlock::Card(StreamCard::Approval {
                    approval_id: "appr-1".to_owned(),
                    who: "bash".to_owned(),
                    scope_tags: vec!["shell".to_owned()],
                    preview: ApprovalPreview::command("git status"),
                    reason: Some("Inspect working tree".to_owned()),
                    armed: true,
                    session_rule: Some(vf_harness_proto::events::SessionRuleView {
                        id: "rule-1".to_owned(),
                        kind: vf_harness_proto::events::SessionRuleKind::Command,
                        label: "git status*".to_owned(),
                    }),
                })];
                let mut fold = StreamFold::default();
                fold.coarse_pointer = coarse;
                let keys = Keycaps::default().with_hover(!coarse);
                let stage = Rect::new(0.0, 44.0, vw, vh - 44.0);
                let mut scene = SceneBuilder::new(vw, vh, 2.0);
                render_work_stream(
                    &mut scene, &pal, &Fixed, stage, 0.0, &[approval_turn], None, None,
                    &mut fold, &mut Vec::new(), 0,
                    narrow, 100.0, false, false, keys, false, None,
                );
                let frame = scene.finish();
                // The keycap follows the keyboard at every width.
                let chord = keys.chord("Mod+Enter");
                let keycap = frame.all_commands().any(|c| matches!(c, vf_gpui::scene::DrawCommand::Text { text, .. } if *text == chord));
                assert_eq!(keycap, !coarse, "Allow once keycap at {vw}x{vh} coarse={coarse}");
                let card = frame.all_commands().find_map(|c| match c {
                    vf_gpui::scene::DrawCommand::FillRect { rect, color, .. } if *color == amber_bg => Some(*rect),
                    _ => None,
                }).expect("approval card rect");
                let allow = frame.hit_regions.iter()
                    .find(|h| h.action == "approval:allow_once")
                    .expect("allow_once hit")
                    .rect;
                let split = frame.hit_regions.iter()
                    .find(|h| h.action == "approval:split_menu")
                    .expect("split_menu hit")
                    .rect;
                let deny = frame.hit_regions.iter()
                    .find(|h| h.action == "approval:deny")
                    .expect("deny hit")
                    .rect;
                let divider = frame.all_commands().any(|c| match c {
                    vf_gpui::scene::DrawCommand::FillRect { rect, .. } => {
                        (rect.x - split.x).abs() < 0.6 && (rect.w - 1.0).abs() < 0.6 && (rect.h - 28.0).abs() < 0.6
                    }
                    _ => false,
                });
                assert!(divider, "visible 1px divider must separate Allow once and split at {vw}x{vh} coarse={coarse}");
                assert!(allow.right() <= split.x + 0.01, "allow and split must not overlap at {vw}x{vh} coarse={coarse}");
                assert!(deny.right() <= card.right() + 0.01, "deny must stay inside card at {vw}x{vh} coarse={coarse}");
                if coarse {
                    for (name, r) in [("allow", allow), ("split", split), ("deny", deny)] {
                        assert!(r.w >= 44.0 && r.h >= 44.0, "{name} must be >= 44x44 at {vw}x{vh}, got {}x{}", r.w, r.h);
                    }
                    assert!((split.w - 44.0).abs() < 0.01, "coarse split width must be 44.0 at {vw}x{vh}, got {}", split.w);
                    if (deny.y - split.y).abs() < 1.0 {
                        assert!(deny.x - split.right() >= 8.0 - 0.01, "coarse gap between split and deny must be >= 8.0 at {vw}x{vh}");
                    } else {
                        assert!(deny.y - split.bottom() >= 8.0 - 0.01, "wrapped deny must leave >= 8.0 vertical gap at {vw}x{vh}");
                    }
                } else {
                    assert!((split.w - 24.0).abs() < 0.01, "fine split width must be 24.0 at {vw}x{vh}, got {}", split.w);
                    assert!((allow.h - 28.0).abs() < 0.01 && (split.h - 28.0).abs() < 0.01 && (deny.h - 28.0).abs() < 0.01,
                        "fine pointer approval buttons must keep 28.0 height at {vw}x{vh}");
                }
            }
        }
        // With a draft at 390 coarse, Deny and steer wraps to a second row with >= 8 px vertical
        // clearance from every button on the first row and >= 8 px horizontal gap on the same row.
        let mut draft_turn = turn(&[], false);
        draft_turn.is_approval = true;
        draft_turn.blocks = vec![TurnBlock::Card(StreamCard::Approval {
            approval_id: "appr-draft".to_owned(),
            who: "bash".to_owned(),
            scope_tags: vec!["shell".to_owned()],
            preview: ApprovalPreview::command("git status"),
            reason: Some("Inspect working tree".to_owned()),
            armed: true,
            session_rule: Some(vf_harness_proto::events::SessionRuleView {
                id: "rule-1".to_owned(),
                kind: vf_harness_proto::events::SessionRuleKind::Command,
                label: "git status*".to_owned(),
            }),
        })];
        let mut fold = StreamFold::default();
        fold.coarse_pointer = true;
        fold.has_draft = true;
        let stage = Rect::new(0.0, 44.0, 390.0, 800.0);
        let mut scene = SceneBuilder::new(390.0, 844.0, 2.0);
        render_work_stream(
            &mut scene, &pal, &Fixed, stage, 0.0, &[draft_turn], None, None,
            &mut fold, &mut Vec::new(), 0,
            true, 100.0, false, false, Keycaps::default(), false, None,
        );
        let frame = scene.finish();
        let card = frame.all_commands().find_map(|c| match c {
            vf_gpui::scene::DrawCommand::FillRect { rect, color, .. } if *color == amber_bg => Some(*rect),
            _ => None,
        }).expect("draft approval card rect");
        let btns: Vec<(&str, Rect)> = [
            "approval:allow_once",
            "approval:split_menu",
            "approval:deny",
            "approval:deny_and_steer",
        ].into_iter().map(|act| {
            let r = frame.hit_regions.iter().find(|h| h.action == act)
                .unwrap_or_else(|| panic!("missing {act}")).rect;
            assert!(r.w >= 44.0 && r.h >= 44.0, "{act} must be >= 44x44, got {}x{}", r.w, r.h);
            assert!(r.right() <= card.right() + 0.01, "{act} must stay inside card");
            (act, r)
        }).collect();
        let mut saw_wrapped = false;
        for i in 0..btns.len() {
            for j in (i + 1)..btns.len() {
                let (a_name, a) = btns[i];
                let (b_name, b) = btns[j];
                if (a.y - b.y).abs() < 1.0 {
                    if (a_name == "approval:allow_once" && b_name == "approval:split_menu")
                        || (a_name == "approval:split_menu" && b_name == "approval:allow_once")
                    {
                        assert!(a.right() <= b.x + 0.01 || b.right() <= a.x + 0.01);
                    } else {
                        let gap = (b.x - a.right()).max(a.x - b.right());
                        assert!(gap >= 8.0 - 0.01, "same-row gap between {a_name} and {b_name} must be >= 8.0, got {gap}");
                    }
                } else {
                    saw_wrapped = true;
                    let vgap = (b.y - a.bottom()).max(a.y - b.bottom());
                    assert!(vgap >= 8.0 - 0.01, "different-row vertical gap between {a_name} and {b_name} must be >= 8.0, got {vgap}");
                }
            }
        }
        assert!(saw_wrapped, "expected Deny and steer to wrap onto a second row at 390 coarse");
    }

    /// Seven logical pixels per character at every size, so layout lands on whole pixels.
    struct Grid;

    impl TextMeasurer for Grid {
        fn measure_width(&self, text: &str, _size: f32, _mono: bool, _weight: FontWeight) -> f32 {
            text.chars().count() as f32 * 7.0
        }
    }

    /// A drawn piece of a step row with its horizontal extent and vertical center.
    #[derive(Debug)]
    struct Piece {
        name: String,
        left: f32,
        right: f32,
        cy: f32,
        /// The right edge of the room a left text may fill.
        room_end: f32,
    }

    fn row_pieces(frame: &vf_gpui::scene::SceneFrame) -> Vec<Piece> {
        use vf_gpui::scene::DrawCommand;
        let mut pieces: Vec<Piece> = frame.all_commands().filter_map(|c| match c {
            DrawCommand::Text { x, y, text, line_height, max_width, align, .. } => {
                let w = Grid.measure_width(text, 13.0, false, FontWeight::Regular);
                let left = if *align == TextAlign::Right { x - w } else { *x };
                Some(Piece { name: text.clone(), left, right: left + w, cy: y + line_height * 0.5, room_end: x + max_width.unwrap_or(w) })
            }
            DrawCommand::Icon { id, rect, .. } => Some(Piece { name: format!("{id:?}"), left: rect.x, right: rect.right(), cy: rect.center_y(), room_end: rect.right() }),
            DrawCommand::Spinner { cx, cy, .. } => Some(Piece { name: "spinner".to_owned(), left: cx - STATUS_MARK * 0.5, right: cx + STATUS_MARK * 0.5, cy: *cy, room_end: cx + STATUS_MARK * 0.5 }),
            _ => None,
        }).collect();
        pieces.sort_by(|a, b| a.left.total_cmp(&b.left));
        pieces
    }

    fn tool_step(tool: &str, status: ToolStatus) -> ToolStep {
        ToolStep {
            node_id: 7,
            tool: tool.to_owned(),
            summary: "src/lib.rs".to_owned(),
            status,
            duration_ms: Some(1_200),
            output: String::new(),
            changed: None,
            approved_by_rule: None,
            policy_blocked: false,
            sandbox: None,
            sandbox_allowed_once: false,
            request_preview: None,
            plugin_page: None,
            live_tail: None,
            started_ms: 0,
        }
    }

    #[test]
    fn step_rows_share_one_shell_on_fine_and_coarse_pointers() {
        // Each case lists piece pairs and the gap from the right edge of the first to the left
        // edge of the second. `room:` measures from the room a left text may fill, so a
        // truncated text keeps the same gap to the right cluster.
        type Draw = Box<dyn Fn(&mut SceneBuilder, &Palette2026, f32, f32, f32, bool) -> f32>;
        let failed_tool = || {
            let mut step = tool_step("edit", ToolStatus::Failed);
            step.plugin_page = Some("receipts".to_owned());
            step.policy_blocked = true;
            step.approved_by_rule = Some("Allow edits".to_owned());
            step.changed = Some(ChangedFile { path: "src/lib.rs".to_owned(), added: 3, removed: 1 });
            step
        };
        let cases: Vec<(&str, Draw, Vec<(&str, &str, f32)>)> = vec![
            ("work row", Box::new(|scene, pal, x, w, h, _| {
                let seg = WorkSegment { ordinal: 0, items: Vec::new(), steps: 5, added: 3, removed: 1, failed: 2,
                    active_tools: 0, first_changed_path: Some("src/a.rs".to_owned()), current: None };
                let current = ("read".to_owned(), "src/main.rs".to_owned());
                render_work_row(scene, pal, &Grid, &seg, Some(&current), 1, x, 0.0, w, false, h)
            }), vec![("Steps", "5", STEP_ICON_GAP), ("5", "steps", STEP_PAIR_GAP), ("steps", "read", STEP_GAP),
                ("read", "src/main.rs", STEP_GAP), ("room:src/main.rs", "pill", STEP_GAP), ("pill+", "+3", CHANGE_PILL_PAD_X),
                ("+3", "−1", CHANGE_COUNT_GAP), ("pill", "X", STEP_GAP), ("X", "2", STEP_PAIR_GAP), ("2", "end", 0.0)]),
            ("tool row with every status item", Box::new(move |scene, pal, x, w, h, _| {
                render_tool_row(scene, pal, &Grid, &failed_tool(), x, 0.0, w, false, false, 0, h, None)
            }), vec![("edit", "src/lib.rs", STEP_GAP), ("room:src/lib.rs", "X", STEP_GAP), ("X", "+3", STEP_GAP),
                ("+3", "−1", CHANGE_COUNT_GAP), ("−1", "ShieldCheck", STEP_GAP), ("ShieldCheck", "Eye", STEP_GAP),
                ("Eye", "1.2s", STEP_GAP), ("1.2s", "key", STEP_GAP), ("key", "end", 0.0)]),
            ("running tool row", Box::new(|scene, pal, x, w, h, _| {
                render_tool_row(scene, pal, &Grid, &tool_step("grep", ToolStatus::Running), x, 0.0, w, false, true, 0, h, None)
            }), vec![("ChevRight", "Box", STEP_CHEVRON_SLOT - STEP_CHEVRON_ICON), ("grep", "src/lib.rs", STEP_GAP),
                ("room:src/lib.rs", "spinner", STEP_GAP), ("spinner", "1.2s", STEP_GAP), ("1.2s", "end", 0.0)]),
            ("unknown tool row", Box::new(|scene, pal, x, w, h, _| {
                let step = ToolStep { duration_ms: None, ..tool_step("edit", ToolStatus::Unknown) };
                render_tool_row(scene, pal, &Grid, &step, x, 0.0, w, false, true, 0, h, None)
            }), vec![("edit", "src/lib.rs", STEP_GAP), ("room:src/lib.rs", "step:unknown", STEP_GAP), ("step:unknown", "end", 0.0)]),
            ("skipped tool row", Box::new(|scene, pal, x, w, h, _| {
                let step = ToolStep { duration_ms: None, ..tool_step("bash", ToolStatus::Skipped) };
                render_tool_row(scene, pal, &Grid, &step, x, 0.0, w, false, true, 0, h, None)
            }), vec![("bash", "src/lib.rs", STEP_GAP), ("room:src/lib.rs", "step:skipped", STEP_GAP), ("step:skipped", "end", 0.0)]),
            ("summary row", Box::new(|scene, pal, x, w, h, _| {
                let row = SummaryRow { node_id: 3, text: "Kept the retry plan", tokens: Some((120_000, 8_000)), handoff: None };
                render_summary_row(scene, pal, &Grid, &row, x, 0.0, w, false, h)
            }), vec![("Handoff", "Summary", STEP_ICON_GAP), ("Summary", "Kept the retry plan", STEP_GAP),
                ("room:Kept the retry plan", "tokens", STEP_GAP), ("tokens", "end", 0.0)]),
            ("failed hand off row", Box::new(|scene, pal, x, w, h, _| {
                let failed = HandoffRow::Failed("Context too small".to_owned());
                let row = SummaryRow { node_id: 3, text: "", tokens: None, handoff: Some(&failed) };
                render_summary_row(scene, pal, &Grid, &row, x, 0.0, w, false, h)
            }), vec![("Hand off failed", "Context too small", STEP_GAP), ("room:Context too small", "retry", STEP_GAP), ("retry", "end", 0.0)]),
            ("thought row", Box::new(|scene, pal, x, w, h, _| {
                render_thought_row(scene, pal, &Grid, 4, Some(2_000), false, true, x, 0.0, w, false, h)
            }), vec![("ChevRight", "Spark", STEP_CHEVRON_SLOT - STEP_CHEVRON_ICON), ("Spark", "Thought 2.0s", STEP_ICON_GAP)]),
            ("live stage row", Box::new(|scene, pal, x, w, h, _| {
                render_live_stage_row(scene, pal, &Grid, "Loading model", Some(3_000), StepRow::new(x, 0.0, w, h), 0)
            }), vec![("spinner", "Loading model", STEP_ICON_GAP + (STEP_ICON - STATUS_MARK) * 0.5), ("3.0s", "end", 0.0)]),
            ("wake row", Box::new(|scene, pal, x, w, _, coarse| {
                let wake = vf_harness_proto::jobs::JobWakeMeta { job_id: "j".to_owned(), call_node_id: 9, command: "cargo watch".to_owned(), reason: "exited 0".to_owned() };
                render_wake_row(scene, pal, &Grid, 1, &wake, x - STEP_ROW_BLEED, 0.0, w + STEP_ROW_BLEED * 2.0, false, coarse, false, false)
            }), vec![("Terminal", "cargo watch", STEP_ICON_GAP), ("cargo watch", "exited 0", STEP_GAP)]),
            // The command gets the room the reason leaves, so the room ends one reason and one
            // gap past the end of the command's share.
            ("hovered wake row truncated", Box::new(|scene, pal, x, w, _, coarse| {
                let wake = vf_harness_proto::jobs::JobWakeMeta { job_id: "j".to_owned(), call_node_id: 9,
                    command: "cargo watch --workspace --all-targets --exec 'test --release --locked'".repeat(4), reason: "exited 0".to_owned() };
                render_wake_row(scene, pal, &Grid, 1, &wake, x - STEP_ROW_BLEED, 0.0, w + STEP_ROW_BLEED * 2.0, true, coarse, false, false)
            }), vec![("Terminal", "cargo", STEP_ICON_GAP), ("wake room", "rewind", WAKE_KEY_GAP)]),
        ];
        let pal = Palette2026::for_mode(vf_gpui::theme::ThemeMode::Light);
        // Wide desktop column, and a phone column with a coarse pointer.
        for (x, w, coarse) in [(240.0_f32, 720.0_f32, false), (24.0, 342.0, true)] {
            let h = crate::tokens::pointer_size(28.0, coarse);
            for (name, draw, gaps) in &cases {
                // At 2x the half pixel marks land on the device grid unchanged.
                let mut scene = SceneBuilder::new(1440.0, 200.0, 2.0);
                let bottom = draw(&mut scene, &pal, x, w, h, coarse);
                let frame = scene.finish();
                let pieces = row_pieces(&frame);
                let cy = h * 0.5;
                // The chevron glyph sits half a pixel above its box on purpose.
                for piece in pieces.iter().filter(|p| !p.name.starts_with("Chev")) {
                    assert!((piece.cy - cy).abs() < 0.01, "{name} at {w}: {} is centered at {} not {cy}", piece.name, piece.cy);
                    assert!(name.ends_with("truncated") || !piece.name.contains('…'), "{name} at {w}: {} is truncated", piece.name);
                }
                assert!((bottom - h).abs() < 0.01, "{name} at {w}: row height");
                let min_hit = if coarse { 44.0 } else { 28.0 };
                let row_targets = ["turn:toggle_step", "turn:toggle_work", "turn:hover", "view:page"];
                for region in frame.hit_regions.iter().filter(|r| row_targets.contains(&r.action.as_str())) {
                    assert!(region.rect.h >= min_hit, "{name} at {w}: {} is {} high", region.action, region.rect.h);
                }
                let find = |key: &str| -> (f32, f32) {
                    let region = |action: &str| frame.hit_regions.iter().find(|r| r.action == action).map(|r| r.rect);
                    match key {
                        "end" => (x + w, x + w),
                        "pill" | "pill+" => region("topbar:changes").map(|r| (r.x, r.right())).expect("pill"),
                        "retry" => region("composer:handoff_now").map(|r| (r.x, r.right())).expect("retry"),
                        "step:unknown" | "step:skipped" => region(key).map(|r| (r.x, r.right())).expect("status mark"),
                        "key" => region("view:page").map(|r| (r.x, r.right())).expect("plugin key"),
                        "wake room" => {
                            let cmd = pieces.iter().find(|p| p.name.starts_with("cargo")).expect("command");
                            let end = cmd.room_end + STEP_GAP + Grid.measure_width("exited 0", 13.0, false, FontWeight::Regular);
                            (end, end)
                        }
                        "rewind" => region("turn:rewind").map(|r| (r.x, r.right())).expect("rewind key"),
                        "tokens" => pieces.iter().find(|p| p.name.contains('→')).map(|p| (p.left, p.right)).expect("tokens"),
                        _ => {
                            let (room, text) = key.strip_prefix("room:").map_or((false, key), |t| (true, t));
                            let piece = pieces.iter().find(|p| p.name == text || (text == "cargo" && p.name.starts_with("cargo")))
                                .unwrap_or_else(|| panic!("{name} at {w}: no {text} in {pieces:?}"));
                            (piece.left, if room { piece.room_end } else { piece.right })
                        }
                    }
                };
                for (a, b, gap) in gaps {
                    let a_edge = if *a == "pill+" { find(a).0 } else { find(a).1 };
                    let actual = find(b).0 - a_edge;
                    assert!((actual - gap).abs() < 0.01, "{name} at {w}: {a} to {b} is {actual}, want {gap}");
                }
            }
        }
    }

    #[test]
    fn spine_stops_four_pixels_from_each_visible_mark() {
        use vf_gpui::scene::DrawCommand;
        let pal = Palette2026::for_mode(vf_gpui::theme::ThemeMode::Light);
        let stage = Rect::new(0.0, 40.0, 1280.0, 900.0);
        let (axis_x, _) = single_axis_bounds(stage.x, stage.w, false);
        let spine_x = axis_x - SPINE_OFFSET_X;
        let finished = |id: i64, fork: bool| {
            let mut t = turn(&[B::Text("done")], false);
            t.node_id = id;
            t.is_fork = fork;
            t
        };
        let mut approval = turn(&[B::Text("Need permission."), B::Approval], false);
        approval.node_id = 30;
        let mut error = turn(&[B::Text("Failed."), B::Error], false);
        error.node_id = 40;
        error.is_error = true;
        let mut live = turn(&[B::Live, B::Text("Working")], true);
        live.node_id = 50;
        // The cross ink spans 3.5 to 12.5 of its 16 unit box with round caps.
        let cross_ink = |rect: Rect| rect.h * 4.5 / 16.0;
        let cases: Vec<(&str, Vec<StreamTurn>, usize)> = vec![
            ("fork above a dot", vec![finished(10, true), finished(11, false)], 1),
            ("dot above a fork", vec![finished(10, false), finished(11, true)], 1),
            ("approval end", vec![approval], 1),
            ("error end", vec![error], 1),
            ("live end", vec![live], 1),
        ];
        for (name, turns, spans) in cases {
            let mut scene = SceneBuilder::new(1280.0, 940.0, 2.0);
            render_work_stream(&mut scene, &pal, &Fixed, stage, 0.0, &turns, None, None,
                &mut StreamFold::default(), &mut Vec::new(), 0, false, 100.0, false, false, Keycaps::default(), false, None);
            let frame = scene.finish();
            // Vertical extent of each visible mark on the spine.
            let mut marks: Vec<(f32, f32)> = Vec::new();
            let mut spine: Vec<Rect> = Vec::new();
            for c in frame.all_commands() {
                match c {
                    DrawCommand::FillRect { rect, color, .. } if (rect.x - spine_x).abs() < 0.01 && (rect.w - SPINE_W).abs() < 0.01 => spine.push(*rect),
                    DrawCommand::FillRect { rect, color, .. } if *color == pal.fg1.to_css() && (rect.w - TURN_NODE_R * 2.0).abs() < 0.01 => marks.push((rect.y, rect.bottom())),
                    DrawCommand::FillRect { rect, color, .. } if *color == pal.amber_dot.to_css() => marks.push((rect.y, rect.bottom())),
                    DrawCommand::Icon { id: IconId::X, rect, .. } if rect.w == ERROR_MARK => {
                        let cy = rect.center_y();
                        marks.push((cy - cross_ink(*rect), cy + cross_ink(*rect)));
                    }
                    DrawCommand::Spinner { cy, radius, .. } => marks.push((cy - radius - ICON_STROKE * 0.5, cy + radius + ICON_STROKE * 0.5)),
                    DrawCommand::Path { d, color, .. } if *color == pal.fg1.to_css() => {
                        let ys: Vec<f32> = d.split(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-'))
                            .filter_map(|n| n.parse().ok()).skip(1).step_by(2).collect();
                        let (top, bottom) = ys.iter().fold((f32::MAX, f32::MIN), |(a, b), &y| (a.min(y), b.max(y)));
                        marks.push((top, bottom));
                    }
                    _ => {}
                }
            }
            let spine: Vec<Rect> = spine.into_iter().filter(|r| r.h > 2.0).collect();
            assert!(spine.len() >= spans, "{name}: spine {spine:?}");
            let r = spine[0];
            let above = marks.iter().filter(|m| m.1 <= r.y + 0.01).map(|m| m.1).fold(f32::MIN, f32::max);
            assert!((r.y - above - SPINE_MARK_GAP).abs() < 0.01, "{name}: start gap {}", r.y - above);
            if let Some(&(top, _)) = marks.iter().filter(|m| m.0 >= r.bottom() - 0.01).min_by(|a, b| a.0.total_cmp(&b.0)) {
                // The spinner and cross edges are not on the device grid, so the spine end
                // snaps within half a device pixel.
                let gap = top - r.bottom();
                assert!((gap - SPINE_MARK_GAP).abs() <= 0.25, "{name}: end gap {gap}");
            }
        }
    }

    #[test]
    fn stream_vertical_rhythm_gaps_follow_the_ladder() {
        use vf_gpui::scene::{ContextKind, DrawCommand};
        // Each case draws turns and lists measured gaps between drawn edges with the value the
        // reader must see.
        let pal = Palette2026::for_mode(vf_gpui::theme::ThemeMode::Light);
        let stage = Rect::new(0.0, 40.0, 1280.0, 2000.0);
        let render = |turns: &[StreamTurn], fold: &mut StreamFold| {
            let mut scene = SceneBuilder::new(1280.0, 2040.0, 2.0);
            render_work_stream(&mut scene, &pal, &Fixed, stage, 0.0, turns, None, None, fold,
                &mut Vec::new(), 0, false, 100.0, false, false, Keycaps::default(), false, None);
            scene.finish()
        };
        let prompt = |frame: &vf_gpui::scene::SceneFrame, node: i64| frame.hit_regions.iter()
            .find(|h| h.id == format!("turn:prompt:{node}")).map(|h| h.rect).expect("prompt block");
        let prose = |frame: &vf_gpui::scene::SceneFrame, node: i64, block: usize| frame.context_regions.iter()
            .find(|c| c.kind == ContextKind::Message && c.payload == format!("{node}:{block}")).map(|c| c.rect).expect("reply text");
        let rows = |frame: &vf_gpui::scene::SceneFrame, action: &str| {
            let mut rows: Vec<Rect> = frame.hit_regions.iter().filter(|h| h.action == action).map(|h| h.rect).collect();
            rows.sort_by(|a, b| a.y.total_cmp(&b.y));
            rows
        };
        let text_box = |frame: &vf_gpui::scene::SceneFrame, needle: &str| frame.all_commands().find_map(|c| match c {
            DrawCommand::Text { x, y, text, line_height, .. } if text == needle => Some(Rect::new(*x, *y, 0.0, *line_height)),
            _ => None,
        }).expect("narration text");
        let with_id = |mut t: StreamTurn, id: i64| { t.node_id = id; t };

        let mut cases: Vec<(&str, Vec<(f32, f32)>)> = Vec::new();

        // Turn to turn, and the prompt block to body text.
        let turns = vec![with_id(turn(&[B::Text("first reply")], false), 1), with_id(turn(&[B::Text("second reply")], false), 2)];
        let frame = render(&turns, &mut StreamFold::default());
        cases.push(("prompt to body text", vec![(prose(&frame, 1, 0).y - prompt(&frame, 1).bottom(), 12.0)]));
        cases.push(("turn to turn", vec![(prompt(&frame, 2).y - prose(&frame, 1, 0).bottom(), 24.0)]));

        // The prompt block to a work row and to a single step row.
        let work = with_id(turn(&[B::T, B::Tool("read", ToolStatus::Done, false), B::Text(LONG_REPLY)], false), 3);
        let frame = render(std::slice::from_ref(&work), &mut StreamFold::default());
        cases.push(("prompt to work row", vec![(rows(&frame, "turn:toggle_work")[0].y - prompt(&frame, 3).bottom(), 6.0)]));
        let step = with_id(turn(&[B::Tool("read", ToolStatus::Done, false), B::Text(LONG_REPLY)], false), 4);
        let frame = render(std::slice::from_ref(&step), &mut StreamFold::default());
        cases.push(("prompt to step row", vec![(rows(&frame, "turn:toggle_step")[0].y - prompt(&frame, 4).bottom(), 6.0)]));

        // A card between two paragraphs.
        let card = with_id(turn(&[B::Text("before the card"), B::Error, B::Text(LONG_REPLY)], false), 5);
        let frame = render(std::slice::from_ref(&card), &mut StreamFold::default());
        let (above, below) = (prose(&frame, 5, 0), prose(&frame, 5, 2));
        let card_rect = frame.all_commands().filter_map(|c| match c {
            DrawCommand::FillRect { rect, .. } | DrawCommand::StrokeRect { rect, .. } => Some(*rect),
            _ => None,
        }).filter(|r| r.y >= above.bottom() - 0.01 && r.bottom() <= below.y + 0.01)
            .max_by(|a, b| a.h.total_cmp(&b.h)).expect("error card");
        cases.push(("card gaps", vec![(card_rect.y - above.bottom(), 12.0), (below.y - card_rect.bottom(), 12.0)]));

        // The prompt block straight to a card and to an image.
        let lone_card = with_id(turn(&[B::Error], false), 7);
        let frame = render(std::slice::from_ref(&lone_card), &mut StreamFold::default());
        let head = prompt(&frame, 7);
        let card_top = frame.all_commands().filter_map(|c| match c {
            DrawCommand::FillRect { rect, .. } | DrawCommand::StrokeRect { rect, .. } if rect.y >= head.bottom() - 0.01 => Some(*rect),
            _ => None,
        }).max_by(|a, b| a.h.total_cmp(&b.h)).expect("error card").y;
        cases.push(("prompt to card", vec![(card_top - head.bottom(), 12.0)]));
        let mut image = turn(&[], false);
        image.node_id = 8;
        image.blocks = vec![TurnBlock::Images(ToolImageBlock {
            call_node_id: 30,
            images: vec![StreamAttachment { name: "shot.png".to_owned(), content_hash: "a".repeat(64),
                mime: "image/png".to_owned(), size: Some([320, 200]), byte_len: 1 }],
            duration_ms: None,
        })];
        image.ends_ms = vec![0];
        let frame = render(std::slice::from_ref(&image), &mut StreamFold::default());
        let thumb = frame.hit_regions.iter().find(|h| h.action == "viewer:open").map(|h| h.rect).expect("image");
        cases.push(("prompt to image", vec![(thumb.y - prompt(&frame, 8).bottom(), 12.0)]));

        // Short prose between two steps splits them into separate step rows with standard 8 px gaps.
        let split_turn = with_id(turn(&[B::Tool("read", ToolStatus::Done, false), B::Text("short note"),
            B::Tool("bash", ToolStatus::Done, false), B::Text(LONG_REPLY)], false), 6);
        let frame = render(std::slice::from_ref(&split_turn), &mut StreamFold::default());
        let steps = rows(&frame, "turn:toggle_step");
        let note = text_box(&frame, "short note");
        let before = steps.iter().filter(|r| r.bottom() <= note.y + 0.01).map(|r| r.bottom()).fold(f32::MIN, f32::max);
        let after = steps.iter().filter(|r| r.y >= note.bottom() - 0.01).map(|r| r.y).fold(f32::MAX, f32::min);
        cases.push(("mid-turn prose split gaps", vec![(note.y - before, 8.0), (after - note.bottom(), 8.0)]));

        for (name, gaps) in cases {
            for (measured, want) in gaps {
                assert!((measured - want).abs() < 0.01, "{name}: gap {measured}, want {want}");
            }
        }
    }
}
