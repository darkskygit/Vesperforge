#[path = "member.rs"]
pub mod member;
#[path = "team.rs"]
pub mod team;

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use vf_gpui::boundary::PluginHealthState;
use vf_gpui::input::{
    CursorKind, HostAction, InteractionState, KeyChord, KeyContext, KeyRouteResult,
    KeyRouter, ReservedAction, hit_test, hit_test_touch,
};
use vf_gpui::layout::Rect;
use vf_gpui::motion::{MotionCause, PresenceTable, SpringSpec, SpringValue};
use vf_gpui::scroll::{ScrollAxes, ScrollDelta, ScrollId, ScrollRegion, ScrollRouter, WheelInput};
use vf_gpui::scene::SceneFrame;
use vf_gpui::text::CachedTextMeasurer;
use vf_gpui::theme::{ThemeMode, ThemeTokenStore};
use vf_gpui::virtual_list::{VirtualItemMetrics, VirtualListState};
use vf_harness_proto::events::{
    ActionResponse, ApprovalDecision, ApprovalId, RunPhase, ServerEventEnvelope,
};
use vf_harness_proto::expr::{EvalBudget, EvalContext, eval_expr, eval_template};
use vf_harness_proto::rollback::{
    FileRollbackBlocked, FileRollbackChoice, FileRollbackDiff, FileRollbackOutcome,
    FileRollbackPlan, FileRollbackResult, FileRollbackVersion,
};
use vf_harness_proto::tree::NodeKind;
use vf_harness_proto::view::ViewAction;
use crate::state::ToastTone;

use crate::composer::{
    AttachmentUploadState, BUILTIN_SLASH_COMMANDS, ComposerKeyOutcome, ComposerRoute,
    ComposerState, DraftAttachment, ForkEditTarget, ProjectSlashCommand, SendTarget, can_queue,
    composer_route,
};
use crate::dialogs::{
    ElevationRequest, QueuedSecurityDialog, SecurityDialogQueue, TrustApplyState,
    handle_dialog_key, trigger_approve_action, trigger_safe_action,
};
use crate::ring0::{display_title, session_display_title};
use crate::rollback::{
    DiffLoad, DiffTab, RollbackDialog, RollbackFocus, RollbackKeyOutcome, RollbackPhase,
    RollbackRequest,
};
use crate::state::{
    AttachmentBlobRef, ClientIntent, ClientState, PathSnapshot, SandboxDecisionState,
    SandboxUiDetails, SessionPage, SessionSnapshot, SessionSummary, SubmitKind, ToastMessage,
    abbreviate_home, grant_allows_elevation,
};
use crate::surfaces::{Dismiss, LayerKind, SurfaceId};
use crate::view_renderer::{PageFrame, PageInteraction, ViewButtonAction};

mod actions;
mod turn_detail;
mod composer_flow;
mod draft_flow;
mod global_pages;
mod keys;
pub(crate) mod plugin_pages;
pub(crate) use plugin_runs::PluginRunRequest;
mod plugin_runs;
mod team_flow;
pub(crate) use team_flow::{ArchiveTeam, RetireMember};
mod review;
mod rewind;
mod tree_flow;
pub(crate) mod sessions;

use self::composer_flow::{PendingForkEdit, PendingForkEditKind};
pub use self::rewind::PendingPreflight;
pub use self::review::ReviewReply;


use self::sessions::{LIVE_REFRESH_MS, SessionListView};

fn split_slash(text: &str) -> Option<(&str, &str)> {
    if !text.starts_with('/') {
        return None;
    }
    let (name, args) = text.split_once(char::is_whitespace).unwrap_or((text, ""));
    Some((name, args.trim_start()))
}

/// Attachment metadata forwarded from browser paste or drag-and-drop.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttachmentMeta {
    pub id: String,
    pub name: String,
    pub mime: String,
    pub byte_len: u64,
    #[serde(default)]
    pub width: Option<u32>,
    #[serde(default)]
    pub height: Option<u32>,
    /// Handle of the browser's local preview bitmap.
    #[serde(default)]
    pub preview: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum PresenceKey {
    CommandPalette,
    Dialog,
    Rename,
    RowMenu,
    TurnMenu,
    Launchpad,
    FirstPrompt,
    HostMenu,
    ContextPopover,
    ModelMenu,
    DeckMenu,
    SplitMenu,
    MentionMenu,
    ProcessesPopover,
    TreeNavigator,
    LeftDrawer,
    RightDrawer,
    Toast,
    Btw,
    ContextMenu,
}

#[derive(Clone, Debug)]
pub(crate) enum PresenceSnapshot {
    Unit,
    LeftOverlay,
    Dialog(crate::workbench::DialogKind, std::rc::Rc<[vf_gpui::scene::DrawCommand]>, Option<Rect>),
    Rename(String, Rect, String),
    RowMenu(String, Rect, Rect, bool),
    Turn(i64),
    Launchpad(std::rc::Rc<[vf_gpui::scene::DrawCommand]>),
    Palette(String, crate::palette::PaletteList, usize),
    Context(Rect, crate::deck_popovers::ContextPopover),
    Model(Rect, crate::deck_popovers::ModelMenu),
    Deck(Rect, crate::deck::DeckMenu),
    Split(crate::stream::DeferredSplitMenu),
    Mention(Rect, bool, Vec<crate::mention_menu::MentionItem>, usize),
    Processes(Rect, Vec<vf_harness_proto::jobs::JobView>, Option<usize>),
    Tree(Box<crate::tree_nav::TreeSnapshot>),
    Right(crate::inspector::RightStageMode),
    Btw(Rect, Box<crate::btw_card::BtwCard>),
    Toast(crate::state::ToastMessage, Option<crate::state::ToastAction>),
    ContextMenu(Box<crate::context_menu::ContextMenu>),
}

impl PresenceSnapshot {
    fn same_anchor(&self, next: &Self) -> bool {
        match (self, next) {
            (Self::Rename(a, ..), Self::Rename(b, ..)) | (Self::RowMenu(a, ..), Self::RowMenu(b, ..)) => a == b,
            (Self::Turn(a), Self::Turn(b)) => a == b,
            (Self::Deck(_, a), Self::Deck(_, b)) => a.kind == b.kind,
            (Self::Split(a), Self::Split(b)) => a.approval_id == b.approval_id,
            (Self::Mention(_, a, _, _), Self::Mention(_, b, _, _)) => a == b,
            (Self::Btw(_, a), Self::Btw(_, b)) => a.req == b.req,
            (Self::Toast(a, ax), Self::Toast(b, bx)) => a == b && ax == bx,
            (Self::ContextMenu(a), Self::ContextMenu(b)) => a.at == b.at,
            _ => true,
        }
    }
}

struct ScrollMotion {
    id: ScrollId,
    horizontal: bool,
    spring: SpringValue,
    wheel_target: Option<f64>,
}

struct TouchScroll {
    origin: (f32, f32),
    last: (f32, f32),
    pressed: Option<String>,
    axis: Option<bool>,
    region: Option<ScrollId>,
    samples: std::collections::VecDeque<(u64, f32, f32)>,
    clicks: u8,
    hold_at: Option<u64>,
    /// The long press opened a context menu, so the release is not a tap.
    held: bool,
}

fn scroll_region(id: &str, rect: Rect, axes: ScrollAxes, offset: f32, max: f32, modal: bool) -> ScrollRegion {
    let region = ScrollRegion::new(ScrollId::new(id), rect, axes);
    let region = if axes == ScrollAxes::Horizontal {
        region.with_content(rect.w + max, rect.h).with_offset(offset, 0.0)
    } else {
        region.with_content(rect.w, rect.h + max).with_offset(0.0, offset)
    };
    if modal { region.modal() } else { region }
}

/// Incoming browser/host UI event dispatched to `VfWebApp`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum UiEvent {
    GlobalRoute { route: Option<crate::global_stage::GlobalRoute> },
    GlobalSettings { payload: String },
    PluginReply {
        kind: plugin_pages::PluginRequest,
        plugin_id: String,
        request: String,
        status: u16,
        payload: String,
    },
    PointerMove {
        x: f32,
        y: f32,
    },
    PointerDown {
        x: f32,
        y: f32,
        #[serde(default)]
        clicks: u8,
        #[serde(default)]
        shift: bool,
        #[serde(default)]
        mod_primary: bool,
        #[serde(default)]
        button: u8,
        #[serde(default)]
        touch: bool,
    },
    PointerUp {
        x: f32,
        y: f32,
    },
    TouchStart { x: f32, y: f32, clicks: u8 },
    /// A right click on the canvas, or a long press when `touch`.
    ContextMenu {
        x: f32,
        y: f32,
        #[serde(default)]
        touch: bool,
    },
    TouchMove { x: f32, y: f32 },
    TouchEnd { x: f32, y: f32, cancelled: bool },
    /// The pointer left the window.
    PointerLeave,
    Wheel {
        x: f32,
        y: f32,
        #[serde(default)]
        delta_x: f32,
        delta_y: f32,
        #[serde(default)]
        delta_mode: u8,
    },
    PluginRunReply {
        session_uid: String,
        op: String,
        run_id: Option<i64>,
        message: Option<String>,
    },
    EphemeralInput {
        id: String,
        purpose: String,
        text: String,
        #[serde(default)]
        is_composing: bool,
    },
    EphemeralKeyDown {
        id: String,
        purpose: String,
        key: String,
        #[serde(default)]
        shift: bool,
        #[serde(default)]
        mod_primary: bool,
    },
    EphemeralBlur {
        id: String,
        purpose: String,
    },
    KeyDown {
        mod_primary: bool,
        ctrl: bool,
        alt: bool,
        shift: bool,
        key: String,
        #[serde(default)]
        repeat: bool,
    },
    Tick {
        now_ms: u64,
    },
    ComposerInput {
        text: String,
    },
    /// Lines the host's text field wraps `text` to at `width`.
    ComposerWrap {
        text: String,
        width: f32,
        lines: usize,
    },
    ClearTextSelection,
    ComposerFocus {
        focused: bool,
    },
    ComposerComposition {
        active: bool,
    },
    ComposerKeyDown {
        key: String,
        shift: bool,
        #[serde(default)]
        key_code: u32,
        is_composing: bool,
        /// `Alt`, `Ctrl` or `Meta` is held.
        #[serde(default)]
        modified: bool,
        /// Text is selected, or the caret has a newline before it (`ArrowUp`) or after it (`ArrowDown`).
        #[serde(default)]
        inner: bool,
    },
    ComposerPasteFiles {
        files: Vec<AttachmentMeta>,
    },
    StageDragOver {
        active: bool,
    },
    StageDropFiles {
        files: Vec<AttachmentMeta>,
    },
    ComposerAttachmentUpdated {
        id: String,
        state: AttachmentUploadState,
    },
    ComposerAttachmentRemoved {
        id: String,
    },
    /// `GET /v1/models` or an evict answered with fresh model status.
    ModelsLoaded {
        page: crate::state::ModelCatalogPage,
        /// Set when the request behind the list failed, such as an unload the server refused.
        #[serde(default)]
        error: Option<String>,
    },
    /// Directory completions returned by `GET /v1/fs/dirs`.
    FsDirsLoaded {
        seq: u64,
        response: crate::state::FsDirsResponse,
    },
    /// The first page of `GET /v1/sessions`, read at wall clock `now_ms`.
    SessionsLoaded {
        page: SessionPage,
        now_ms: u64,
    },
    SessionsFailed,
    ArchivedSessionsLoaded {
        page: SessionPage,
    },
    ArchivedSessionsFailed,
    SessionListAborted {
        archived: bool,
    },
    SessionArchiveStale,
    RestoreCollapsedGroups {
        groups: Vec<String>,
    },
    /// The list may be out of date. The next frame reads it unless a read is in flight.
    SessionsStale,
    /// The row `PATCH /v1/sessions/{uid}` returned.
    SessionUpdated {
        summary: SessionSummary,
        #[serde(default)]
        archive_requested: bool,
    },
    SessionUpdateFailed {
        session_uid: String,
        #[serde(default)]
        code: Option<String>,
        message: String,
    },
    /// `POST /v1/sessions` failed for a reason other than a missing sign-in.
    SessionCreateFailed {
        message: String,
    },
    /// The rename field closed. `None` cancels.
    SessionTitleEdited {
        session_uid: String,
        title: Option<String>,
    },
    /// The HTTP response for a `resolve` command completed.
    ApprovalResolved {
        approval: ApprovalId,
        decision: ApprovalDecision,
        ok: bool,
        #[serde(default)]
        message: Option<String>,
    },
    /// Updated session approval rules returned by `DELETE`/`POST .../approvals/{id}`.
    SessionRulesUpdated {
        session_uid: String,
        session_rules: Vec<vf_harness_proto::events::SessionRuleView>,
        #[serde(default)]
        revoked_id: Option<String>,
        #[serde(default)]
        revoked_label: Option<String>,
        #[serde(default)]
        restored: bool,
    },
    /// Workspace files returned by `GET /v1/sessions/{uid}/files`.
    WorkspaceFilesLoaded {
        session_uid: String,
        query: String,
        files: Vec<String>,
    },
    /// Workspace skills returned by `GET /v1/sessions/{uid}/skills`.
    WorkspaceSkillsLoaded {
        session_uid: String,
        skills: Vec<crate::state::SkillEntry>,
    },
    /// Revoke or restore session rule failed.
    SessionRuleOpFailed {
        message: String,
    },
    /// The page became hidden or visible.
    Visibility {
        hidden: bool,
    },
    /// The branch event stream opened, at load or after it broke.
    EventStreamOpened,
    /// The branch snapshot a `FetchExportSnapshot` asked for.
    ExportSnapshotLoaded {
        snapshot: String,
        title: String,
        copy: bool,
        file_name: String,
    },
    /// The saved `Notify when away` choice, or the browser's answer to the permission request.
    NotifyAway {
        enabled: bool,
    },
    /// One frame of the stream of side question `req`.
    BtwFrame {
        req: u64,
        frame: vf_harness_proto::events::BtwFrame,
    },
    /// The stream of side question `req` failed or closed before its last frame.
    BtwFailed {
        req: u64,
        message: String,
    },
    /// The answer to the `KeepBtw` of side question `req`: the new branch and its head, or why it
    /// failed. The rest repeats what the request asked for.
    BtwKept {
        req: u64,
        session_uid: String,
        ok: bool,
        #[serde(default)]
        branch: Option<String>,
        #[serde(default)]
        node: Option<i64>,
        name: String,
        #[serde(default)]
        anchor_head: Option<i64>,
        question: String,
        #[serde(default)]
        message: Option<String>,
    },
    /// The answer to message search `seq`. `None` when the request failed.
    MessageSearchLoaded {
        seq: u64,
        query: String,
        #[serde(default)]
        response: Option<vf_harness_proto::search::SearchResponse>,
        /// Wall clock time the answer arrived.
        now_ms: u64,
    },
}

/// Sub-focus target inside a focused tool card for `Tab` navigation.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CardFocusItem {
    Raw,
    CopyFrozenArgs,
    AllowOnce,
    Deny,
}

/// What a hidden page shows in its tab title and icon.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AwayMark {
    /// The run waits for the reader.
    Waiting,
    /// The run ended.
    Done,
}

/// A rewind of a turn with file changes: once the file rollback lands, the head moves back.
const APPROVAL_REARM_MS: u64 = 500;

#[derive(Clone, Debug, PartialEq, Eq)]
struct DenyAndSteerBinding {
    session_uid: String,
    branch_id: String,
    run_id: i64,
    turn_key: String,
    approval: ApprovalId,
    armed_at_ms: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct PendingDenyAndSteer {
    session_uid: String,
    branch_id: String,
    run_id: i64,
    turn_key: String,
    approval: ApprovalId,
}

/// Theme styling synced to the native DOM `<textarea>` overlay.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ComposerDomTheme {
    pub foreground: String,
    pub muted_foreground: String,
    pub font_sans: String,
    pub font_size_px: f32,
    pub line_height_px: f32,
    pub ui_font_size_px: f32,
    pub mono_font_size_px: f32,
}

/// Independent revisions for the two paint layers and their DOM anchors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrameDirtyMask {
    pub content_rev: u64,
    pub overlay_rev: u64,
    pub anchors_rev: u64,
}

/// Complete frame payload consumed by `boot.js` or host tests.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RenderedAppFrame {
    pub scene: SceneFrame,
    pub content_unchanged: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content_damage: Option<Rect>,
    pub overlay_unchanged: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scrim: Option<crate::ui::surface::ScrimPlateSpec>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub float_plates: Vec<crate::ui::surface::FloatPlateSpec>,
    pub composer_text: String,
    pub composer_placeholder: String,
    pub composer_disabled: bool,
    pub composer_theme: ComposerDomTheme,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ephemeral_opacity: Option<f32>,
    pub safe_mode: bool,
    pub title: String,
    #[serde(default)]
    pub security_dialog_open: bool,
    #[serde(default)]
    pub reduced_motion: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_timer_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub live_announcement: Option<String>,
    /// Clip rect of the composer while a layout transition animates (section 4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub composer_clip: Option<Rect>,
    /// The draft has more lines than the composer shows. Until then the composer never scrolls.
    #[serde(default)]
    pub composer_scrolls: bool,
    /// Reads and queued submits the shell runs without a user event.
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        serialize_with = "serialize_frame_intents"
    )]
    pub intents: Vec<ClientIntent>,
    /// Set while the page is hidden and a run needs the reader or ended.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub away: Option<AwayMark>,
}

fn serialize_frame_intents<S>(intents: &[ClientIntent], serializer: S) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    use serde::ser::SerializeSeq;
    use vf_harness_proto::events::{ContentPart, KernelCommand};
    use vf_harness_proto::tree::{OpId, SessionAddr};

    let mut seq = serializer.serialize_seq(Some(intents.len()))?;
    for intent in intents {
        match intent {
            ClientIntent::Submit {
                session_uid,
                branch_id,
                submit,
                turn_key,
                head_node_id,
                text,
                attachment_blobs,
                op_id,
            } => {
                let addr = SessionAddr {
                    session: session_uid.clone(),
                    branch: branch_id.clone(),
                };
                let mut content = Vec::new();
                if !text.is_empty() {
                    content.push(ContentPart::Text { text: text.clone() });
                }
                content.extend(attachment_blobs.iter().map(|blob| ContentPart::Blob {
                    hash: blob.hash.clone(),
                    mime: blob.mime.clone(),
                }));
                let op = OpId(op_id.clone());
                let command = match submit {
                    SubmitKind::Prompt | SubmitKind::PlanImplement => KernelCommand::Prompt {
                        addr,
                        op,
                        content,
                        expected_head: *head_node_id,
                        turn_key: Some(turn_key.clone()),
                        plan_implement: *submit == SubmitKind::PlanImplement,
                    },
                    SubmitKind::Steer => KernelCommand::Steer {
                        addr,
                        op,
                        turn_key: turn_key.clone(),
                        content,
                    },
                };
                seq.serialize_element(&json!({ "kind": "submit", "command": command }))?;
            }
            ClientIntent::AnswerUser {
                session_uid,
                branch_id,
                op_id,
                call_node_id,
                fingerprint,
                answer,
                skipped,
            } => {
                let command = KernelCommand::AnswerUser {
                    addr: SessionAddr {
                        session: session_uid.clone(),
                        branch: branch_id.clone(),
                    },
                    op: OpId(op_id.clone()),
                    call_node_id: *call_node_id,
                    fingerprint: fingerprint.clone(),
                    answer: answer.clone(),
                    skipped: *skipped,
                };
                seq.serialize_element(&json!({ "kind": "answer_user", "command": command }))?;
            }
            other => seq.serialize_element(other)?,
        }
    }
    seq.end()
}

/// Toast with one action, shown for a limited time.
#[derive(Clone, Debug, PartialEq)]
pub struct UndoToast {
    pub text: String,
    pub action_label: String,
    pub action: String,
    pub payload: String,
    pub until_ms: u64,
    pub tone: ToastTone,
}

/// Panel visibility and narrow-viewport drawer flags.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShellPanels {
    pub sidebar_left: bool,
    pub sidebar_right: bool,
    pub panel_bottom: bool,
    pub drawer_left_open: bool,
}

impl Default for ShellPanels {
    fn default() -> Self {
        Self {
            sidebar_left: true,
            sidebar_right: true,
            panel_bottom: false,
            drawer_left_open: false,
        }
    }
}

/// Top-level browser client application coordinating GPUI and domain state.
pub struct VfWebApp {
    pub(crate) global: crate::global_stage::GlobalStage,
    pub theme: ThemeTokenStore,
    pub mode: ThemeMode,
    pub state: ClientState,
    pub team: Option<team::TeamState>,
    pub(crate) launchpad_team: Option<team::TeamPresetOption>,
    /// The empty conversation `launchpad_team` was chosen for. Another one starts as a team again.
    pub(crate) launchpad_addr: Option<(String, String)>,
    pub(crate) team_create: Option<team_flow::TeamCreate>,
    pub(crate) retire_member: Option<RetireMember>,
    pub(crate) archive_team: Option<ArchiveTeam>,
    pub sessions: SessionListView,
    pub sessions_new_menu_open: bool,
    pub(crate) address_loading: bool,
    pub composer: ComposerState,
    pub transcript_scroll: VirtualListState,
    pub key_router: KeyRouter,
    pub measurer: CachedTextMeasurer,
    pub panels: ShellPanels,
    pub host_menu_open: bool,
    pub command_palette_open: bool,
    command_palette_selected: usize,
    pub shortcuts_open: bool,
    pub approval_dialog_open: bool,
    pub dialogs: SecurityDialogQueue,
    pub focused_node_id: Option<i64>,
    pub card_focus_item: Option<CardFocusItem>,
    pub focused_card_at_ms: Option<(i64, u64)>,
    focused_approval: Option<ApprovalId>,
    deny_and_steer_binding: Option<DenyAndSteerBinding>,
    pending_deny_and_steer: Option<PendingDenyAndSteer>,
    active_deny_and_steer_op_id: Option<String>,
    pending_fork_edit: Option<PendingForkEdit>,
    pub now_ms: u64,
    pub reduced_motion: bool,
    pub popover_scroll_y: f32,
    pub popover_max_scroll_y: f32,
    pub last_health_severity: Option<PluginHealthState>,
    pub live_announcement: Option<String>,
    pub rollback: Option<RollbackDialog>,
    pub rollback_pending: Option<PendingPreflight>,
    pub rollback_retry: Option<PendingPreflight>,
    /// A settled preflight waiting for its dialog: the plan, the request, the focus to return to
    /// and the turn a rewind moves back from.
    pub rollback_queued: Option<(FileRollbackPlan, RollbackRequest, Option<i64>)>,
    pub undo_toast: Option<UndoToast>,
    /// The archived row's revision when Undo was offered, even if a later page omits it.
    archive_undo: Option<(String, u64)>,
    /// Session, branch and record of a rollback whose settlement still owes a receipt toast. It
    /// outlives the toast that announced it and clears when the view moves elsewhere.
    pending_rollback_toast: Option<(String, String, i64)>,
    pub local_clock_ms: u64,
    native_text_input: bool,
    #[cfg(feature = "visual-fixture")]
    fixture_wall_ms: Option<u64>,
    pub plugin_offline_since_ms: Option<u64>,
    pub(crate) draft_store: crate::draft_store::DraftStore,
    /// The prompt history item the composer shows, as `(session, branch, index)`.
    pub(crate) recall: Option<(String, String, usize)>,
    draft_view: Option<(String, String)>,
    pub(crate) processes: crate::proc_popover::Processes,
    pub(crate) frame_intents: Vec<ClientIntent>,
    page_runs: BTreeMap<String, plugin_runs::ChatPageRun>,
    task_runs: Vec<plugin_runs::TaskRun>,
    cancelling_tasks: BTreeSet<(String, String)>,
    pub(crate) needs_rerender: bool,
    pub(crate) last_frame: Option<SceneFrame>,
    pub(crate) frame_dirty: FrameDirtyMask,
    pub(crate) last_plates: crate::ui::surface::Plates,
    pub(crate) last_deck_rect: Option<Rect>,
    pub(crate) stream_paint: Option<crate::workbench::StreamPaint>,
    pub(crate) page_paint: std::cell::RefCell<Option<crate::view_renderer::PagePaint>>,
    pub(crate) modality: crate::state::InputModality,
    pub(crate) pointer_changed: bool,
    pub(crate) force_full_frame: bool,
    pub(crate) page_frame: PageFrame,
    pub(crate) page_interaction: PageInteraction,
    pub(crate) plugin_views: plugin_pages::PluginViewStore,
    pub(crate) last_viewport: (f32, f32, f32),
    pub(crate) current_cursor: CursorKind,
    pub(crate) interaction: InteractionState,
    pub(crate) tooltip: crate::tooltip::TooltipState,
    pub(crate) deck_tray: crate::deck_tray::DeckTrayState,
    pub(crate) tray_attachments: std::cell::RefCell<crate::tray_attachments::TrayAttachmentsState>,
    pub(crate) viewer: crate::lightbox::ViewerState,
    pub(crate) handoff_tick: crate::deck_popovers::TickTween,
    pub(crate) host_menu_controls: crate::ring0::HostMenuControls,
    pub(crate) streaming_reveal: crate::ui::StreamingReveal,
    pub(crate) last_transcript_metrics: Vec<VirtualItemMetrics>,
    pub(crate) last_transcript_viewport_h: f32,
    pub telemetry: crate::pulse::TelemetryTracker,
    pub right_stage: crate::inspector::RightStageMode,
    pub(crate) peek_stream: Option<Box<ClientState>>,
    pub(crate) peek_activity: crate::inspector::PeekActivity,
    pub(crate) turn_detail: crate::bridge::turn_detail::TurnInspector,
    pub inspector_w: f32,
    pub inspector_maximized: bool,
    pub rail_open_override: Option<bool>,
    pub palette_query: String,
    pub(crate) presence: PresenceTable<PresenceKey, PresenceSnapshot>,
    pub(crate) motion_cause: MotionCause,
    motion_event_ms: Option<u64>,
    pub(crate) launchpad_deck_y: SpringValue,
    pub(crate) launchpad_send_waiting: bool,
    pub(crate) launchpad_prompt_waiting: bool,
    pub(crate) pulse_progress: SpringValue,
    pub(crate) pulse_target_open: bool,
    pub(crate) stream_bottom_pad: f32,
    pub(crate) palette_scroll: f32,
    pub(crate) model_menu_scroll: f32,
    pub(crate) scroll_router_regions: Vec<ScrollRegion>,
    scroll_router: ScrollRouter,
    scroll_motion: Option<ScrollMotion>,
    touch_scroll: Option<TouchScroll>,
    pub last_active_pulse: Option<crate::pulse::PulseState>,
    #[cfg(feature = "visual-fixture")]
    pub demo: crate::demo::DemoOverride,
    pub hovered_hit_id: Option<String>,
    /// Prompt under the pointer, from the prompt's own region. The action buttons it shows sit
    /// inside that region, so moving onto a button keeps the same prompt hovered.
    pub hovered_turn: Option<i64>,
    /// Prompt whose actions a narrow layout shows after a tap on its `···` button.
    pub turn_menu: Option<i64>,
    /// The menu a right click or a long press opened.
    pub(crate) context_menu: Option<crate::context_menu::ContextMenu>,
    /// Top of each prompt in the work stream, relative to the start of the stream content.
    pub turn_tops: Vec<(i64, f32)>,
    pub fold: crate::stream::StreamFold,
    /// Pointer x and drawer width when a drag on the right drawer edge began.
    pub inspector_drag: Option<(f32, f32)>,
    pub permission_menu_open: bool,
    pub recipient_menu_open: bool,
    pub workspace_menu_open: bool,
    pub launchpad_worktree: bool,
    pub workspace_editor: Option<WorkspaceEditorState>,
    pub model_poll_at: Option<u64>,
    pub model_poll_in_flight: bool,
    pub mention_open: bool,
    pub mention_selected: usize,
    pub(crate) mention_menu_scroll: f32,
    mention_menu_key: Option<(bool, String, usize)>,
    pub last_files_query_sent: Option<String>,
    pub expanded_diffs: BTreeSet<String>,
    pub collapsed_diffs: BTreeSet<String>,
    pub full_diffs: BTreeSet<String>,
    pub diff_scroll_x: BTreeMap<String, f32>,
    pub diff_scroll_y: f32,
    pub right_stage_metrics: crate::inspector::RightStageMetrics,
    pub(crate) closed_team_panels: BTreeSet<i64>,
    pub(crate) pending_team_auto_open: Option<i64>,
    pub(crate) has_rendered_frame: bool,
    pub(crate) team_selected_member: Option<String>,
    pub(crate) team_roster_scroll_y: f32,
    pub(crate) team_context_member: Option<String>,
    pub(crate) team_context_anchor: Option<Rect>,
    pub(crate) team_model_menu_open: bool,
    pub(crate) team_model_menu_scroll: f32,
    pub(crate) team_member_labels_cache: BTreeMap<i64, BTreeMap<String, String>>,
    pub focused_diff_line: Option<(String, usize)>,
    pub last_mention: Option<(String, usize, usize)>,
    pub mention_flash: Option<(String, usize, u64)>,
    pub deck_pulse_started_ms: Option<u64>,
    pub last_shift_down: bool,
    pub(crate) last_mod_down: bool,
    pub apply_dialog: Option<crate::inspector::ApplyPreflightDialog>,
    pub archive_worktree_dialog: Option<crate::inspector::ArchiveWorktreeDialog>,
    pub irreversible_revert_dialog: Option<crate::inspector::IrreversibleRevertDialog>,
    pub pending_diff_revert: Option<PendingDiffRevert>,
    pub last_diff_undo: Option<DiffUndoSlot>,
    pub file_action_menu: Option<String>,
    pub pending_archive_check: Option<(String, u64)>,
    pub selection: vf_gpui::selection::SelectionIndex,
    pub(crate) selection_bounds: Rect,
    pub(crate) detail_selection: vf_gpui::selection::SelectionIndex,
    pub(crate) detail_selection_bounds: Rect,
    selection_pointer: Option<(f32, f32)>,
    pub queue_tray: crate::tray_queue::QueueTrayState,
    /// The queued item the last delete removed, for its `Undo`.
    queue_undo: Option<(String, String, usize, crate::composer::QueuedMessage)>,
    /// When `Escape` last reached the app, and when one stopped a run.
    last_escape_ms: Option<u64>,
    escape_stopped_ms: Option<u64>,
    pub(crate) tree_nav: crate::bridge::tree::TreeNavigator,
    tree_after_rollback: Option<(i64, vf_harness_proto::tree::TreeNavigatePlacement, bool, bool)>,
    tree_rollback_record: Option<(i64, u64)>,
    tree_undoing_files: bool,
    /// The rollback record whose undo review waits until the server moved the head back onto
    /// it, and the branch revision when `Undo` asked for that move.
    page_hidden: bool,
    away: Option<AwayMark>,
    /// Whether a run was active at the last check while the page was hidden.
    away_busy: bool,
    /// True after clicking `Revise` on a pending Plan card while drafting revisions.
    pub plan_revising: bool,
    /// True after clicking `Other` on a pending `ask_user` card while drafting a free answer.
    pub ask_other_active: bool,
    /// First-seen timestamp `(node_id, now_ms)` for 500 ms arming of the pending Plan card.
    pub plan_seen_at: Option<(i64, u64)>,
    /// First-seen timestamp `(call_node_id, now_ms)` for 500 ms arming of the pending Ask card.
    pub ask_seen_at: Option<(i64, u64)>,
    /// The `/btw` card.
    pub(crate) btw: crate::btw_card::BtwState,
    /// The message search behind `⌘K`.
    pub(crate) message_search: crate::palette::MessageSearch,
    /// A jump from `⌘K` to a message.
    pub(crate) locate: Option<self::sessions::Locate>,
    /// The review on screen: its request, folds, focus and card motion.
    pub(crate) review_ui: crate::review_card::ReviewUi,
}

/// In-flight diff revert request tracked so its hunk/file dims immediately and spins after 150ms.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PendingDiffRevert {
    pub session_uid: String,
    pub path: String,
    pub hunk_idx: Option<usize>,
    pub request: vf_harness_proto::workspace::RevertDiffRequest,
    pub started_ms: u64,
}

/// Single-slot undo handle returned by the last diff revert (valid up to 60s for `Mod+Z`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiffUndoSlot {
    pub session_uid: String,
    pub undo_id: String,
    pub expires_at_ms: u64,
}

/// Two `Escape` presses this close open a rewind of the last turn.
const ESCAPE_TWICE_MS: u64 = 400;
/// An `Escape` this soon after one that stopped a run never opens a rewind.
const ESCAPE_AFTER_STOP_MS: u64 = 1_000;
/// How long a toast with `Undo` stays.
const UNDO_TOAST_MS: u64 = 6_000;
/// How long `Mod+Z` can undo the last diff revert.
const DIFF_UNDO_TTL_MS: u64 = 60_000;

const EVENT_NEEDS_RENDER: u32 = 1;
const EVENT_REFRESH_DIFF: u32 = 1 << 1;
const EVENT_SURFACE_DOC_PATCH: u32 = 1 << 2;

impl VfWebApp {
    pub fn composer_has_slash_matches(&self) -> bool {
        let sid = self.state.session.as_ref().map_or("", |s| s.uid.as_str());
        let bid = self.state.active_branch_id().unwrap_or("main");
        let draft = self.composer.draft_for(sid, bid);
        self.composer.slash_menu_open
            && self.state.external_approval().is_none()
            && !self
                .composer
                .filtered_slash_commands(&draft.text, self.hide_solo_slash())
                .is_empty()
    }

    /// A team, its Launchpad and a read only member view hide the commands only a single agent runs.
    pub(crate) fn hide_solo_slash(&self) -> bool {
        self.team_preset().is_some() || self.state.is_read_only_member()
    }

    /// True when a pending Plan or Ask card can receive `Tab` focus from the Deck.
    pub fn has_pending_pause_card(&self) -> bool {
        !self.has_composer_popover() && (self.state.plan_is_pending() || self.state.has_pending_question())
    }

    // `crate::surfaces` lists every overlay surface with its layer, dismissal and `Esc` priority.

    /// A dialog that blocks the whole workbench until the user answers it.
    pub(crate) fn has_blocking_dialog(&self) -> bool {
        self.any_surface_open(|s| s.layer == LayerKind::BlockingDialog)
    }

    /// A blocking dialog or a modal surface that covers the composer.
    pub(crate) fn has_modal_overlay(&self) -> bool {
        self.any_surface_open(|s| matches!(s.layer, LayerKind::BlockingDialog | LayerKind::ModalOverlay))
    }

    /// A popover anchored to the composer that owns `Tab` and `Mod+Enter`.
    pub(crate) fn has_composer_popover(&self) -> bool {
        self.any_surface_open(|s| s.layer == LayerKind::ComposerPopover)
    }

    /// Any overlay that owns the single keys of the Changes drawer.
    pub(crate) fn has_drawer_blocking_overlay(&self) -> bool {
        self.any_surface_open(|s| s.blocks_drawer_keys) || self.current_panes().rail_overlay()
    }

    /// Closes the overlays a modal surface covers. Returns whether the composer is obscured.
    pub(crate) fn reconcile_overlays_for_frame(
        &mut self,
        pane_overlay_open: bool,
        process_count: usize,
    ) -> bool {
        let obscuring = self.has_modal_overlay() || pane_overlay_open;
        if process_count == 0 || obscuring {
            SurfaceId::Processes.close(self);
        }
        let obscuring = obscuring || self.any_surface_open(|s| s.blocks_composer_input);
        if obscuring {
            SurfaceId::WorkspaceEditor.close(self);
        }
        obscuring
    }

    /// Closes every surface a hit action does not keep open.
    pub(crate) fn close_transient_menus(&mut self, action: &str) {
        if !matches!(action, "view:menu" | "view:menu_body" | "view:menu_search" | "view:button" | "view:edit") {
            self.needs_rerender |= self.page_interaction.close_menu();
        }
        self.close_surfaces(|s| s.spec().dismiss == Dismiss::OtherAction && !s.keep_open_for_action(action));
    }

    fn dismiss_host_menu_for_action(&mut self, action: &str) -> bool {
        if self.host_menu_open && !self.dialogs.is_open()
            && !action.starts_with("health_pop:") && !action.starts_with("ring0:")
        {
            self.host_menu_open = false;
            self.state.popover_overflow_plugin = None;
            return true;
        }
        false
    }

    /// Closes every menu and popover below a modal surface.
    pub(crate) fn close_transient_overlays(&mut self) {
        self.needs_rerender |= self.page_interaction.close_menu();
        self.close_surfaces(|s| matches!(s.spec().dismiss, Dismiss::OtherAction | Dismiss::OutsidePress));
    }

    /// Live arming check for the pending Plan card (500 ms delay from first sight).
    pub(crate) fn plan_armed_now(&self) -> bool {
        #[cfg(feature = "visual-fixture")]
        if self.demo.active {
            return true;
        }
        self.plan_seen_at
            .is_some_and(|(_, seen_ms)| self.now_ms.saturating_sub(seen_ms) >= 500)
    }

    /// Live arming check for the pending `ask_user` card (500 ms delay from first sight).
    pub(crate) fn ask_armed_now(&self) -> bool {
        #[cfg(feature = "visual-fixture")]
        if self.demo.active {
            return true;
        }
        self.ask_seen_at
            .is_some_and(|(_, seen_ms)| self.now_ms.saturating_sub(seen_ms) >= 500)
    }
    pub fn new(mode: ThemeMode, safe_mode: bool) -> Self {
        Self {
            theme: ThemeTokenStore::from_embedded(),
            mode,
            state: ClientState::new(safe_mode),
            team: None,
            launchpad_team: None,
            launchpad_addr: None,
            team_create: None,
            retire_member: None,
            archive_team: None,
            sessions: SessionListView::default(),
            sessions_new_menu_open: false,
            address_loading: false,
            composer: ComposerState::new(),
            transcript_scroll: VirtualListState::new(),
            key_router: KeyRouter::new(),
            measurer: CachedTextMeasurer::new(),
            panels: ShellPanels::default(),
            host_menu_open: false,
            command_palette_open: false,
            command_palette_selected: 0,
            shortcuts_open: false,
            approval_dialog_open: false,
            dialogs: SecurityDialogQueue::new(),
            focused_node_id: None,
            card_focus_item: None,
            focused_card_at_ms: None,
            focused_approval: None,
            deny_and_steer_binding: None,
            pending_deny_and_steer: None,
            active_deny_and_steer_op_id: None,
            pending_fork_edit: None,
            now_ms: 0,
            reduced_motion: false,
            popover_scroll_y: 0.0,
            popover_max_scroll_y: 0.0,
            last_health_severity: None,
            live_announcement: None,
            rollback: None,
            rollback_pending: None,
            rollback_retry: None,
            rollback_queued: None,
            undo_toast: None,
            global: Default::default(),
            archive_undo: None,
            pending_rollback_toast: None,
            local_clock_ms: 0,
            native_text_input: true,
            #[cfg(feature = "visual-fixture")]
            fixture_wall_ms: None,
            plugin_offline_since_ms: None,
            draft_store: Default::default(),
            recall: None,
            draft_view: None,
            processes: crate::proc_popover::Processes::default(),
            frame_intents: Vec::new(),
            page_runs: BTreeMap::new(),
            task_runs: Vec::new(),
            cancelling_tasks: BTreeSet::new(),
            needs_rerender: false,
            last_frame: None,
            frame_dirty: FrameDirtyMask::default(),
            last_plates: crate::ui::surface::Plates::default(),
            last_deck_rect: None,
            stream_paint: None,
            page_paint: std::cell::RefCell::new(None),
            modality: crate::state::InputModality::default(),
            pointer_changed: false,
            force_full_frame: false,
            page_frame: PageFrame::default(),
            page_interaction: PageInteraction::default(),
            plugin_views: Default::default(),
            last_viewport: (1280.0, 800.0, 1.0),
            current_cursor: CursorKind::Default,
            interaction: InteractionState::default(),
            tooltip: crate::tooltip::TooltipState::default(),
            deck_tray: crate::deck_tray::DeckTrayState::default(),
            tray_attachments: std::cell::RefCell::default(),
            viewer: crate::lightbox::ViewerState::default(),
            handoff_tick: crate::deck_popovers::TickTween::default(),
            host_menu_controls: crate::ring0::HostMenuControls::default(),
            streaming_reveal: crate::ui::StreamingReveal::default(),
            last_transcript_metrics: Vec::new(),
            last_transcript_viewport_h: 400.0,
            telemetry: crate::pulse::TelemetryTracker::default(),
            right_stage: crate::inspector::RightStageMode::Closed,
            peek_stream: None,
            peek_activity: Default::default(),
            turn_detail: Default::default(),
            inspector_w: crate::tokens::INSPECTOR_DEFAULT_W,
            inspector_maximized: false,
            rail_open_override: None,
            palette_query: String::new(),
            presence: PresenceTable::default(),
            motion_cause: MotionCause::Epistemic,
            motion_event_ms: None,
            launchpad_deck_y: SpringValue::new(0.0, SpringSpec::PANEL_PX, 0.0),
            launchpad_send_waiting: false,
            launchpad_prompt_waiting: false,
            pulse_progress: SpringValue::new(0.0, SpringSpec::OVERLAY, 0.0),
            pulse_target_open: false,
            stream_bottom_pad: 0.0,
            palette_scroll: 0.0,
            model_menu_scroll: 0.0,
            scroll_router_regions: Vec::new(),
            scroll_router: ScrollRouter::new(),
            scroll_motion: None,
            touch_scroll: None,
            last_active_pulse: None,
            #[cfg(feature = "visual-fixture")]
            demo: crate::demo::DemoOverride::default(),
            hovered_hit_id: None,
            hovered_turn: None,
            turn_menu: None,
            context_menu: None,
            turn_tops: Vec::new(),
            fold: crate::stream::StreamFold::default(),
            inspector_drag: None,
            permission_menu_open: false,
            recipient_menu_open: false,
            workspace_menu_open: false,
            launchpad_worktree: false,
            workspace_editor: None,
            model_poll_at: None,
            model_poll_in_flight: false,
            mention_open: false,
            mention_selected: 0,
            mention_menu_scroll: 0.0,
            mention_menu_key: None,
            last_files_query_sent: None,
            expanded_diffs: BTreeSet::new(),
            collapsed_diffs: BTreeSet::new(),
            full_diffs: BTreeSet::new(),
            diff_scroll_x: BTreeMap::new(),
            diff_scroll_y: 0.0,
            right_stage_metrics: crate::inspector::RightStageMetrics::default(),
            closed_team_panels: BTreeSet::new(),
            pending_team_auto_open: None,
            has_rendered_frame: false,
            team_selected_member: None,
            team_roster_scroll_y: 0.0,
            team_context_member: None,
            team_context_anchor: None,
            team_model_menu_open: false,
            team_model_menu_scroll: 0.0,
            team_member_labels_cache: BTreeMap::new(),
            focused_diff_line: None,
            last_mention: None,
            mention_flash: None,
            deck_pulse_started_ms: None,
            last_shift_down: false,
            last_mod_down: false,
            apply_dialog: None,
            archive_worktree_dialog: None,
            irreversible_revert_dialog: None,
            pending_diff_revert: None,
            last_diff_undo: None,
            file_action_menu: None,
            pending_archive_check: None,
            selection: vf_gpui::selection::SelectionIndex::new(),
            selection_bounds: Rect::default(),
            detail_selection: vf_gpui::selection::SelectionIndex::new(),
            detail_selection_bounds: Rect::default(),
            selection_pointer: None,
            queue_tray: crate::tray_queue::QueueTrayState::default(),
            queue_undo: None,
            last_escape_ms: None,
            escape_stopped_ms: None,
            tree_nav: Default::default(),
            tree_after_rollback: None,
            tree_rollback_record: None,
            tree_undoing_files: false,
            page_hidden: false,
            away: None,
            away_busy: false,
            plan_revising: false,
            ask_other_active: false,
            plan_seen_at: None,
            ask_seen_at: None,
            btw: crate::btw_card::BtwState::default(),
            message_search: crate::palette::MessageSearch::default(),
            locate: None,
            review_ui: crate::review_card::ReviewUi::default(),
        }
    }

    /// What the tab title and icon show while the page is hidden.
    pub fn away_mark(&self) -> Option<AwayMark> {
        self.away.filter(|_| self.page_hidden)
    }

    #[cfg(feature = "visual-fixture")]
    pub fn load_demo_state(&mut self, name: &str) {
        self.snap_motion();
        self.interaction = Default::default();
        self.interaction.set_reduced_motion(self.reduced_motion);
        self.page_interaction = PageInteraction::default();
        self.plugin_offline_since_ms = None;
        self.plugin_views = Default::default();
        self.global = Default::default();
        let fixture_plugins: Vec<_> = self.state.global_plugins().map(|p| p.plugin_id.clone()).collect();
        for plugin in fixture_plugins { self.state.remove_plugin_entry(&plugin); }
        for plugin in ["studio", "image-studio", "home-assistant"] { self.state.remove_plugin_entry(plugin); }
        self.team = None;
        self.launchpad_team = None;
        if name.is_empty() || name == "none" {
            self.demo = crate::demo::DemoOverride::default();
            self.native_text_input = true;
            self.fixture_wall_ms = None;
            self.command_palette_open = false;
            self.palette_query.clear();
            return;
        }
        if let Some(snapshot) = crate::demo::sandbox_snapshot(name) {
            self.demo = crate::demo::DemoOverride::default();
            self.now_ms = crate::demo::NOW_MS;
            self.local_clock_ms = crate::demo::TEAM_WALL_MS;
            self.fixture_wall_ms = Some(self.local_clock_ms);
            self.right_stage = Default::default();
            let steps: Vec<i64> = snapshot.nodes.iter().filter(|node| node.kind == NodeKind::ToolCall).map(|node| node.id).collect();
            self.load_path_snapshot(snapshot);
            self.render_frame(1440.0, 900.0, 1.0);
            self.fold.step_overrides.extend(steps.into_iter().map(|id| (id, true)));
            return;
        }
        let demo = crate::demo::load_demo(name, self.mode);
        self.now_ms = crate::demo::NOW_MS;
        self.local_clock_ms = if demo.team_snapshot.is_some() { crate::demo::TEAM_WALL_MS }
            else { crate::demo::SEARCH_WALL_MS };
        self.fixture_wall_ms = Some(self.local_clock_ms);
        self.state.clock_offset_ms = 0;
        self.native_text_input = demo.team_snapshot.is_some();
        if let Some(snap) = demo.team_snapshot.clone() {
            self.demo = crate::demo::DemoOverride::default();
            self.load_team_snapshot(snap);
            self.right_stage = demo.right_stage;
            self.sessions = Default::default();
            if let Some(team) = self.team.as_mut() {
                let row = crate::bridge::team::fixture_team_listing(team);
                if row.archived {
                    self.sessions.archived_rows.push(row);
                    self.sessions.archived_open = true;
                } else {
                    self.sessions.rows.push(row);
                }
                self.sessions.sync_order();
                team.retired_open = name == "team-retired";
                if name == "team-activity" {
                    team.activity_open = true;
                    if let Some(post) = team.snapshot.activity.first() {
                        team.activity_expanded.insert(post.message);
                    }
                }
                if name == "team-reply" && let Some(id) = team.latest_question() {
                    team.reply_to = Some((id, "Lead".to_owned()));
                }
                if name == "team-drafting" {
                    self.composer.set_draft_text(&format!("team:{}", team.snapshot.team), "main", "Read the checklist before publishing.".to_owned());
                }
                if name == "team-sticky" {
                    self.composer.set_draft_text(&format!("team:{}", team.snapshot.team), "main", crate::demo::TEAM_STICKY_DRAFT.to_owned());
                }
                if name == "team-archive-confirm" {
                    self.archive_team = Some(ArchiveTeam {
                        team_id: team.snapshot.team, lead: team.snapshot.lead.clone(), meta_rev: 0,
                        files: team.snapshot.members.iter().filter(|m| m.patch_state == vf_harness_proto::team::TeamPatchState::Pending)
                            .map(|m| m.diff_stats.files).sum(),
                        targets: team.active_local_stop_targets(),
                    });
                }
                if name == "team-retire-confirm"
                    && let Some(member) = team.snapshot.members.iter().find(|m| m.patch_state == vf_harness_proto::team::TeamPatchState::Pending)
                {
                    self.retire_member = Some(RetireMember {
                        uid: member.session.clone(), name: member.name.clone(), files: member.diff_stats.files,
                        conflict: false, error: None, pending: false,
                    });
                }
                if name == "at-team-members" {
                    self.composer.set_draft_text(&format!("team:{}", team.snapshot.team), "main", "@".to_owned());
                    self.mention_open = true;
                }
            }
            if matches!(name, "team-five" | "team-eight" | "team-twelve") {
                self.transcript_scroll.follow_tail = false;
                self.transcript_scroll.scroll_y = 0.0;
            }
            self.recipient_menu_open = name == "team-recipients";
            self.permission_menu_open = name == "team-permissions";
            if let Some((models, wired, _)) = demo.catalog {
                self.state.models = models;
                self.state.wired_limit_bytes = wired;
            }
            if matches!(name, "team-context-model" | "team-context-model-menu" | "team-context-lead-running") {
                self.state.connection = crate::state::ConnectionStatus::Connected;
                self.team_context_member = Some(if name == "team-context-lead-running" {
                    "s-lead".to_owned()
                } else {
                    "s-writer".to_owned()
                });
                self.team_model_menu_open = name == "team-context-model-menu";
            }
            return;
        }
        self.sessions = crate::demo::build_demo_sessions();
        if name == "active" && let Some(row) = self.sessions.rows.iter_mut().find(|row| row.uid == "demo-sched") {
            row.running_jobs = 2;
        }
        self.sessions.reduced_motion = self.reduced_motion;
        let rail_fixture = crate::demo::configure_rail_fixture(name, &mut self.sessions);
        let rail_session = rail_fixture.as_ref().and_then(|fixture| fixture.session.as_ref());
        let uid = rail_session.map_or_else(|| crate::demo::session_uid(name), |session| &session.uid);
        let mut snapshot = demo.path_snapshot(uid);
        // A kernel run parked on an approval keeps its turn key, which `Deny and steer` binds to.
        if name == "approval-deny-and-steer" && let Some(run) = snapshot.run.as_mut() {
            run.turn_key = Some("fixture".into());
        }
        if let Some(session) = rail_session {
            snapshot.archived = session.archived;
            snapshot.workspace = Some(session.workspace_root.clone());
        }
        self.state.load_path_snapshot(snapshot);
        self.state.workspace_diff = Some(demo.workspace_diff());
        demo.restore_run(&mut self.state, &mut self.telemetry);
        self.launchpad_worktree = demo.workspace_worktree;
        self.transcript_scroll = VirtualListState { follow_tail: false, ..Default::default() };
        self.demo = demo;
        for id in &self.demo.hovered {
            self.interaction.pin_control_motion(id, vf_gpui::input::ControlMotion { hover: 1.0, press: 0.0 });
        }
        if name == "deck-button-pressed" {
            self.interaction.pin_control_motion("composer:attach", vf_gpui::input::ControlMotion { hover: 1.0, press: 1.0 });
        }
        if matches!(name, "team-launchpad" | "team-launchpad-permissions" | "team-launchpad-full" | "team-launchpad-no-model") {
            let preset = if name == "team-launchpad-full" { team::TeamPresetOption::Full }
                else { team::TeamPresetOption::WorkspaceWrite };
            self.launchpad_team = Some(preset);
        }
        self.command_palette_open = self.demo.palette_open;
        self.palette_query = self.demo.palette_query.clone();
        self.right_stage = self.demo.right_stage.clone();
        if self.demo.permission_full_access {
            self.state.permissions = Some(crate::state::PermissionsView {
                mode: crate::state::PermissionMode::FullAccess,
                sandbox: vf_harness_proto::ext::SandboxMode::DangerFullAccess,
                allow_network: true,
                allow_full_access: true,
                has_wider_project_guards: false,
                pre_plan_mode: None,
                sandbox_available: true,
            });
        }
        self.composer.usage_popover_open = self.demo.context_popover_open;
        self.composer.model_menu_open = self.demo.model_menu_open;
        self.state.models_reachable = true;
        self.state.models_checked = false;
        self.composer.project_commands = crate::demo::launchpad_commands(&self.demo);
        if let Some(page) = self.demo.empty_catalog_page.clone() {
            self.state.apply_model_catalog(page);
            self.state.model_selection = None;
        }
        self.workspace_editor = self.demo.workspace_editor.clone();
        self.state.context_probe = self.demo.cache_probe.map(|status| {
            let sid = self.state.session.as_ref().map_or_else(String::new, |s| s.uid.clone());
            let branch = self.state.active_branch_id().unwrap_or("main").to_owned();
            (
                crate::state::ContextProbeFence {
                    session_uid: sid,
                    branch_id: branch,
                    head_node_id: None,
                    branch_rev: 0,
                    model: None,
                },
                crate::state::ContextProbeResult {
                    status,
                    input_tokens: None,
                    reusable_tokens: None,
                    head_node_id: None,
                    branch_rev: 0,
                    model: None,
                },
            )
        });
        self.host_menu_open = self.demo.host_menu_open;
        self.state.notify_when_away = name == "host-menu-switch-on";
        self.state.can_sign_out = self.demo.can_sign_out;
        if let Some(connection) = self.demo.connection.clone() {
            self.state.connection = connection;
        } else if self.is_offline() {
            self.state.connection = crate::state::ConnectionStatus::Connected;
        }
        let demo_plugins = self
            .state
            .boundary
            .records()
            .iter()
            .any(|r| crate::demo::DEMO_PLUGINS.contains(&r.plugin_id.as_str()));
        if demo_plugins || self.demo.plugin_failures || self.demo.service_health_menu {
            self.state.boundary = vf_gpui::boundary::SlotBoundaryRegistry::new();
            if self.demo.plugin_failures {
                crate::demo::record_plugin_failures(&mut self.state.boundary);
            }
            if self.demo.service_health_menu {
                crate::demo::record_service_health(&mut self.state);
            } else {
                self.state.popover_expanded_details.remove(crate::demo::DEMO_PLUGINS[2]);
            }
        }
        self.state.popover_overflow_plugin =
            (name == "host-menu-plugin-overflow").then(|| crate::demo::DEMO_PLUGINS[0].to_owned());
        self.tree_nav = Default::default();
        if let Some((view, panel)) = crate::demo::tree_fixture(name) {
            self.tree_nav.cache = Some(view);
            self.tree_nav.open = Some(panel);
        }
        if let (true, Some(session), Some(branch)) = (name.starts_with("handoff-") && name != "handoff-done",
            self.state.session.as_ref(), self.state.active_branch())
        {
            self.state.handoff = Some(crate::state::HandoffRequest {
                session_uid: session.uid.clone(), branch_id: branch.id.clone(), head: branch.head_node_id,
                failed: (name == "handoff-failed").then(|| "The note missed the Next step section".to_owned()),
            });
        }
        if let Some((node, index, actual, compare)) = self.demo.viewer {
            self.open_viewer("viewer:open", &format!("{node}:{index}"));
            if compare {
                self.viewer.toggle_compare();
            }
            if actual {
                self.viewer.toggle_zoom();
            }
        }
        self.rail_open_override = None;
        self.panels.drawer_left_open = false;
        let branch = self.state.active_branch_id().unwrap_or("main").to_owned();
        let sid = self.state.session.as_ref().map_or_else(String::new, |s| s.uid.clone());
        self.composer.drafts.clear();
        if self.demo.draft.is_some() || self.demo.draft_attachments.is_some() {
            let mut draft = self.demo.draft.clone().unwrap_or_default();
            if let Some(attachments) = self.demo.draft_attachments.clone() { draft.attachments = attachments; }
            self.composer.drafts.insert((sid.clone(), branch), draft);
        }
        if name == "approval-deny-and-steer" {
            self.hold_enter_for_approval();
        }
        self.queue_tray = crate::tray_queue::QueueTrayState::default();
        self.queue_tray.expanded = self.demo.queue_expanded;
        self.undo_toast = self.demo.undo_toast.clone().map(|(text, action_label)| UndoToast {
            text,
            action_label,
            action: if name == "rail-archive-undo" { "sessions:unarchive" } else { "toast:dismiss" }.to_owned(),
            payload: String::new(),
            until_ms: u64::MAX,
            tone: if name == "rail-archive-undo" { ToastTone::Default } else { ToastTone::Success },
        });
        self.rollback = self.demo.rollback_plan.clone().and_then(|plan| {
            let plan: FileRollbackPlan = serde_json::from_value(plan).ok()?;
            let mut dialog = RollbackDialog::open(
                plan,
                RollbackRequest::Range { anchor: Some(1), tip: 9 },
                &self.state,
                0,
                None,
            );
            if let Some(key) = dialog.wanted_diff() {
                dialog.diffs.insert(key, crate::rollback::DiffLoad::Loading);
            }
            if self.demo.state_name == "rollback-button-focused" {
                dialog.handle_key("Tab", false, false, false, self.now_ms, self.last_viewport.0);
            }
            Some(dialog)
        });
        self.dialogs = SecurityDialogQueue::new();
        if self.demo.trust_dialog {
            self.dialogs.enqueue_trust(crate::demo::trust_request(), 0, None);
            if let Some(active) = self.dialogs.active.as_mut() {
                active.key_hint_until_ms = Some(u64::MAX);
                if self.demo.trust_error_long && let QueuedSecurityDialog::Trust(t) = &mut active.payload {
                    t.apply_state = crate::demo::trust_error_long_state();
                } else if self.demo.trust_error && let QueuedSecurityDialog::Trust(t) = &mut active.payload {
                    t.apply_state = crate::demo::trust_error_state();
                }
            }
        }
        self.fold = crate::stream::StreamFold::default();
        self.fold.reduced_motion = self.reduced_motion;
        for key in self.demo.open_work.clone() {
            self.fold.work.insert(key);
        }
        self.turn_detail.reset();
        if name.starts_with("step-unsettled") {
            self.fold.steps.extend([11, 12]);
            self.turn_detail.expanded.extend([11, 12]);
        }
        crate::demo::answer_turn_detail(self);
        if let Some(fixture) = rail_fixture {
            self.panels.drawer_left_open = fixture.drawer;
        } else {
            self.sessions.menu = self.demo.rail_menu.clone();
            self.panels.drawer_left_open = self.demo.rail_menu.is_some();
        }
        self.inspector_maximized = name == "changes-maximized";
        self.plugin_views.full_stage = matches!(name, "plugin-view-full-stage" | "plugin-view-full-form" | "plugin-view-studio-gallery-full" | "plugin-view-studio-recipe" | "plugin-view-studio-recipe-confirm");
        self.hovered_hit_id = self.demo.hovered_hit.clone().or_else(|| {
            (name == "changes-line-hover").then(|| "diff:line:src/net.rs:1".to_owned())
        });
        self.focused_diff_line = self.demo.focused_diff_line.clone();
        self.state.review = self.demo.review.clone();
        self.review_ui = crate::review_card::ReviewUi {
            focus: self.demo.review_focus.clone(),
            ..Default::default()
        };
        self.inspector_w = self.demo.inspector_w.unwrap_or(crate::tokens::INSPECTOR_DEFAULT_W);
        self.file_action_menu = None;
        self.pending_diff_revert = self.demo.pending_revert.clone().map(|(path, hunk_idx, started_ms)| {
            use vf_harness_proto::workspace::RevertDiffRequest;
            let hunk = hunk_idx.and_then(|index| {
                self.state.workspace_diff.as_ref()?.files.iter().find(|file| file.path == path)?
                    .hunks.get(index).cloned()
            });
            let request = hunk.map_or_else(
                || RevertDiffRequest::File { path: path.clone(), confirm_irreversible: false },
                |hunk| RevertDiffRequest::Hunk { path: path.clone(), hunk, confirm_irreversible: false },
            );
            PendingDiffRevert { session_uid: sid.clone(), path, hunk_idx, request, started_ms }
        });
        self.last_diff_undo = None;
        if let Some((text, tone)) = self.demo.toast.clone() {
            self.state.toast = Some(ToastMessage { text, tone });
            self.state.toast_action = None;
        } else {
            self.state.toast = None;
        }
        if name.starts_with("plugin-view-") {
            crate::demo::plugin_view_demo(self, name);
            self.plugin_views.refreshed = self.active_plugin().map(str::to_owned);
        }
        self.irreversible_revert_dialog = self.demo.irreversible_revert_dialog.then(|| {
            crate::inspector::IrreversibleRevertDialog {
                session_uid: "demo".to_owned(),
                hunk_idx: None,
                request: vf_harness_proto::workspace::RevertDiffRequest::File {
                    path: "src/net.rs".to_owned(),
                    confirm_irreversible: false,
                },
                opened_at_ms: 0,
                hint_until_ms: None,
            }
        });
        self.state.worktree_info = if matches!(
            name,
            "topbar-worktree-crumb"
                | "changes-apply-header"
                | "rail-worktree-row"
                | "drawer-narrow-apply-row"
                | "review-worktree-420"
        ) {
            Some(vf_harness_proto::workspace::WorktreeInfo {
                kind: vf_harness_proto::workspace::IsolationKind::Worktree,
                root: "/tmp/wt".to_owned(),
                source: "/tmp/src".to_owned(),
                base: Some("dc737b5".to_owned()),
                source_label: Some("main".to_owned()),
            })
        } else {
            None
        };
        self.apply_dialog = if name == "apply-preflight" || name == "apply-conflict" {
            Some(crate::inspector::ApplyPreflightDialog {
                target: crate::inspector::ApplyTargetKind::Worktree {
                    session_uid: "demo".to_owned(),
                },
                target_label: "main".to_owned(),
                result: vf_harness_proto::workspace::ApplyPatchResult {
                    applied: false,
                    dry_run: true,
                    files: vec![
                        "src/net.rs".to_owned(),
                        "tests/net_retry.rs".to_owned(),
                        "crates/vf-harness/src/kernel/team/copies.rs".to_owned(),
                    ],
                    conflicts: if name == "apply-conflict" {
                        vec!["src/net.rs".to_owned()]
                    } else {
                        Vec::new()
                    },
                    message: if name == "apply-conflict" {
                        "Uncommitted changes in target workspace".to_owned()
                    } else {
                        String::new()
                    },
                },
                applying: false,
                opened_at_ms: 0,
            })
        } else {
            None
        };
        self.archive_worktree_dialog = match name {
            "archive-dirty-worktree" => Some(crate::inspector::ArchiveWorktreeDialog {
                remove_worktree: true,
                running_jobs: 0,
                session_uid: "demo-cli".to_owned(),
                expected_meta_rev: 1,
                files: vec!["src/net.rs".to_owned(), "tests/net_retry.rs".to_owned()],
            }),
            "archive-running-session" => Some(crate::inspector::ArchiveWorktreeDialog {
                remove_worktree: false,
                running_jobs: 2,
                session_uid: "demo-cli".to_owned(),
                expected_meta_rev: 1,
                files: Vec::new(),
            }),
            _ => None,
        };
        self.fold.split_menu_for = matches!(name, "approval-split-menu" | "approval-split-menu-bottom")
            .then(|| self.state.active_approval().and_then(|(_, exec)| exec.pending_approval.as_ref())
                .map(|approval| format!("{}:{}", approval.call_node_id, approval.fingerprint)))
            .flatten();
        self.transcript_scroll.follow_tail = name == "approval-split-menu-bottom"
            || self.demo.draft_attachments.is_some()
            || self.demo.draft.as_ref().is_some_and(|draft| !draft.queued.is_empty());
        self.permission_menu_open = matches!(name, "perm-menu-rules" | "perm-menu-plan" | "team-launchpad-permissions");
        if matches!(
            name,
            "perm-menu-plan"
                | "deck-plan-idle"
                | "deck-plan-narrow"
                | "step-blocked-in-plan"
                | "plan-card-pending"
                | "plan-card-long"
                | "plan-card-no-steps"
                | "plan-card-collapse-mid"
                | "plan-card-superseded"
        ) {
            self.state.permissions = Some(crate::state::PermissionsView {
                mode: crate::state::PermissionMode::Plan,
                sandbox: vf_harness_proto::ext::SandboxMode::ReadOnly,
                allow_network: false,
                allow_full_access: false,
                has_wider_project_guards: false,
                pre_plan_mode: Some(crate::state::PermissionMode::Ask),
                sandbox_available: true,
            });
        }
        self.plan_seen_at = self.state.plan.as_ref().map(|plan| (plan.updated_node_id, 0));
        self.ask_seen_at = self.state.active_question().map(|ask| (ask.call_node_id, 0));
        for card in self.demo.turns.iter().flat_map(crate::stream::StreamTurn::cards) {
            if let crate::stream::StreamCard::AskCard(card) = card {
                let id = card.call_node_id;
                self.fold.ask_cursor.insert(id, card.cursor);
                self.fold.ask_selected.insert(id, card.selected.clone());
                if card.focused { self.fold.pause_focus = Some(crate::stream::PauseFocus::Ask(id)); }
            }
        }
        self.ask_other_active = name == "ask-card-other";
        if name == "plan-row-open" {
            self.fold.plan_open.insert(25);
        }
        if name == "sticky-plan-progress" {
            self.transcript_scroll.scroll_y = 260.0;
        }
        self.mention_open = matches!(
            name,
            "at-empty-query" | "at-files" | "at-folder-drill" | "at-team-members"
        );
        self.composer.slash_menu_open = name == "slash-with-skills";
        if matches!(
            name,
            "perm-menu-rules"
                | "at-empty-query"
                | "at-files"
                | "at-folder-drill"
                | "at-team-members"
                | "slash-with-skills"
        ) {
            self.state.permissions = Some(crate::state::PermissionsView {
                mode: crate::state::PermissionMode::Ask,
                sandbox: vf_harness_proto::ext::SandboxMode::WorkspaceWrite,
                allow_network: false,
                allow_full_access: false,
                has_wider_project_guards: false,
                pre_plan_mode: None,
                sandbox_available: true,
            });
            self.state.session_rules = vec![
                vf_harness_proto::events::SessionRuleView {
                    id: "cmd:cargo test".to_owned(),
                    kind: vf_harness_proto::events::SessionRuleKind::Command,
                    label: "cargo test".to_owned(),
                },
                vf_harness_proto::events::SessionRuleView {
                    id: "dir:crates/vf-web/".to_owned(),
                    kind: vf_harness_proto::events::SessionRuleKind::Dir,
                    label: "crates/vf-web/".to_owned(),
                },
            ];
            self.state.workspace_files = vec![
                "crates/vf-harness/".to_owned(),
                "crates/vf-harness/src/kernel/driver.rs".to_owned(),
                "web/crates/vf-web/src/app.rs".to_owned(),
                "web/crates/vf-web/src/stream.rs".to_owned(),
            ];
            self.state.workspace_skills = vec![crate::state::SkillEntry {
                name: "audit".to_owned(),
                description: "Run security audit".to_owned(),
                path: ".agent/skills/audit/SKILL.md".to_owned(),
            }];
            let draft = match name {
                "at-empty-query" => "@",
                "at-files" => "@web",
                "at-folder-drill" => "@crates/",
                "slash-with-skills" => "/",
                _ => "",
            };
            self.composer.set_draft_text("s-demo", "main", draft.to_owned());
            self.mention_open = matches!(
                name,
                "at-empty-query" | "at-files" | "at-folder-drill" | "at-team-members"
            );
            self.composer.slash_menu_open = name == "slash-with-skills";
        }
        self.load_btw_search_demo(name);
        if name.starts_with("global-") {
            crate::demo::global_demo(self, name);
            if name == "global-draft-replaced" {
                let session = self.state.session.as_ref().map(|s| s.uid.clone()).unwrap_or_default();
                let branch = self.state.active_branch_id().unwrap_or("main").to_owned();
                self.composer.set_draft_text(&session, &branch, "Compare the retry traces".into());
                self.compose_from_view("Generate a studio portrait by a tall window".into(), None, false, &mut Vec::new());
            }
        }
    }


    pub(crate) fn tick_timers(&mut self) {
        self.activate_queued_rollback();
        self.sync_page_edit();
        if self.page_interaction.scroll_target.as_ref().is_some_and(|(_, until)| until.is_some_and(|until| self.now_ms >= until)) {
            self.page_interaction.scroll_target = None;
        }
        if let Some(picker) = &mut self.page_interaction.picker
            && picker.due.is_some_and(|due| due <= self.now_ms)
        {
            picker.due = None;
        }
        self.state.rollback_checking = self.rollback_pending.as_ref().and_then(|p| {
            (self.now_ms.saturating_sub(p.started_ms) >= 300)
                .then_some(p.node_id)
                .flatten()
        });
        if self
            .undo_toast
            .as_ref()
            .is_some_and(|t| self.now_ms >= t.until_ms)
        {
            self.note_motion_event();
            self.undo_toast = None;
            self.archive_undo = None;
        }
        if self
            .last_diff_undo
            .as_ref()
            .is_some_and(|u| self.now_ms >= u.expires_at_ms)
        {
            self.last_diff_undo = None;
        }
        if self
            .pending_rollback_toast
            .as_ref()
            .is_some_and(|(session, branch, _)| !self.rollback_view_is(session, branch))
        {
            self.pending_rollback_toast = None;
        }
        let wants_list = (self.state.session.is_some() || self.active_team_id().is_some_and(|id| id > 0))
            && (self.sessions.stale
                || self.sessions.refresh_at.is_some_and(|at| self.now_ms >= at));
        if wants_list && !self.sessions.loading {
            self.sessions.loading = true;
            self.sessions.stale = false;
            self.sessions.refresh_at = None;
            self.frame_intents.push(ClientIntent::LoadSessions);
        }
        if self.sessions.archived_stale && let Some(intent) = self.sessions.request_archived() {
            self.frame_intents.push(intent);
        }
        if self.needs_model_poll()
            && !self.model_poll_in_flight
            && self.model_poll_at.is_some_and(|at| self.now_ms >= at)
        {
            self.model_poll_in_flight = true;
            self.model_poll_at = None;
            self.frame_intents.push(ClientIntent::RefreshModels);
        }
        if let Some((_, _, shown_at)) = self.state.reload_success
            && self.now_ms.saturating_sub(shown_at) >= 3000
        {
            self.state.reload_success = None;
        }
        self.sync_health_cues();
        self.sync_rollback_diffs();
        self.tick_message_search();
        self.tick_locate();
    }

    pub(crate) fn sync_streaming_reveal(&mut self) {
        let active_stream = self
            .state
            .active_branch_id()
            .and_then(|id| self.state.active_runs.get(id))
            .map(|run| {
                (
                    run.run_id,
                    run.epoch,
                    run.phase == RunPhase::Running,
                    run.streaming_text.clone(),
                )
            });
        if let Some((run_id, epoch, running, text)) = active_stream {
            if !text.is_empty() {
                let revealed = self.streaming_reveal.reveal(
                    Some((run_id, epoch)),
                    &text,
                    running,
                    self.now_ms,
                );
                self.state.streaming_reveal_bytes = Some(revealed.len());
                self.state.streaming_caret_alpha =
                    running.then(|| self.streaming_reveal.caret_alpha(self.now_ms));
                return;
            }
        }
        let _ = self.streaming_reveal.reveal(None, "", false, self.now_ms);
        self.state.streaming_reveal_bytes = None;
        self.state.streaming_caret_alpha = None;
    }

    pub(crate) fn note_motion_event(&mut self) {
        self.motion_cause = MotionCause::Interactive;
        self.motion_event_ms = Some(self.now_ms);
    }

    pub(crate) fn finish_motion_frame(&mut self) {
        self.motion_cause = MotionCause::Epistemic;
        self.motion_event_ms = None;
    }

    pub fn take_frame_intents(&mut self) -> Vec<ClientIntent> {
        std::mem::take(&mut self.frame_intents)
    }

    /// Fences the stream after a failed connection or address load. `now_ms` is the host's clock.
    /// A draft held for a page action is dropped, since its conversation did not load.
    pub fn fail_connection(&mut self, status: crate::state::ConnectionStatus, now_ms: u64) {
        if matches!(self.state.connection, crate::state::ConnectionStatus::Connected) || self.plugin_offline_since_ms.is_none() {
            self.plugin_offline_since_ms = Some(now_ms);
        }
        self.snap_surface_motion();
        self.fail_turn_detail_request();
        self.discard_pending_tree_write();
        self.close_tree();
        self.global.pending_compose = None;
        self.clear_plugin_queries();
        self.state.fence_stream(status);
    }

    pub fn snap_surface_motion(&mut self) {
        self.motion_cause = MotionCause::Epistemic;
        self.motion_event_ms = None;
        self.presence.snap_all();
        debug_assert!(self.presence.entries().all(|(_, entry)| entry.logically_open));
        self.launchpad_deck_y.snap(0.0);
        self.pulse_progress.snap(f64::from(u8::from(self.pulse_target_open)));
        self.scroll_motion = None;
    }

    pub(crate) fn snap_motion(&mut self) {
        self.snap_surface_motion();
        self.launchpad_send_waiting = false;
        self.launchpad_prompt_waiting = false;
        self.scroll_router.reset();
        self.touch_scroll = None;
        self.interaction.set_pressed(None, self.now_ms);
    }

    pub(crate) fn sync_presence(
        &mut self,
        key: PresenceKey,
        snapshot: Option<PresenceSnapshot>,
        blocked: bool,
        spec: SpringSpec,
    ) {
        let now = self.motion_event_ms.unwrap_or(self.now_ms) as f64;
        let cause = if blocked { MotionCause::Epistemic } else { self.motion_cause };
        if let Some(snapshot) = snapshot {
            let old = self.presence.get(&key);
            if old.as_ref().is_some_and(|old| !old.snapshot.same_anchor(&snapshot)) {
                self.presence.replace_anchor(key, snapshot, spec, now, cause, self.reduced_motion);
            } else if self.presence.is_logically_open(&key) {
                self.presence.update_snapshot(&key, snapshot);
            } else {
                if key == PresenceKey::CommandPalette { self.palette_scroll = 0.0; }
                if key == PresenceKey::ModelMenu { self.model_menu_scroll = 0.0; }
                self.presence.open(key, snapshot, spec, now, cause, self.reduced_motion);
            }
        } else if blocked || self.presence.is_logically_open(&key) {
            let exit = if spec == SpringSpec::PANEL_UNIT { spec } else { SpringSpec::OVERLAY_EXIT };
            self.presence.close(&key, exit, now, cause, self.reduced_motion);
        }
        self.presence.advance(self.now_ms as f64);
    }

    pub fn selected_text(&self) -> String {
        if self.detail_selection.has_selection() {
            self.detail_selection.selected_text()
        } else {
            self.selection.selected_text()
        }
    }

    pub(crate) fn is_empty_launchpad(&self) -> bool {
        self.team.is_none()
            && self.state.active_branch_path().iter().all(|node| node.kind == NodeKind::Config)
            && self.state.active_runs.is_empty()
    }

    pub(crate) fn workspace_identity(&self) -> (String, String) {
        #[cfg(feature = "visual-fixture")]
        if self.demo.active {
            return (
                self.demo.workspace_name.clone(),
                self.demo.workspace_path.clone(),
            );
        }
        let raw_path = self.current_workspace().unwrap_or_default();
        let name = raw_path
            .rsplit('/')
            .find(|s| !s.is_empty())
            .unwrap_or("vesperforge")
            .to_owned();
        let short_path = abbreviate_home(&raw_path, None);
        (name, short_path)
    }

    pub(crate) fn native_text_input(&self) -> bool {
        self.native_text_input
    }

    pub fn set_native_text_input(&mut self, enabled: bool) {
        self.native_text_input = enabled;
    }

    pub(crate) fn current_title_string(&self) -> String {
        self.current_title().0
    }

    pub(crate) fn palette_selected(&self) -> usize {
        self.command_palette_selected
    }

    pub fn set_now_ms(&mut self, now_ms: u64) {
        self.now_ms = now_ms;
    }

    pub fn set_reduced_motion(&mut self, reduced: bool) {
        if self.reduced_motion != reduced { self.snap_motion(); }
        self.reduced_motion = reduced;
        self.sessions.reduced_motion = reduced;
        self.interaction.set_reduced_motion(reduced);
        self.deck_tray.set_reduced_motion(reduced);
        self.tray_attachments.borrow_mut().set_reduced_motion(reduced);
        self.viewer.set_reduced_motion(reduced);
        self.streaming_reveal.set_reduced_motion(reduced);
        self.fold.reduced_motion = reduced;
        self.fold.pause_collapse.set_reduced_motion(reduced);
    }

    pub fn set_input_modality(&mut self, modality: crate::state::InputModality) -> bool {
        if self.modality == modality {
            return false;
        }
        self.modality = modality;
        if !modality.can_hover {
            self.interaction.clear_pointer(self.now_ms);
            self.hovered_hit_id = None;
            self.hovered_turn = None;
            self.sessions.set_hovering(false);
            self.sessions.hovered_row = None;
            self.tooltip.on_hover_change(None, None, self.now_ms);
        }
        true
    }

    pub fn frame_dirty_mask(&self) -> FrameDirtyMask {
        self.frame_dirty
    }

    pub(crate) fn page_title(&self, title: String) -> String {
        match self.away_mark() {
            Some(AwayMark::Waiting) => format!("● {title}"),
            Some(AwayMark::Done) => format!("✓ {title}"),
            None => title,
        }
    }

    pub fn focus_node(&mut self, node_id: Option<i64>) {
        self.set_focused_node(node_id);
    }

    pub fn load_snapshot(&mut self, snap: SessionSnapshot) {
        if self.state.session.as_ref().is_none_or(|session| {
            session.uid != snap.session.uid || session.workspace_root != snap.session.workspace_root
        }) {
            self.clear_plugin_queries();
            self.plugin_views.change_scope(&self.state);
            self.reset_page_interaction_for_address();
        }
        self.snap_motion();
        self.address_loading = false;
        self.draft_store.signed_in();
        self.team = None;
        self.team_create = None;
        let before = self.snapshot_marks();
        let previous_approval = self.state.external_approval().map(|(call_id, _)| call_id);
        if !snap.models.is_empty() {
            self.composer.available_models = snap.models.clone();
            if let Some(first) = snap.models.first() {
                self.composer.selected_model = first.clone();
            }
        }
        self.state.load_snapshot(snap);
        self.settle_launchpad_team();
        self.reconcile_page_runs();
        self.clear_stale_sent_steers();
        self.composer.slash_completed();
        self.sync_project_declarations();
        self.dialogs = SecurityDialogQueue::new();
        self.state
            .prompted_trust_keys
            .retain(|key| self.state.trusted_hashes.contains(key));
        self.last_health_severity = self.state.boundary.highest_state();
        self.enqueue_pending_trust_if_idle();
        self.settle_after_load(before, previous_approval);
    }

    pub(crate) fn team_member_labels(&self) -> Option<BTreeMap<String, String>> {
        if let Some(team) = &self.team {
            let labels = team
                .snapshot
                .members
                .iter()
                .map(|m| (m.session.clone(), team.member_name(&m.session).to_owned()))
                .collect();
            return Some(labels);
        }
        self.state
            .member_view
            .as_ref()
            .and_then(|view| view.team_id)
            .and_then(|id| self.team_member_labels_cache.get(&id).cloned())
    }

    pub fn load_team_snapshot(&mut self, snap: team::TeamSnapshot) {
        self.snap_motion();
        self.address_loading = false;
        self.draft_store.signed_in();
        self.sessions.stale = true;
        let same_team = self.team.as_ref().is_some_and(|team| team.snapshot.team == snap.team);
        if let Some(team) = self.team.as_mut().filter(|team| team.snapshot.team == snap.team) {
            if snap.last_seq >= team.snapshot.last_seq {
                team.snapshot = snap;
                team.note_run_starts();
            }
        } else {
            self.close_transient_overlays();
            self.clear_text_selection();
            self.stream_reset_for_team();
            self.team = Some(team::TeamState::new(snap));
        }
        if let Some(team) = &self.team {
            let team_id = team.snapshot.team;
            let lead_uid = team.snapshot.lead.clone();
            if team_id > 0 {
                let labels = team
                    .snapshot
                    .members
                    .iter()
                    .map(|m| (m.session.clone(), team.member_name(&m.session).to_owned()))
                    .collect();
                self.team_member_labels_cache.insert(team_id, labels);
            }
            let valid_selected = self
                .team_selected_member
                .as_deref()
                .is_some_and(|uid| team.snapshot.members.iter().any(|m| m.session == uid));
            if !same_team || !valid_selected {
                self.team_selected_member = Some(lead_uid);
                self.team_roster_scroll_y = 0.0;
                self.peek_activity = crate::inspector::PeekActivity::for_team_member();
                self.peek_stream = None;
            }
            if !same_team {
                if team_id > 0 && !self.closed_team_panels.contains(&team_id) {
                    if self.has_rendered_frame {
                        if self.last_viewport.0 >= crate::workbench::RIGHT_DOCK_MIN_W {
                            self.right_stage = crate::inspector::RightStageMode::Team;
                        } else {
                            self.right_stage = crate::inspector::RightStageMode::Closed;
                        }
                        self.pending_team_auto_open = None;
                    } else {
                        self.pending_team_auto_open = Some(team_id);
                    }
                } else {
                    self.pending_team_auto_open = None;
                }
            }
        }
        if self.team.as_ref().is_some_and(|team| team.snapshot.team > 0) {
            if let Some(created) = self.team_create.take() {
                self.composer.clear_branch_draft(&created.session, "main");
            }
            self.launchpad_team = None;
        }
        if let Some(team) = self.team.as_mut() {
            team.sync_questions(self.now_ms);
        }
        self.state.stream_fenced = false;
        self.state.connection = crate::state::ConnectionStatus::Connected;
        self.reconcile_team_context_popover();
    }

    fn stream_reset_for_team(&mut self) {
        self.fold = crate::stream::StreamFold::default();
        self.fold.reduced_motion = self.reduced_motion;
        self.transcript_scroll = VirtualListState::default();
        self.transcript_scroll.follow_tail = true;
        self.turn_menu = None;
        self.hovered_turn = None;
        self.turn_tops.clear();
        self.btw = crate::btw_card::BtwState::default();
        self.queue_tray = Default::default();
        self.last_active_pulse = None;
        self.pulse_target_open = false;
        self.pulse_progress.snap(0.0);
        self.focused_node_id = None;
        self.mention_open = false;
        self.last_files_query_sent = None;
        self.composer.slash_completed();
        self.deck_tray = Default::default();
        self.rollback = None;
        self.locate = None;
        self.undo_toast = None;
        self.state.toast = None;
        self.state.toast_action = None;
        self.state.question_out_of_view = None;
        self.state.approval_out_of_view = None;
        self.state.member_view = None;
        self.processes.open = false;
        self.processes.syncing = false;
        self.retire_member = None;
        if self.right_stage.is_drawer() {
            self.right_stage = crate::inspector::RightStageMode::Team;
        } else {
            self.right_stage = crate::inspector::RightStageMode::Closed;
        }
    }

    pub fn set_team_member_patch(&mut self, team_id: i64, session_uid: &str, ok: bool, body: &str) {
        let Some(team) = self.team.as_mut().filter(|t| t.snapshot.team == team_id) else {
            return;
        };
        if team.selected_patch_member.as_deref() != Some(session_uid) {
            return;
        }
        if ok {
            team.selected_patch_text = Some(body.to_owned());
            team.selected_patch_error = None;
        } else {
            team.selected_patch_text = None;
            team.selected_patch_error = Some(if body.trim().is_empty() {
                "Patch could not be loaded.".to_owned()
            } else {
                body.trim().to_owned()
            });
        }
    }

    pub fn insert_mention(
        &mut self,
        path: &str,
        line: Option<usize>,
        shift: bool,
        intents: &mut Vec<ClientIntent>,
    ) {
        let session_uid = self
            .state
            .session
            .as_ref()
            .map_or("", |s| s.uid.as_str())
            .to_owned();
        let branch_id = self
            .state
            .active_branch_id()
            .unwrap_or("main")
            .to_owned();
        let mut text = self.composer.draft_for(&session_uid, &branch_id).text;
        match line {
            Some(line_no) => {
                let mut replaced = false;
                if shift
                    && let Some((prev_path, prev_start, prev_end)) = self.last_mention.clone()
                    && prev_path == path
                {
                    let old_single = format!("@{path}:L{prev_start} ");
                    let old_range = format!("@{path}:L{prev_start}-{prev_end} ");
                    let lo = prev_start.min(line_no);
                    let hi = prev_start.max(line_no);
                    let next_tok = if lo == hi {
                        format!("@{path}:L{lo} ")
                    } else {
                        format!("@{path}:L{lo}-{hi} ")
                    };
                    if let Some(pos) = text.rfind(&old_range) {
                        text.replace_range(pos..pos + old_range.len(), &next_tok);
                        self.last_mention = Some((path.to_owned(), lo, hi));
                        replaced = true;
                    } else if let Some(pos) = text.rfind(&old_single) {
                        text.replace_range(pos..pos + old_single.len(), &next_tok);
                        self.last_mention = Some((path.to_owned(), lo, hi));
                        replaced = true;
                    }
                }
                if !replaced {
                    if !text.is_empty() && !text.ends_with(char::is_whitespace) {
                        text.push(' ');
                    }
                    text.push_str(&format!("@{path}:L{line_no} "));
                    self.last_mention = Some((path.to_owned(), line_no, line_no));
                }
                self.mention_flash = Some((path.to_owned(), line_no, self.now_ms));
            }
            None => {
                if !text.is_empty() && !text.ends_with(char::is_whitespace) {
                    text.push(' ');
                }
                text.push_str(&format!("@{path} "));
                self.last_mention = None;
            }
        }
        self.composer.set_draft_text(&session_uid, &branch_id, text);
        self.deck_pulse_started_ms = Some(self.now_ms);
        intents.push(ClientIntent::FocusComposer);
    }

    pub fn set_session_diff(
        &mut self,
        session_uid: &str,
        diff: vf_harness_proto::workspace::GitDiffView,
    ) {
        if self.state.session.as_ref().is_some_and(|s| s.uid == session_uid) {
            self.state.workspace_diff = Some(diff);
        }
    }

    pub fn set_worktree_info(
        &mut self,
        session_uid: &str,
        info: Option<vf_harness_proto::workspace::WorktreeInfo>,
    ) {
        if self.state.session.as_ref().is_some_and(|s| s.uid == session_uid) {
            self.state.worktree_info = info;
            if !self.team_available() {
                self.launchpad_team = None;
            }
        }
    }

    pub fn handle_apply_patch_result(
        &mut self,
        target_kind: &str,
        target_id: &str,
        ok: bool,
        res: vf_harness_proto::workspace::ApplyPatchResult,
        intents: &mut Vec<ClientIntent>,
    ) {
        let target = if target_kind == "team" {
            let Some(team_id) = self.team.as_ref().map(|t| t.snapshot.team) else {
                return;
            };
            crate::inspector::ApplyTargetKind::TeamMember {
                team_id,
                session_uid: target_id.to_owned(),
            }
        } else {
            crate::inspector::ApplyTargetKind::Worktree {
                session_uid: target_id.to_owned(),
            }
        };
        let target_label = if target_kind == "team" {
            "team workspace".to_owned()
        } else {
            self.state
                .worktree_info
                .as_ref()
                .and_then(|w| w.source_label.clone())
                .unwrap_or_else(|| "main".to_owned())
        };
        self.note_motion_event();
        if res.dry_run {
            self.apply_dialog = Some(crate::inspector::ApplyPreflightDialog {
                target,
                target_label,
                result: res,
                applying: false,
                opened_at_ms: self.now_ms,
            });
            return;
        }
        if ok && res.applied {
            self.apply_dialog = None;
            let n = res.files.len();
            let text = if n == 1 {
                "Applied 1 file".to_owned()
            } else {
                format!("Applied {n} files")
            };
            self.state.toast = Some(ToastMessage {
                text,
                tone: ToastTone::Success,
            });
            if target_kind == "worktree" {
                intents.push(ClientIntent::FetchSessionDiff {
                    session_uid: target_id.to_owned(),
                });
            }
        } else {
            self.apply_dialog = Some(crate::inspector::ApplyPreflightDialog {
                target,
                target_label,
                result: res,
                applying: false,
                opened_at_ms: self.now_ms,
            });
        }
    }

    pub fn should_refresh_diff(ev: &vf_harness_proto::events::ServerEvent) -> bool {
        use vf_harness_proto::events::{RunPhase, ServerEvent};
        use vf_harness_proto::tree::ExecStatus;
        match ev {
            ServerEvent::ToolCallUpdated { status, .. } => {
                matches!(status, ExecStatus::Done | ExecStatus::Failed | ExecStatus::Denied)
            }
            ServerEvent::RunState { phase, .. } => *phase != RunPhase::Running,
            ServerEvent::FileRollbackSettled { .. } => true,
            _ => false,
        }
    }

    pub fn handle_archive_check_error(&mut self, session_uid: &str, message: &str) {
        if self
            .pending_archive_check
            .as_ref()
            .is_some_and(|(uid, _)| uid == session_uid)
        {
            self.pending_archive_check = None;
        }
        self.archive_worktree_dialog = None;
        self.state.toast = Some(ToastMessage {
            text: message.to_owned(),
            tone: ToastTone::Danger,
        });
    }

    pub fn set_member_peek_data(&mut self, session_uid: &str, diff: vf_harness_proto::workspace::GitDiffView) {
        if let Some(team) = self.team.as_mut()
            && team.snapshot.members.iter().any(|member| member.session == session_uid)
        {
            let (_, files) = crate::bridge::from_git_diff_view(&diff);
            team.peek_cache.insert(session_uid.to_owned(), files);
        }
    }

    pub fn handle_archive_diff_check(
        &mut self,
        session_uid: &str,
        diff: vf_harness_proto::workspace::GitDiffView,
        intents: &mut Vec<ClientIntent>,
    ) {
        let rev = self
            .pending_archive_check
            .take()
            .filter(|(uid, _)| uid == session_uid)
            .map(|(_, r)| r)
            .or_else(|| self.sessions.row(session_uid).map(|r| r.meta_rev))
            .unwrap_or(0);
        let running_jobs = self.session_job_count(session_uid);
        if diff.files.is_empty() && running_jobs == 0 {
            intents.push(ClientIntent::RemoveWorktreeAndArchive {
                session_uid: session_uid.to_owned(),
                expected_meta_rev: rev,
            });
        } else {
            self.note_motion_event();
            self.archive_worktree_dialog = Some(crate::inspector::ArchiveWorktreeDialog {
                remove_worktree: true,
                running_jobs,
                session_uid: session_uid.to_owned(),
                expected_meta_rev: rev,
                files: diff.files.into_iter().map(|f| f.path).collect(),
            });
        }
    }

    pub(crate) fn current_workspace(&self) -> Option<String> {
        if let Some(team) = &self.team {
            return self.sessions.row(&team.snapshot.lead)
                .map(|row| row.workspace.trim()).filter(|path| !path.is_empty()).map(ToOwned::to_owned);
        }
        if let Some(ws) = self
            .state
            .session
            .as_ref()
            .map(|s| s.workspace_root.trim())
            .filter(|w| !w.is_empty())
        {
            return Some(ws.to_owned());
        }
        if let Some(sid) = self.state.session.as_ref().map(|s| s.uid.as_str())
            && let Some(row) = self.sessions.row(sid)
            && !row.workspace.trim().is_empty()
        {
            return Some(row.workspace.clone());
        }
        self.sessions
            .rows
            .first()
            .map(|r| r.workspace.trim())
            .filter(|w| !w.is_empty())
            .map(ToOwned::to_owned)
    }

    pub fn ingest_team_event(&mut self, ev: team::TeamEvent) -> u32 {
        const TEAM_EVENT_NEEDS_RENDER: u32 = 1;
        const TEAM_EVENT_NEEDS_SNAPSHOT: u32 = 1 << 1;

        if self.state.stream_fenced {
            return 0;
        }
        let Some(team) = self.team.as_mut() else {
            return TEAM_EVENT_NEEDS_RENDER;
        };
        if let team::TeamEvent::Journal(event) = &ev {
            if event.seq <= team.snapshot.last_seq {
                return 0;
            }
            self.sessions.stale = true;
        }
        self.state.connection = crate::state::ConnectionStatus::Connected;
        let refresh = team.apply_event(ev);
        team.sync_questions(self.now_ms);
        self.reconcile_team_context_popover();
        self.note_motion_event();
        TEAM_EVENT_NEEDS_RENDER | if refresh { TEAM_EVENT_NEEDS_SNAPSHOT } else { 0 }
    }

    pub fn active_team_id(&self) -> Option<i64> {
        self.team.as_ref().map(|t| t.snapshot.team)
    }

    pub fn team_last_seq(&self) -> u64 {
        self.team.as_ref().map_or(0, |t| t.snapshot.last_seq)
    }

    pub fn load_path_snapshot(&mut self, snap: PathSnapshot) {
        if self.state.session.as_ref().is_none_or(|session| {
            session.uid != snap.addr.session || snap.workspace.as_ref().is_some_and(|workspace| workspace != &session.workspace_root)
        }) {
            self.clear_plugin_queries();
            self.plugin_views = Default::default();
            self.page_interaction = PageInteraction::default();
            self.page_frame = PageFrame::default();
        }
        self.snap_motion();
        self.address_loading = false;
        self.draft_store.signed_in();
        if self.team.take().is_some() {
            self.right_stage = crate::inspector::RightStageMode::Closed;
            self.pending_team_auto_open = None;
            self.team_selected_member = None;
            self.team_roster_scroll_y = 0.0;
            self.close_team_context_popover();
            self.clear_text_selection();
        }
        if snap.member.is_none() {
            self.team_create = None;
            self.retire_member = None;
            self.archive_team = None;
        }
        let before = self.snapshot_marks();
        let previous_approval = self.state.external_approval().map(|(call_id, _)| call_id);
        let previous_review = self.state.review.as_ref().map(|r| r.review_id.clone());
        self.state.load_path_snapshot(snap);
        self.drop_orphaned_viewer();
        self.restore_run_telemetry();
        self.settle_launchpad_team();
        self.clear_stale_sent_steers();
        self.composer.slash_completed();
        self.sync_project_declarations();
        self.dialogs = SecurityDialogQueue::new();
        self.state
            .prompted_trust_keys
            .retain(|key| self.state.trusted_hashes.contains(key));
        self.last_health_severity = self.state.boundary.highest_state();
        self.enqueue_pending_trust_if_idle();
        let same_branch = before == self.snapshot_marks();
        self.settle_after_load(before, previous_approval);
        if self.state.is_read_only_member() {
            self.fold.default_work_open = true;
            self.fold.follow_last_step = true;
        }
        if !same_branch {
            self.review_ui = crate::review_card::ReviewUi::default();
        }
        // A start whose answer this page will not read must not spin forever.
        self.review_ui.starting = false;
        self.after_review_change(previous_review.as_deref().filter(|_| same_branch), true);
    }

    /// Times a restored run from its server start, so the Pulse Bar does not count from page load.
    fn restore_run_telemetry(&mut self) {
        let run = self.state.session.as_ref().zip(self.state.active_branch_id()).and_then(|(s, b)| {
            let run = self.state.active_runs.get(b)?;
            Some((s.uid.clone(), b.to_owned(), run.run_id, run.started_ms))
        });
        let Some((session, branch, run_id, started)) = run else {
            self.telemetry = crate::pulse::TelemetryTracker::default();
            return;
        };
        let wall = self.job_wall_ms();
        let prior = if started > 0 && wall > 0 { wall.saturating_sub(started as u64) } else { 0 };
        self.telemetry.ensure_run_with_prior((&session, &branch, run_id), self.now_ms, prior);
    }

    /// Session and branch before a snapshot replaces them.
    fn snapshot_marks(&self) -> (Option<String>, Option<String>) {
        (
            self.state.session.as_ref().map(|s| s.uid.clone()),
            self.state.active_branch_id().map(ToOwned::to_owned),
        )
    }

    /// Drops the transient state a new snapshot makes stale.
    fn settle_after_load(
        &mut self,
        before: (Option<String>, Option<String>),
        previous_approval: Option<i64>,
    ) {
        let (prev_session, prev_branch) = before;
        let session = self.state.session.as_ref().map(|s| s.uid.clone());
        let branch = self.state.active_branch_id().map(ToOwned::to_owned);
        self.rollback = None;
        self.rollback_pending = None;
        self.rollback_retry = None;
        self.rollback_queued = None;
        self.state.rollback_checking = None;
        let session_changed = prev_session != session;
        self.processes.open = false;
        self.processes.syncing = false;
        if session_changed {
            self.processes = crate::proc_popover::Processes::default();
        }
        if session_changed || prev_branch != branch {
            self.sessions.menu = None;
            self.sessions.editing = None;
            self.turn_menu = None;
            self.close_turn_detail();
            self.selection.set_spans(Vec::new());
            self.selection_pointer = None;
            self.fold.clear_for_navigation(session_changed);
        }
        self.sync_job_count();
        if let Some(row) = session.as_deref().and_then(|uid| self.sessions.row(uid)) {
            self.sessions.seen.insert(row.uid.clone(), row.updated_ms);
        }
        // A jump waits for its own branch. Another branch loading cancels it.
        if self
            .locate
            .as_ref()
            .is_some_and(|l| session.as_deref() != Some(l.session_uid.as_str()) || branch.as_deref() != Some(l.branch_id.as_str()))
        {
            self.locate = None;
        }
        if session_changed || prev_branch != branch {
            self.set_focused_node(None);
            self.reconcile_external_approval(None);
            self.pending_deny_and_steer = None;
            self.composer.model_menu_open = false;
            self.composer.usage_popover_open = false;
            self.command_palette_open = false;
            self.shortcuts_open = false;
            self.plan_revising = false;
            self.ask_other_active = false;
            self.plan_seen_at = None;
            self.ask_seen_at = None;
            self.fold.pause_focus = None;
        } else {
            self.reconcile_external_approval(previous_approval);
        }
        if !self.state.models.is_empty() {
            self.composer.available_models =
                self.state.models.iter().map(|m| m.id.clone()).collect();
        }
        if let Some(sel) = &self.state.model_selection {
            self.composer.selected_model = sel.model.clone();
        } else if let Some(first) = self.state.models.first() {
            self.composer.selected_model = first.id.clone();
        }
        self.settle_pending_fork_edit(session.as_deref(), branch.as_deref());
        self.sync_deny_and_steer_binding();
        if session_changed {
            self.state.workspace_diff = None;
            self.state.worktree_info = None;
            self.collapsed_diffs.clear();
            self.full_diffs.clear();
            self.diff_scroll_x.clear();
            self.diff_scroll_y = 0.0;
            self.focused_diff_line = None;
            self.last_mention = None;
            self.apply_dialog = None;
            self.archive_worktree_dialog = None;
            self.irreversible_revert_dialog = None;
            self.pending_diff_revert = None;
            self.file_action_menu = None;
            self.last_diff_undo = None;
            if self.undo_toast.as_ref().is_some_and(|t| t.action == "diff:undo_revert") {
                self.undo_toast = None;
            }
            self.launchpad_worktree = false;
            self.workspace_editor = None;
        }
        self.model_poll_in_flight = false;
        if self.needs_model_poll() && self.model_poll_at.is_none() {
            self.model_poll_at = Some(self.now_ms.saturating_add(MODEL_POLL_INTERVAL_MS));
        }
    }

    /// Whether `session_uid` and `branch_id` are the branch on screen.
    fn is_active_branch(&self, session_uid: &str, branch_id: &str) -> bool {
        self.state.session.as_ref().is_some_and(|s| s.uid == session_uid)
            && self.state.active_branch_id() == Some(branch_id)
    }

    pub fn ingest_wire_event(&mut self, env: vf_harness_proto::events::Envelope) -> u32 {
        use vf_harness_proto::events::ServerEvent;
        use vf_harness_proto::tree::ExecStatus;

        if env.seq.is_some_and(|seq| seq > 0 && seq <= self.state.last_seq) {
            return 0;
        }
        let flags = match &env.ev {
            ServerEvent::DocPatch { session_uid, .. }
                if !self.state.matches_session(session_uid)
                    && !self.sessions.rows.iter().chain(&self.sessions.archived_rows)
                        .any(|row| row.uid == *session_uid) => 0,
            ServerEvent::DocPatch { .. } => EVENT_NEEDS_RENDER | EVENT_SURFACE_DOC_PATCH,
            ServerEvent::PluginViewPatch(patch)
                if !self.state.matches_session(&env.addr.session)
                    || !self.state.plugin_registrations.contains_key(&patch.plugin_id) => 0,
            ServerEvent::ToolCallUpdated {
                status: ExecStatus::Done | ExecStatus::Failed | ExecStatus::Denied, ..
            } | ServerEvent::FileRollbackSettled { .. } => EVENT_NEEDS_RENDER | EVENT_REFRESH_DIFF,
            ServerEvent::RunState { phase, .. } if *phase != RunPhase::Running => {
                EVENT_NEEDS_RENDER | EVENT_REFRESH_DIFF
            }
            _ => EVENT_NEEDS_RENDER,
        };
        if flags != 0 && !self.state.stream_fenced {
            self.ingest_server_event(ServerEventEnvelope {
                seq: env.seq.unwrap_or(0),
                event: env.ev,
            });
        }
        flags
    }

    pub fn ingest_global_plugin_patch(
        &mut self,
        patch: vf_harness_proto::events::PluginViewPatch,
    ) -> bool {
        if !self.state.plugin_registrations.contains_key(&patch.plugin_id) {
            return false;
        }
        self.queue_plugin_patch(patch);
        self.needs_rerender = true;
        true
    }

    pub fn ingest_server_event(&mut self, env: ServerEventEnvelope) {
        if let vf_harness_proto::events::ServerEvent::PluginViewPatch(patch) = env.event {
            self.queue_plugin_patch(patch);
            self.needs_rerender = true;
            return;
        }
        self.note_motion_event();
        let review_event = matches!(env.event, vf_harness_proto::events::ServerEvent::ReviewUpdated { .. });
        let previous_review = review_event.then(|| self.state.review.clone()).flatten();
        match &env.event {
            // The agent renamed the session: the row changes in place.
            vf_harness_proto::events::ServerEvent::DocPatch {
                session_uid,
                scope,
                key,
                value,
                ..
            } if scope == "session_meta" => {
                let meta_rev = value.get("meta_rev").and_then(Value::as_u64);
                let archived = if key.as_deref() == Some("archived") && value.is_boolean() {
                    // Opening a turn clears the flag with a scalar patch.
                    value.as_bool()
                } else {
                    value.get("archived").and_then(Value::as_bool)
                };
                if let Some(archived) = archived {
                    self.apply_archive_event(session_uid, archived, meta_rev);
                }
                if let Some(title) = value.get("title").and_then(Value::as_str) {
                    self.sessions.apply_title(session_uid, title, meta_rev.unwrap_or(0));
                    if self.state.session_meta_rev.unwrap_or(0) <= meta_rev.unwrap_or(0)
                        && let Some(session) = self.state.session.as_mut().filter(|s| &s.uid == session_uid)
                    {
                        session.title = title.to_owned();
                    }
                }
                if let Some(rev) = meta_rev
                    && self.state.session.as_ref().is_some_and(|s| &s.uid == session_uid)
                    && self.state.session_meta_rev.unwrap_or(0) <= rev
                {
                    self.state.session_meta_rev = Some(rev);
                }
                let patched_workspace = if key.as_deref() == Some("workspace") {
                    value
                        .as_str()
                        .or_else(|| value.get("workspace").and_then(Value::as_str))
                } else {
                    value.get("workspace").and_then(Value::as_str)
                };
                if let Some(ws) = patched_workspace
                    && self.state.session.as_ref().is_some_and(|s| &s.uid == session_uid && s.workspace_root != ws)
                {
                    if let Some(session) = self.state.session.as_mut() {
                        session.workspace_root = ws.to_owned();
                    }
                    self.launchpad_worktree = false;
                    self.sessions.stale = true;
                }
                // Every client of the session follows a switched approval mode.
                if let Some(mode) = value
                    .get("mode")
                    .and_then(|m| serde_json::from_value::<crate::state::PermissionMode>(m.clone()).ok())
                    && self.state.session.as_ref().is_some_and(|s| &s.uid == session_uid)
                    && let Some(perms) = self.state.permissions.as_mut()
                {
                    if mode == crate::state::PermissionMode::Plan
                        && perms.mode != crate::state::PermissionMode::Plan
                    {
                        perms.pre_plan_mode = Some(perms.mode);
                    }
                    perms.mode = mode;
                }
            }
            // A run starting, waiting or ending changes the row's status and preview.
            vf_harness_proto::events::ServerEvent::RunState {
                session_uid,
                branch_id,
                run_id,
                phase,
                ..
            } => {
                self.sessions.stale = true;
                if *phase == RunPhase::Running && self.is_active_branch(session_uid, branch_id) {
                    self.telemetry.ensure_run((session_uid, branch_id, *run_id), self.now_ms);
                }
            }
            // Live rates belong to the branch on screen and to its current run only.
            vf_harness_proto::events::ServerEvent::TokenDelta {
                session_uid,
                branch_id,
                run_id,
                ..
            }
            | vf_harness_proto::events::ServerEvent::ReasoningDelta {
                session_uid,
                branch_id,
                run_id,
                ..
            } if self.is_active_branch(session_uid, branch_id) => {
                self.telemetry.ensure_run((session_uid, branch_id, *run_id), self.now_ms);
                self.telemetry.record_delta(self.now_ms);
            }
            vf_harness_proto::events::ServerEvent::RunProgress {
                session_uid,
                branch_id,
                run_id,
                stage: vf_harness_proto::events::RunProgressStage::Prefilling,
                completed: Some(completed),
                ..
            } if self.is_active_branch(session_uid, branch_id) => {
                self.telemetry.ensure_run((session_uid, branch_id, *run_id), self.now_ms);
                self.telemetry.record_prefill(*completed, self.now_ms);
            }
            // A tool step, or a prefill without chunk counts, starts the next model call of the
            // run: its rates start over.
            vf_harness_proto::events::ServerEvent::RunProgress {
                session_uid,
                branch_id,
                run_id,
                stage:
                    vf_harness_proto::events::RunProgressStage::RunningTool
                    | vf_harness_proto::events::RunProgressStage::Prefilling,
                ..
            } if self.is_active_branch(session_uid, branch_id) => {
                if !self.telemetry.ensure_run((session_uid, branch_id, *run_id), self.now_ms) {
                    self.telemetry.begin_step();
                }
            }
            vf_harness_proto::events::ServerEvent::UsageUpdated {
                session_uid,
                branch_id,
                input_tokens,
                cache_read_tokens,
                cache_write_tokens,
                ..
            } if self.is_active_branch(session_uid, branch_id) => {
                let cached = cache_read_tokens.unwrap_or(0);
                let total = crate::state::prompt_token_total(*input_tokens, *cache_read_tokens, *cache_write_tokens);
                self.telemetry.cached_percent = (total > 0)
                    .then(|| ((cached as f64 / total as f64) * 100.0).round() as u8);
            }
            _ => {}
        }
        let previous_approval = self.state.external_approval().map(|(call_id, _)| call_id);
        let removed_trust_plugin = match &env.event {
            vf_harness_proto::events::ServerEvent::DocPatch {
                session_uid,
                scope,
                plugin_id,
                value,
                ..
            } if scope == "plugin_trust"
                && self
                    .state
                    .session
                    .as_ref()
                    .is_some_and(|s| s.uid == *session_uid)
                && value.get("removed").and_then(Value::as_bool) == Some(true) =>
            {
                Some(
                    value
                        .get("plugin_id")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .unwrap_or(plugin_id.as_str())
                        .to_owned(),
                )
            }
            _ => None,
        };
        let is_trust_patch = matches!(
            &env.event,
            vf_harness_proto::events::ServerEvent::DocPatch { scope, .. } if scope == "plugin_trust"
        );
        let pending_rollback =
            match &env.event {
                vf_harness_proto::events::ServerEvent::FileRollbackSettled {
                    session_uid,
                    branch_id,
                    node_id,
                    ..
                } if self.pending_rollback_toast.as_ref().is_some_and(
                    |(session, branch, node)| {
                        session == session_uid && branch == branch_id && node == node_id
                    },
                ) && self.rollback_view_is(session_uid, branch_id) =>
                {
                    Some(*node_id)
                }
                _ => None,
            };
        let run_state_event = match &env.event {
            vf_harness_proto::events::ServerEvent::RunState {
                session_uid,
                branch_id,
                phase,
                run_id,
                ..
            } => Some((session_uid.clone(), branch_id.clone(), *phase, *run_id)),
            _ => None,
        };
        let committed_reasoning_id = match &env.event {
            vf_harness_proto::events::ServerEvent::NodeCommitted {
                session_uid,
                branch_id,
                node,
            } if node.kind == NodeKind::Reasoning && self.is_active_branch(session_uid, branch_id) => {
                Some(node.id)
            }
            _ => None,
        };
        let injected_user_node = match &env.event {
            vf_harness_proto::events::ServerEvent::NodeCommitted {
                session_uid,
                branch_id,
                node,
            } if node.kind == NodeKind::User => {
                Some((session_uid.clone(), branch_id.clone(), node.body.clone(), node.id))
            }
            _ => None,
        };
        let job_update = matches!(&env.event, vf_harness_proto::events::ServerEvent::JobUpdated { .. });
        let branch_moved = matches!(&env.event, vf_harness_proto::events::ServerEvent::BranchMoved {
            session_uid, branch_id, ..
        } if self.is_active_branch(session_uid, branch_id));
        let was_offline = self.is_offline();
        self.state.apply_server_event(env);
        self.settle_launchpad_team();
        if let Some(node_id) = committed_reasoning_id {
            self.fold.migrate_streaming_thought(node_id);
        }
        if branch_moved { self.drop_orphaned_viewer(); }
        if self.page_frame.receipts && run_state_event.as_ref().is_some_and(|(session, branch, phase, _)|
            *phase == RunPhase::Done && self.is_active_branch(session, branch))
        {
            self.plugin_views.refresh();
        }
        if job_update {
            self.sync_job_count();
            self.sessions.stale = true;
        }
        if review_event {
            self.settle_review_event(previous_review);
        }
        if let Some((sid, bid, body, node_id)) = injected_user_node
            && self.state.session.as_ref().is_some_and(|s| s.uid == sid)
        {
            // A steer or follow-up leaving the tray fades in on the stream a beat after its row
            // fades out.
            let left_at = if self.composer.pop_injected_sent_steer(&sid, &bid, &body) {
                Some(self.now_ms)
            } else {
                self.queue_tray.take_relayed(&body, self.now_ms)
            };
            if let Some(at) = left_at {
                let start = at
                    .saturating_add(crate::tray_queue::RELAY_DELAY_MS)
                    .max(self.now_ms);
                self.fold.relay_in.insert(node_id, start);
            }
        }
        if let Some((sid, bid, phase, run_id)) = run_state_event
            && self.state.session.as_ref().is_some_and(|s| s.uid == sid)
        {
            if !matches!(phase, RunPhase::Running | RunPhase::Parked) {
                self.settle_page_run_closed(&sid, &bid, run_id);
            }
            match phase {
                RunPhase::Done => {
                    self.composer.clear_sent_steers(&sid, &bid);
                    if !was_offline && let Some(intent) = self.dispatch_next_queued(&sid, &bid) {
                        self.frame_intents.push(intent);
                    }
                }
                RunPhase::Failed | RunPhase::Aborted | RunPhase::Interrupted | RunPhase::Fenced => {
                    self.composer.clear_sent_steers(&sid, &bid);
                    self.composer.pause_queue(&sid, &bid);
                }
                RunPhase::Running | RunPhase::Parked => {}
            }
            // The receipt of the finished turn fades in as the Pulse Bar closes.
            if !matches!(phase, RunPhase::Running | RunPhase::Parked)
                && self.state.active_branch_id() == Some(bid.as_str())
            {
                self.fold.receipt_in = Some(self.now_ms);
            }
        }
        self.reconcile_external_approval(previous_approval);
        self.sync_deny_and_steer_binding();
        if self.focused_node_id.is_some_and(|id| {
            !self.state.nodes.contains_key(&id)
                && self
                    .state
                    .execs
                    .get(&id)
                    .is_some_and(|entry| entry.pending_approval.is_none())
        }) {
            self.set_focused_node(None);
        }
        if let Some(node_id) = pending_rollback {
            self.show_rollback_receipt(node_id);
        }
        self.refresh_tree();
        self.finish_tree_rollback();
        self.sync_away();
        if let Some((_, _, ref mut ts)) = self.state.reload_success
            && *ts == 0
        {
            *ts = self.now_ms;
        }
        if let Some(pid) = removed_trust_plugin
            && let Some(ret) = self.dialogs.remove_trust_for_plugin(&pid, self.now_ms)
        {
            self.set_focused_node(Some(ret));
        }
        if self.dialogs.is_open()
            && let Some(ret) = self.dialogs.prune_stale_elevation(|call| self.state.sandbox_answerable(call), self.now_ms)
        {
            self.set_focused_node(Some(ret));
        }
        if is_trust_patch {
            self.sync_project_declarations();
            self.enqueue_pending_trust_if_idle();
        }
        self.sync_health_cues();
    }

    fn enqueue_pending_trust_if_idle(&mut self) {
        let sid = self.state.session.as_ref().map_or("", |s| s.uid.as_str());
        let bid = self.state.active_branch_id().unwrap_or("main");
        let draft = self.composer.draft_for(sid, bid);
        let composer_busy = self.composer.focused && !draft.text.trim().is_empty();
        let run_active = self
            .state
            .active_runs
            .values()
            .any(|r| r.phase == RunPhase::Running);
        if !composer_busy && !run_active {
            let pending: Vec<_> = self
                .state
                .pending_trust_requests
                .values()
                .cloned()
                .collect();
            for req in pending {
                let key = (req.plugin_id.clone(), req.content_hash.clone());
                if self.state.prompted_trust_keys.insert(key) {
                    self.dialogs
                        .enqueue_trust(req, self.now_ms, self.focused_node_id);
                }
            }
        }
    }

    pub fn handle_action_response(&mut self, op_id: Option<&str>, resp: ActionResponse) {
        let failed_fork_msg = match &resp {
            ActionResponse::Rejected { message, .. } => Some(message.clone()),
            ActionResponse::StaleView { .. } => {
                Some("Branch changed while forking. Your draft was kept.".to_owned())
            }
            ActionResponse::Accepted { .. } => None,
        };
        self.state.handle_action_response(op_id, resp);
        if let Some(failed_msg) = failed_fork_msg
            && matches!(
                self.pending_fork_edit.as_ref().map(|p| &p.kind),
                Some(PendingForkEditKind::ForkParent { .. })
            )
        {
            self.pending_fork_edit = None;
            let text = if failed_msg.trim().is_empty() {
                "Could not fork from the parent message. Your draft was kept.".to_owned()
            } else {
                failed_msg
            };
            self.state.toast = Some(ToastMessage {
                text,
                tone: ToastTone::Danger,
            });
        }
        if let Some((_, _, ref mut ts)) = self.state.reload_success
            && *ts == 0
        {
            *ts = self.now_ms;
        }
        if let Some((pid, stage, msg)) = self.state.last_trust_error.take()
            && let Some(active) = self.dialogs.active.as_mut()
            && let QueuedSecurityDialog::Trust(t) = &mut active.payload
            && t.req.plugin_id == pid
        {
            t.apply_state = TrustApplyState::Error {
                stage,
                message: msg,
            };
        }
        let trust_settled = self.dialogs.active.as_ref().is_some_and(|a| {
            matches!(
                &a.payload,
                QueuedSecurityDialog::Trust(t)
                    if matches!(t.apply_state, TrustApplyState::Applying { .. })
                        && self.state.trusted_hashes.contains(&(
                            t.req.plugin_id.clone(),
                            t.req.content_hash.clone(),
                        ))
            )
        });
        if trust_settled && let Some(ret) = self.dialogs.advance(self.now_ms) {
            self.set_focused_node(Some(ret));
        }
        self.sync_health_cues();
    }

    /// Settles an in-flight prompt submission, restoring draft and optional retry identity on failure.
    pub fn handle_prompt_response(
        &mut self,
        op_id: &str,
        ok: bool,
        retry_same_op: bool,
        message: Option<&str>,
        run_id: Option<i64>,
    ) {
        if ok {
            self.draft_store.poke(self.now_ms);
            if self.active_deny_and_steer_op_id.as_deref() == Some(op_id) {
                self.active_deny_and_steer_op_id = None;
            }
            if let Some(pending) = self.composer.finish_pending_send(op_id)
                && pending.target.kind == SubmitKind::Prompt
                && let Some(run_id) = run_id
            {
                self.state
                    .remember_run_turn_key(run_id, pending.target.turn_key);
                // A short run can end before its prompt is acknowledged. Its end found a send in
                // flight and held the queue, so the next follow-up goes now.
                let ended = self.state.terminal_runs.contains(&run_id)
                    && !self.state.active_runs.contains_key(&pending.branch_id);
                if ended
                    && !self.is_offline()
                    && let Some(intent) = self.dispatch_next_queued(&pending.session_uid, &pending.branch_id)
                {
                    self.frame_intents.push(intent);
                }
            }
            return;
        }
        let was_deny_and_steer = self.active_deny_and_steer_op_id.as_deref() == Some(op_id);
        if was_deny_and_steer {
            self.active_deny_and_steer_op_id = None;
        }
        let restored = self.composer.fail_pending_send(op_id, retry_same_op);
        if restored { self.launchpad_send_waiting = false; }
        let err_text = message
            .map(str::trim)
            .filter(|m| !m.is_empty())
            .unwrap_or("Request failed")
            .to_owned();
        let err_text = if was_deny_and_steer {
            format!("Denied, but steer was not sent: {err_text}")
        } else if restored {
            err_text
        } else {
            format!("{err_text}. The message is kept and returns after you send the current draft.")
        };
        self.state.toast = Some(ToastMessage {
            text: err_text,
            tone: ToastTone::Danger,
        });
    }

    fn set_focused_node(&mut self, node_id: Option<i64>) {
        let approval = node_id
            .and_then(|id| self.state.visible_approval(id))
            .cloned();
        if self.focused_node_id != node_id || self.focused_approval != approval {
            self.focused_node_id = node_id;
            self.focused_approval = approval;
            self.card_focus_item = None;
            self.focused_card_at_ms = node_id
                .filter(|id| self.state.execs.contains_key(id))
                .map(|id| (id, self.now_ms));
        }
    }

    fn reconcile_external_approval(&mut self, previous: Option<i64>) {
        self.state.keep_external_approval(previous);
        let current = self.state.external_approval().map(|(call_id, _)| call_id);
        if (previous.is_some() && previous == self.focused_node_id && previous != current)
            || self.focused_approval.as_ref().is_some_and(|approval| {
                self.state.visible_approval(approval.call_node_id) != Some(approval)
            })
        {
            self.set_focused_node(None);
        }
    }

    fn approval_intent(
        &self,
        approval: &ApprovalId,
        decision: ApprovalDecision,
    ) -> Option<ClientIntent> {
        (!self.address_loading
            && self.state.visible_approval(approval.call_node_id) == Some(approval))
        .then(|| ClientIntent::ResolveApproval {
            approval: approval.clone(),
            decision,
        })
    }

    fn current_deny_and_steer_target(&self) -> Option<(String, String, i64, String, ApprovalId)> {
        if self.address_loading {
            return None;
        }
        let offline = self.state.connection.is_offline();
        let session_uid = self.state.session.as_ref()?.uid.clone();
        if session_uid.is_empty() {
            return None;
        }
        let branch_id = self.state.active_branch_id()?.to_owned();
        if !self.composer.can_send(&session_uid, &branch_id, offline)
            || crate::bridge::draft_blocked_by_modality(&self.state, &self.composer.draft_for(&session_uid, &branch_id).attachments)
        {
            return None;
        }
        let turn_key = match crate::composer::composer_route(&self.state, &branch_id) {
            crate::composer::ComposerRoute::Steer { turn_key } => turn_key,
            _ => return None,
        };
        let run_id = self.state.active_runs.get(&branch_id)?.run_id;
        let (_, overlay) = self.state.active_approval()?;
        let approval = overlay.pending_approval.clone()?;
        Some((session_uid, branch_id, run_id, turn_key, approval))
    }

    /// The bound approval whose `Deny and steer` has the focus, as `call_node_id:fingerprint`.
    pub(crate) fn deny_and_steer_focus(&self) -> Option<String> {
        let bound = self.deny_and_steer_binding.as_ref().filter(|_| self.composer.deny_and_steer_focused)?;
        Some(format!("{}:{}", bound.approval.call_node_id, bound.approval.fingerprint))
    }

    fn sync_deny_and_steer_binding(&mut self) {
        let Some((session_uid, branch_id, run_id, turn_key, approval)) =
            self.current_deny_and_steer_target()
        else {
            self.deny_and_steer_binding = None;
            self.composer.deny_and_steer_focused = false;
            return;
        };
        let unchanged = self.deny_and_steer_binding.as_ref().is_some_and(|b| {
            b.session_uid == session_uid
                && b.branch_id == branch_id
                && b.run_id == run_id
                && b.turn_key == turn_key
                && b.approval == approval
        });
        if !unchanged {
            self.deny_and_steer_binding = Some(DenyAndSteerBinding {
                session_uid,
                branch_id,
                run_id,
                turn_key,
                approval,
                armed_at_ms: self.now_ms,
            });
            self.composer.deny_and_steer_focused = false;
        }
    }

    fn trigger_deny_and_steer(&mut self, intents: &mut Vec<ClientIntent>) {
        if self.pending_deny_and_steer.is_some() {
            return;
        }
        let Some(bound) = self.deny_and_steer_binding.clone() else {
            return;
        };
        if self.now_ms.saturating_sub(bound.armed_at_ms) < APPROVAL_REARM_MS {
            return;
        }
        let still_matches = self.current_deny_and_steer_target().is_some_and(
            |(session_uid, branch_id, run_id, turn_key, approval)| {
                session_uid == bound.session_uid
                    && branch_id == bound.branch_id
                    && run_id == bound.run_id
                    && turn_key == bound.turn_key
                    && approval == bound.approval
            },
        );
        if !still_matches
            || self.state.visible_approval(bound.approval.call_node_id) != Some(&bound.approval)
        {
            self.state.toast = Some(ToastMessage {
                text: "That approval is no longer pending.".to_owned(),
                tone: ToastTone::Warning,
            });
            self.sync_deny_and_steer_binding();
            return;
        }
        if let Some(intent) = self.approval_intent(&bound.approval, ApprovalDecision::Deny) {
            self.pending_deny_and_steer = Some(PendingDenyAndSteer {
                session_uid: bound.session_uid,
                branch_id: bound.branch_id,
                run_id: bound.run_id,
                turn_key: bound.turn_key,
                approval: bound.approval,
            });
            self.composer.deny_and_steer_focused = false;
            intents.push(intent);
        }
    }

    fn handle_approval_resolved(
        &mut self,
        approval: ApprovalId,
        decision: ApprovalDecision,
        ok: bool,
        message: Option<&str>,
        intents: &mut Vec<ClientIntent>,
    ) {
        if ok && decision == ApprovalDecision::AllowSession {
            if let Some(ov) = self.state.execs.get(&approval.call_node_id)
                && let Some(rule) = &ov.session_rule
                && !self.state.session_rules.iter().any(|r| r.id == rule.id)
            {
                self.state.session_rules.push(rule.clone());
            }
            return;
        }
        let Some(pending) = self.pending_deny_and_steer.as_ref() else {
            return;
        };
        if pending.approval != approval || decision != ApprovalDecision::Deny {
            return;
        }
        let pending = self.pending_deny_and_steer.take().unwrap();
        if !ok {
            let err_text = message
                .map(str::trim)
                .filter(|m| !m.is_empty())
                .unwrap_or("Could not deny the approval.");
            self.state.toast = Some(ToastMessage {
                text: err_text.to_owned(),
                tone: ToastTone::Danger,
            });
            return;
        }
        let offline = self.state.connection.is_offline();
        let same_session = self
            .state
            .session
            .as_ref()
            .is_some_and(|s| s.uid == pending.session_uid);
        let same_branch = self.state.active_branch_id() == Some(pending.branch_id.as_str());
        let same_run = self
            .state
            .active_runs
            .get(&pending.branch_id)
            .is_some_and(|r| r.run_id == pending.run_id)
            && self.state.run_turn_key(&pending.branch_id) == Some(pending.turn_key.as_str());
        if self.address_loading
            || !same_session
            || !same_branch
            || !same_run
            || !self
                .composer
                .can_send(&pending.session_uid, &pending.branch_id, offline)
        {
            self.state.toast = Some(ToastMessage {
                text: "Denied, but steer was not sent. Your draft is still in the box.".to_owned(),
                tone: ToastTone::Warning,
            });
            return;
        }
        let draft = self
            .composer
            .draft_for(&pending.session_uid, &pending.branch_id);
        let op_id = self.state.next_op_id();
        let target = SendTarget {
            kind: SubmitKind::Steer,
            turn_key: pending.turn_key,
            head_node_id: None,
            op_id: op_id.clone(),
        };
        self.composer.record_sent_steer(
            &pending.session_uid,
            &pending.branch_id,
            target.op_id.clone(),
            draft.text.clone(),
        );
        let intent = Self::build_submit_intent(
            &pending.session_uid,
            &pending.branch_id,
            target.clone(),
            draft.text.clone(),
            &draft.attachments,
        );
        self.composer
            .begin_pending_send(&pending.session_uid, &pending.branch_id, target, draft);
        self.active_deny_and_steer_op_id = Some(op_id);
        intents.push(intent);
    }

    fn sync_health_cues(&mut self) {
        let new_sev = self.state.boundary.highest_state();
        if let Some(sev) = new_sev
            && self.last_health_severity.is_none_or(|prev| sev > prev)
            && sev > PluginHealthState::Healthy
        {
            if let Some(rec) = self
                .state
                .boundary
                .records()
                .into_iter()
                .find(|r| !r.disabled && r.state == sev)
            {
                let msg = match sev {
                    PluginHealthState::BreakerOpen => {
                        format!(
                            "{} isolated after {} failures",
                            rec.plugin_id,
                            rec.strikes.max(3)
                        )
                    }
                    PluginHealthState::NeedsTrust => format!("{} needs trust", rec.plugin_id),
                    PluginHealthState::RolledBack => format!("{} reload failed", rec.plugin_id),
                    PluginHealthState::Degraded => format!("{} degraded", rec.plugin_id),
                    PluginHealthState::Healthy => String::new(),
                };
                if !msg.is_empty() {
                    self.live_announcement = Some(msg);
                }
            }
        }
        self.last_health_severity = new_sev;
    }

    pub fn set_theme_mode(&mut self, mode: ThemeMode) {
        self.snap_motion();
        self.mode = mode;
        self.theme.replay_overrides_for_mode(mode);
    }

    /// Sets the global reading font scale and invalidates layout caches when `text_base` changes.
    pub fn set_font_scale(&mut self, scale: f32) -> f32 {
        let previous = self.theme.geometry().text_base;
        let applied = self.theme.set_font_scale(scale);
        if self.theme.geometry().text_base != previous {
            self.snap_motion();
            self.force_full_frame = true;
            *self.page_paint.borrow_mut() = None;
        }
        applied
    }

    fn reset_page_interaction_for_address(&mut self) {
        let sidebar_scroll = if matches!(self.global.route, Some(crate::global_stage::GlobalRoute::Page { .. })) {
            self.page_interaction.sidebar_scroll
        } else { 0.0 };
        self.page_interaction = crate::view_renderer::PageInteraction { sidebar_scroll, ..Default::default() };
    }

    pub fn begin_address_load(&mut self) {
        self.panels.drawer_left_open = false;
        self.peek_stream = None;
        self.reset_viewer();
        self.clear_plugin_queries();
        self.plugin_views.address_loading();
        self.reset_page_interaction_for_address();
        self.snap_motion();
        self.last_escape_ms = None;
        self.close_turn_detail();
        if let Some(request) = &self.tree_nav.writing { self.discard_tree_request(request.generation); }
        self.close_tree();
        self.tree_nav.cache = None;
        self.tree_nav.undo = None;
        self.tree_after_rollback = None;
        self.tree_rollback_record = None;
        self.tree_undoing_files = false;
        self.address_loading = true;
        self.pending_archive_check = None;
        self.set_focused_node(None);
        self.deny_and_steer_binding = None;
        self.pending_deny_and_steer = None;
        self.composer.deny_and_steer_focused = false;
        self.composer.slash_completed();
        self.irreversible_revert_dialog = None;
        self.pending_diff_revert = None;
        self.file_action_menu = None;
        self.last_diff_undo = None;
        if self.undo_toast.as_ref().is_some_and(|t| t.action == "diff:undo_revert") {
            self.undo_toast = None;
        }
        self.sync_project_declarations();
    }

    fn sync_project_declarations(&mut self) {
        self.snap_motion();
        self.key_router.clear_plugins();
        let mut commands = Vec::new();
        let mut occupied: BTreeSet<String> = BUILTIN_SLASH_COMMANDS
            .iter()
            .map(|item| item.command.to_owned())
            .collect();
        if !self.address_loading && !self.state.safe_mode {
            for reg in self.state.plugin_registrations.values() {
                if reg.disabled || reg.needs_trust || reg.diagnostic.is_some() {
                    continue;
                }
                let mut actions = BTreeMap::new();
                for command in &reg.declarations.commands {
                    let label = format!("/{}", command.name);
                    let name = label.to_ascii_lowercase();
                    if !occupied.insert(name.clone()) {
                        continue;
                    }
                    let action = format!("{}:{}/{}", reg.plugin_id, reg.content_hash, command.name);
                    actions.insert(command.name.as_str(), action.clone());
                    commands.push((
                        name,
                        ProjectSlashCommand {
                            label,
                            description: command.description.clone(),
                            action,
                            template: command.template.clone(),
                        },
                    ));
                }
                for binding in &reg.declarations.keybindings {
                    if let Some(action) = actions.get(binding.command.as_str()) {
                        self.key_router.register_plugin_binding(
                            &reg.plugin_id,
                            binding.chord.clone(),
                            action,
                        );
                    }
                }
            }
            for (plugin, view) in self.state.plugin_pages().filter(|(_, view)| view.param.is_none()) {
                let label = format!("/{}-{}", plugin.plugin_id, view.id);
                if occupied.insert(label.clone()) {
                    commands.push((label.clone(), ProjectSlashCommand { label,
                        description: format!("{} / {}", plugin.title(), view.title),
                        action: format!("view:{}/{}", plugin.plugin_id, view.id), template: None }));
                }
            }
        }
        commands.sort_by(|(a, _), (b, _)| a.cmp(b));
        let commands = commands.into_iter().map(|(_, command)| command).collect();
        if self.composer.project_commands != commands {
            self.composer.project_commands = commands;
            self.composer.slash_selected = 0;
        }
    }

    /// Renders a full frame at `(viewport_w, viewport_h, dpr)` and retains hit regions.
    pub fn render_frame(&mut self, viewport_w: f32, viewport_h: f32, dpr: f32) -> RenderedAppFrame {
        self.reconcile_loaded_draft();
        self.prepare_plugin_frame();
        self.fold.collect_open_steps(&mut self.state.open_thought_nodes);
        if !self.state.live_output.is_empty() || !self.fold.live_tool_tails.is_empty() {
            let wall = self.job_wall_ms();
            self.fold.wall_ms = if wall > 0 { wall } else { self.now_ms };
        } else {
            self.fold.wall_ms = 0;
        }
        if let Some(team) = self.team.as_mut() {
            team.sample_telemetry(self.now_ms);
        } else {
            self.sync_pause_cards_before_render();
        }
        #[cfg(feature = "visual-fixture")]
        {
            if self.demo.deck_states_showcase {
                return crate::demo::render_deck_showcase_frame(self, viewport_w, viewport_h, dpr);
            }
            if self.demo.state_name == "active" && self.last_frame.is_none() && viewport_w < crate::tokens::NARROW_BREAKPOINT {
                self.transcript_scroll.scroll_y = 146.5;
            }
        }
        self.fold.begin_frame();
        self.peek_activity.fold.begin_frame();
        let mut frame = crate::workbench::render_workbench_frame(self, viewport_w, viewport_h, dpr);
        let pruned_tails = self.fold.end_frame() | self.peek_activity.fold.end_frame();
        self.finish_plugin_frame();
        frame.intents.append(&mut self.frame_intents);
        // A pause card that left or entered the view changes the Pulse Bar, so the browser asks for
        // one more frame even when this frame had nothing else to animate.
        if (self.team.is_none() && self.sync_pause_cards_after_render(viewport_h)) || pruned_tails || self.needs_rerender {
            frame.next_timer_ms = self.compute_next_timer_ms();
        }
        frame
    }

    fn sync_pause_cards_before_render(&mut self) {
        if let Some(perms) = self.state.permissions.as_ref()
            && perms.mode == crate::state::PermissionMode::Plan
        {
            let target = perms.pre_plan_mode.unwrap_or(crate::state::PermissionMode::Ask);
            self.fold.plan_implement_tooltip = Some(format!("Switches to {}", crate::state::permission_label(target)));
        } else {
            self.fold.plan_implement_tooltip = None;
        }

        let sid = self.state.session.as_ref().map_or("", |s| s.uid.as_str());
        let bid = self.state.active_branch_id().unwrap_or("main");
        let draft_empty = self.composer.draft_for(sid, bid).text.trim().is_empty();
        let overlay_open = self.has_modal_overlay()
            || self.permission_menu_open
            || self.composer.model_menu_open
            || self.composer.slash_menu_open
            || self.mention_open;

        if self.state.plan_is_pending()
            && let Some(plan) = self.state.plan.as_ref()
        {
            let nid = plan.updated_node_id;
            let seen_ms = match self.plan_seen_at {
                Some((id, ms)) if id == nid => ms,
                _ => {
                    self.plan_seen_at = Some((nid, self.now_ms));
                    if draft_empty && !overlay_open && self.fold.pause_focus.is_none() {
                        self.fold.pause_focus = Some(crate::stream::PauseFocus::Plan(nid));
                        if self.composer.focused {
                            self.composer.focused = false;
                            self.frame_intents.push(ClientIntent::BlurComposer);
                        }
                    }
                    self.now_ms
                }
            };
            self.fold.plan_armed = self.now_ms.saturating_sub(seen_ms) >= 500;
        } else {
            self.plan_seen_at = None;
            self.plan_revising = false;
            self.fold.plan_armed = true;
            if matches!(self.fold.pause_focus, Some(crate::stream::PauseFocus::Plan(_))) {
                self.fold.pause_focus = None;
            }
        }

        if let Some(req) = self.state.active_question() {
            let cid = req.call_node_id;
            let seen_ms = match self.ask_seen_at {
                Some((id, ms)) if id == cid => ms,
                _ => {
                    self.ask_seen_at = Some((cid, self.now_ms));
                    if draft_empty && !overlay_open {
                        self.fold.pause_focus = Some(crate::stream::PauseFocus::Ask(cid));
                        if self.composer.focused {
                            self.composer.focused = false;
                            self.frame_intents.push(ClientIntent::BlurComposer);
                        }
                    }
                    self.now_ms
                }
            };
            self.fold.ask_armed = self.now_ms.saturating_sub(seen_ms) >= 500;
        } else {
            self.ask_seen_at = None;
            self.ask_other_active = false;
            self.fold.ask_armed = true;
            if matches!(self.fold.pause_focus, Some(crate::stream::PauseFocus::Ask(_))) {
                self.fold.pause_focus = None;
            }
        }
    }

    /// Records which pending question or approval card sits outside the viewport. Returns whether
    /// that changed.
    fn sync_pause_cards_after_render(&mut self, viewport_h: f32) -> bool {
        let view_top = self.transcript_scroll.scroll_y;
        let view_bottom = view_top + (viewport_h - 160.0).max(120.0);
        let outside = |(top, bottom): (f32, f32)| bottom < view_top || top > view_bottom;
        let question = self.state.active_question().and_then(|req| {
            let bounds = *self.fold.ask_card_bounds.get(&req.call_node_id)?;
            outside(bounds).then(|| (req.call_node_id, req.question.question.clone()))
        });
        // The bar points at an approval only while none of the drawn approval cards is in view.
        let bounds = |call_id: i64| self.fold.approval_card_bounds.get(&call_id).copied();
        let drawn: Vec<(ApprovalId, (f32, f32))> = self
            .state
            .pending_approvals()
            .into_iter()
            .filter_map(|(call_id, _)| Some((self.state.visible_approval(call_id)?.clone(), bounds(call_id)?)))
            .chain(self.state.active_sandbox_denials().into_iter().filter_map(|call_node_id| {
                Some((ApprovalId { call_node_id, fingerprint: "sandbox".to_owned() }, bounds(call_node_id)?))
            }))
            .collect();
        let approval = drawn.iter().all(|&(_, bounds)| outside(bounds))
            .then(|| {
                drawn.iter()
                    .find(|(approval, _)| self.focused_approval.as_ref() == Some(approval))
                    .or(drawn.first())
            })
            .flatten()
            .and_then(|(approval, _)| self.state.hidden_approval(approval));
        let changed = self.state.question_out_of_view != question || self.state.approval_out_of_view != approval;
        self.needs_rerender |= changed;
        self.state.question_out_of_view = question;
        self.state.approval_out_of_view = approval;
        changed
    }

    /// Title of the open session or team, from the session list when it has the row.
    fn current_title(&self) -> (String, bool) {
        if let Some(team) = &self.team
            && !self.state.is_read_only_member()
        {
            let title = team
                .snapshot
                .name
                .as_deref()
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned)
                .or_else(|| team.snapshot.main.iter().find_map(|entry| match entry {
                    team::TeamMainEntry::Post(post) if post.from.is_none() => Some(post.body.chars().take(40).collect()),
                    _ => None,
                }))
                .or_else(|| self.team_create.as_ref().map(|pending| pending.brief.chars().take(40).collect()))
                .unwrap_or_else(|| "Team".to_owned());
            return (title, false);
        }
        let listed = self
            .state
            .session
            .as_ref()
            .and_then(|s| self.sessions.row(&s.uid))
            .filter(|row| row.meta_rev >= self.state.session_meta_rev.unwrap_or(0))
            .map(|row| row.title.as_str());
        session_display_title(&self.state, listed)
    }

    pub(crate) fn any_surface_anim_active(&self) -> bool {
        let mention_active = !self.reduced_motion
            && self
                .mention_flash
                .as_ref()
                .is_some_and(|(_, _, t)| self.now_ms.saturating_sub(*t) < 120);
        let deck_pulse_active = !self.reduced_motion
            && self
                .deck_pulse_started_ms
                .is_some_and(|t| self.now_ms.saturating_sub(t) < 400);
        self.presence.next_frame_needed()
            || self.pulse_progress.is_animating()
            || self.launchpad_deck_y.is_animating()
            || self.scroll_motion.is_some()
            || mention_active
            || deck_pulse_active
    }

    pub fn deck_border_pulse(&self) -> f32 {
        if self.reduced_motion {
            return 0.0;
        }
        let Some(started) = self.deck_pulse_started_ms else {
            return 0.0;
        };
        let elapsed = self.now_ms.saturating_sub(started);
        if elapsed < 160 {
            elapsed as f32 / 160.0
        } else if elapsed < 400 {
            1.0 - (elapsed - 160) as f32 / 240.0
        } else {
            0.0
        }
    }

    pub(crate) fn active_rail_uid(&self) -> Option<&str> {
        self.team.as_ref().map(|team| team.snapshot.lead.as_str())
            .or_else(|| self.state.session.as_ref().map(|session| session.uid.as_str()))
    }

    pub(crate) fn current_panes(&self) -> crate::workbench::PaneLayout {
        let vw = self.last_viewport.0.max(320.0);
        let global = self.global.route.is_some();
        let right_open = !global && self.right_stage.is_drawer();
        let plugin_panel = !global
            && matches!(self.right_stage, crate::inspector::RightStageMode::PluginPanel { .. });
        let want_rail_open = self.rail_open_override.unwrap_or_else(|| {
            global
                || !crate::rail::should_auto_collapse_rail(
                    &self.sessions,
                    self.team.is_some(),
                    self.active_rail_uid(),
                    vw,
                )
        });
        crate::workbench::resolve_panes(
            vw,
            want_rail_open,
            self.panels.drawer_left_open,
            right_open,
            plugin_panel,
            self.plugin_views.full_stage,
            self.inspector_maximized,
            self.inspector_w,
        )
    }

    fn rail_is_visible(&self) -> bool {
        self.current_panes().rail != crate::workbench::PanePlacement::Closed
    }

    fn has_live_spinner(&self) -> bool {
        use vf_harness_proto::tree::ExecStatus;

        #[cfg(feature = "visual-fixture")]
        let demo = self.demo.active;
        #[cfg(not(feature = "visual-fixture"))]
        let demo = false;
        if !demo && self.rail_is_visible() {
            let current = self.active_rail_uid();
            if (self.sessions.archived_open && self.sessions.archived_loading)
                || self.sessions.rows.iter().any(|row| {
                    Some(row.uid.as_str()) != current && row.status == crate::state::SessionStatus::Running
                })
            {
                return true;
            }
        }
        if let Some(team) = &self.team {
            return team.running_count() > 0;
        }
        if self.state.handoff_writing() {
            return true;
        }
        let Some(branch) = self.state.active_branch_id() else {
            return false;
        };
        let Some(run) = self.state.active_runs.get(branch) else {
            return false;
        };
        if !matches!(run.phase, RunPhase::Running | RunPhase::Parked) {
            return false;
        }
        if self.state.waiting_job().is_some() {
            return false;
        }
        let blocked = self.state.active_approval().is_some()
            || self.state.active_question().is_some()
            || self.state.plan_is_pending()
            || self.state.run_failures.get(branch).is_some_and(|(id, _)| *id == run.run_id);
        (run.phase == RunPhase::Running && !blocked)
            || self.state.execs.values().any(|exec| {
                exec.record.run_id == run.run_id
                    && matches!(exec.record.status, ExecStatus::Approved | ExecStatus::Intent)
                    && exec.pending_approval.is_none()
                    && !exec.is_error
                    && exec.policy_blocked.is_none()
            })
    }

    pub fn compute_next_timer_ms(&self) -> Option<u64> {
        let mut next = self.dialogs.next_timer_ms(self.now_ms, self.reduced_motion);
        let mut at = |d: u64| {
            next = Some(next.map_or(d, |c: u64| c.min(d)));
        };
        if (self.page_frame.busy || self.rail_is_visible() && self.global_task_running()) && !self.reduced_motion { at(16); }
        if let Some(due) = self.next_task_read() { at(due.saturating_sub(self.now_ms).max(1)); }
        if let Some((_, Some(until))) = &self.page_interaction.scroll_target && *until > self.now_ms {
            at(*until - self.now_ms);
        }
        if let Some(due) = self.page_interaction.picker.as_ref().and_then(|picker| picker.due) {
            at(due.saturating_sub(self.now_ms).max(1));
        }
        if let Some(due) = self.page_interaction.edit_due { at(due.saturating_sub(self.now_ms).max(1)); }
        if self.turn_detail_target().is_some() && self.turn_detail.loading() && !self.reduced_motion {
            at(50);
        }
        if !self.reduced_motion && self.tree_nav.writing.is_some()
            && self.tree_nav.open.as_ref().is_some_and(|panel| panel.label.is_some())
        {
            at(16);
        }
        if self.turn_detail_target().is_some()
            && let Some(until) = self.turn_detail.copied_at.map(|at| at.saturating_add(1_200))
            && until > self.now_ms { at(until - self.now_ms); }
        if self.team.is_none()
            && !self.state.is_read_only_member()
            && (self.state.running_jobs() > 0 || self.state.waiting_job().is_some())
        {
            at(1000 - self.job_wall_ms() % 1000);
        }
        if let Some(team) = &self.team {
            if let Some(timer) = team.next_timer(self.now_ms, self.reduced_motion) {
                at(timer);
            }
            if self.active_member_peek().is_some() && !self.peek_activity.changes {
                if let Some(d) = self.peek_activity.fold.next_timer_ms(self.now_ms) {
                    at(d);
                }
                if self.peek_activity.fold.is_animating(self.now_ms)
                    || self.peek_activity.fold.is_scrollbar_fading(self.now_ms)
                {
                    at(16);
                }
            }
            if self.reduced_motion && team.running_count() > 0 {
                at(1000 - self.job_wall_ms() % 1000);
            }
        }
        if let Some(refresh) = self.sessions.refresh_at {
            at(refresh.saturating_sub(self.now_ms).max(1));
        }
        if self.needs_model_poll()
            && !self.model_poll_in_flight
            && let Some(poll_at) = self.model_poll_at
        {
            at(poll_at.saturating_sub(self.now_ms).max(1));
        }
        if let Some(started) = self
            .workspace_editor
            .as_ref()
            .and_then(|editor| editor.submitting_since_ms)
        {
            let show_at = started.saturating_add(WORKSPACE_SPINNER_DELAY_MS);
            if self.now_ms < show_at {
                at(show_at.saturating_sub(self.now_ms).max(1));
            } else if !self.reduced_motion {
                at(16);
            }
        }
        if let Some((_, _, shown_at)) = self.state.reload_success {
            let exp = shown_at.saturating_add(3000);
            if self.now_ms < exp {
                at(exp.saturating_sub(self.now_ms));
            }
        }
        if let Some(act) = &self.state.toast_action
            && self.now_ms < act.expires_at_ms
        {
            at(act.expires_at_ms.saturating_sub(self.now_ms).max(1));
        }
        if let Some(due) = self.touch_scroll.as_ref().and_then(|touch| touch.hold_at) {
            at(due.saturating_sub(self.now_ms).max(1));
        }
        if let Some(d) = self.tooltip.next_timer_ms(self.now_ms, self.reduced_motion) {
            at(d);
        }
        for d in [
            self.message_search.next_timer_ms(self.now_ms),
            self.locate_next_timer_ms(),
            self.btw.next_timer_ms(self.now_ms),
            self.fold.next_timer_ms(self.now_ms),
        ]
        .into_iter()
        .flatten()
        {
            at(d);
        }
        if self.needs_rerender
            || self.selection_scroll_delta() != 0.0
            || self.interaction.is_animating()
            || self.deck_tray.is_animating(self.now_ms)
            || self.fold.approval_collapse.is_animating(self.now_ms)
            || self.fold.pause_collapse.is_animating(self.now_ms)
            || self.queue_tray.is_animating(self.now_ms)
            || self.fold.is_animating(self.now_ms)
            || self.processes.motion.is_animating(self.now_ms)
            || (!self.reduced_motion && self.fold.commands.values().any(|tail| tail.animating(self.now_ms)))
            || self.tray_attachments.borrow().is_animating(self.now_ms)
            || self.viewer.is_animating(self.now_ms)
            || self.handoff_tick.is_animating(self.now_ms)
            || (self.host_menu_open && self.host_menu_controls.is_animating(self.now_ms))
            || self.send_waits_for_upload()
            || self.streaming_reveal.is_animating()
            || self.any_surface_anim_active()
            || (!self.reduced_motion && self.btw.is_animating())
            || (!self.reduced_motion && self.has_live_spinner())
            || (!self.reduced_motion && self.review_running())
            || (!self.reduced_motion && crate::review_card::is_animating(&self.review_ui, self.now_ms))
            || (self.rail_is_visible() && self.sessions.groups_animating(self.now_ms))
            || (self.command_palette_open && self.message_search.indexing() && !self.reduced_motion)
        {
            at(16);
        }
        if let Some(d) = &self.rollback {
            let arm_at = d.opened_at_ms.saturating_add(crate::rollback::ARM_DELAY_MS);
            if self.now_ms < arm_at {
                at(if self.reduced_motion {
                    arm_at.saturating_sub(self.now_ms).min(100)
                } else {
                    arm_at.saturating_sub(self.now_ms).min(50)
                });
            }
            if let Some(h) = d.hint_until_ms
                && self.now_ms < h
            {
                at(h.saturating_sub(self.now_ms));
            }
            if d.is_applying() && !self.reduced_motion {
                at(50);
            }
        }
        if let Some(p) = &self.rollback_pending {
            let show_at = p.started_ms.saturating_add(300);
            if self.now_ms < show_at {
                at(show_at.saturating_sub(self.now_ms));
            }
        }
        if let Some(t) = &self.undo_toast
            && self.now_ms < t.until_ms
        {
            at(t.until_ms.saturating_sub(self.now_ms));
        }
        if let Some((_, seen_ms)) = self.plan_seen_at {
            let arm_at = seen_ms.saturating_add(500);
            if self.now_ms < arm_at {
                at(arm_at.saturating_sub(self.now_ms).max(1));
            }
        }
        if let Some((_, seen_ms)) = self.ask_seen_at {
            let arm_at = seen_ms.saturating_add(500);
            if self.now_ms < arm_at {
                at(arm_at.saturating_sub(self.now_ms).max(1));
            }
        }
        if let Some(d) = &self.apply_dialog {
            let arm_at = d.opened_at_ms.saturating_add(500);
            if self.now_ms < arm_at {
                at(arm_at.saturating_sub(self.now_ms).max(1));
            }
        }
        if let Some(d) = &self.irreversible_revert_dialog {
            let arm_at = d.opened_at_ms.saturating_add(500);
            if self.now_ms < arm_at {
                at(arm_at.saturating_sub(self.now_ms).max(1));
            }
            if let Some(h) = d.hint_until_ms
                && self.now_ms < h
            {
                at(h.saturating_sub(self.now_ms).max(1));
            }
        }
        if let Some(p) = &self.pending_diff_revert {
            let spin_at = p.started_ms.saturating_add(150);
            if self.now_ms < spin_at {
                at(spin_at.saturating_sub(self.now_ms).max(1));
            } else if !self.reduced_motion {
                at(50);
            }
        }
        next
    }

    fn can_start_selection_at(&self, x: f32, y: f32, hit: Option<&vf_gpui::input::HitRegion>) -> bool {
        hit.is_none_or(|region| matches!(region.action.as_str(), "turn:hover" | "team:post_hover" | "proc:output" | "thought:scroll" | "team:peek_thought_scroll" | "detail:well" | "detail:files" | "detail:diff" | "diff:scroll" | "inspector:bg"))
            && [self.selection_bounds, self.detail_selection_bounds].iter()
                .any(|b| b.w > 0.0 && b.h > 0.0 && b.contains(x, y))
    }

    fn over_stream_text(&self, x: f32, y: f32, hit: Option<&vf_gpui::input::HitRegion>) -> bool {
        self.can_start_selection_at(x, y, hit) && if self.detail_selection_bounds.contains(x, y) {
            self.detail_selection.contains(x, y)
        } else { self.selection.contains(x, y) }
    }

    fn selection_scroll_delta(&self) -> f32 {
        let Some((_, y)) = self.selection_pointer else { return 0.0 };
        if self.detail_selection.is_dragging() {
            let scroll = self.turn_detail.scroll;
            let speed = self.detail_selection.autoscroll_speed(y, self.detail_selection_bounds);
            return (scroll + speed).clamp(0.0, self.right_stage_metrics.max_scroll_y) - scroll;
        }
        let bounds = self.selection_bounds;
        if !self.selection.is_dragging() || bounds.h <= 0.0 || (y >= bounds.y && y <= bounds.y + bounds.h) {
            return 0.0;
        }
        let height: f32 = self.last_transcript_metrics.iter().map(|item| item.height).sum();
        let max_y = (height - self.last_transcript_viewport_h).max(0.0);
        let scroll_y = self.transcript_scroll.scroll_y;
        (scroll_y + self.selection.autoscroll_speed(y, bounds)).clamp(0.0, max_y) - scroll_y
    }

    /// Scrolls before layout, so dragging can extend to the newly visible text after layout.
    pub(crate) fn scroll_text_selection(&mut self) -> bool {
        let delta = self.selection_scroll_delta();
        if delta == 0.0 {
            return false;
        }
        if self.detail_selection.is_dragging() {
            self.turn_detail.scroll += delta;
        } else {
            self.transcript_scroll.scroll_by(delta, &self.last_transcript_metrics, self.last_transcript_viewport_h);
        }
        true
    }

    pub(crate) fn extend_text_selection(&mut self) {
        if let Some((x, y)) = self.selection_pointer {
            let measurer = crate::browser_measure::LiveMeasurer::new(&self.measurer);
            if self.detail_selection.is_dragging() {
                self.detail_selection.drag(x, y, &measurer, Some(self.detail_selection_bounds));
            } else {
                self.selection.drag(x, y, &measurer, Some(self.selection_bounds));
            }
        }
    }

    pub(crate) fn clear_text_selection(&mut self) {
        self.selection.clear();
        self.detail_selection.clear();
        self.selection_pointer = None;
    }

    /// Processes a user interaction event and returns outbound intents for transport.
    pub(crate) fn control_motion(&self) -> BTreeMap<String, vf_gpui::input::ControlMotion> {
        let mut motion = self.interaction.snapshot();
        if let Some(id) = self.touch_scroll.as_ref().and_then(|touch| touch.pressed.as_ref()) {
            motion.insert(id.clone(), vf_gpui::input::ControlMotion { hover: 0.0, press: 1.0 });
        }
        motion
    }

    pub(crate) fn register_scroll(
        &mut self, id: &str, rect: Rect, axes: ScrollAxes, offset: f32, max: f32, modal: bool,
    ) {
        self.scroll_router_regions.push(scroll_region(id, rect, axes, offset, max, modal));
    }

    pub(crate) fn register_plugin_overlay_scrolls(&mut self) {
        let (Some(picker), Some(popup)) = (&self.page_interaction.picker, self.page_frame.picker_popup) else { return; };
        let (scroll, group_scroll) = (picker.scroll, picker.group_scroll);
        self.register_scroll("plugin_picker_barrier", popup, ScrollAxes::Vertical, 0.0, 0.0, true);
        if let Some((rect, max)) = self.page_frame.picker_scroll {
            self.register_scroll("plugin_picker", rect, ScrollAxes::Vertical, scroll.min(max), max, false);
        }
        if let Some((rect, max)) = self.page_frame.picker_group_scroll {
            self.register_scroll("plugin_picker_group", rect, ScrollAxes::Vertical, group_scroll.min(max), max, false);
        }
    }

    pub(crate) fn register_plugin_layout_scrolls(&mut self) {
        for (id, rect, offset, max) in &self.page_frame.strips {
            self.scroll_router_regions.push(scroll_region(&format!("plugin_strip/{id}"),
                *rect, ScrollAxes::Horizontal, *offset, *max, false));
        }
        if let Some((rect, max)) = self.page_frame.drawer_scroll {
            self.page_interaction.drawer_offset = self.page_interaction.drawer_offset.min(max);
            self.register_scroll("plugin_drawer", rect, ScrollAxes::Vertical, self.page_interaction.drawer_offset, max, self.page_frame.inspector_resize.is_none());
        }
        if let Some((rect, max, horizontal)) = self.page_frame.category_scroll {
            self.page_interaction.category_offset = self.page_interaction.category_offset.min(max);
            let axes = if horizontal { ScrollAxes::Horizontal } else { ScrollAxes::Vertical };
            self.register_scroll("plugin_categories", rect, axes, self.page_interaction.category_offset, max, false);
        }
    }

    pub(crate) fn sync_mention_menu_scroll(&mut self, key: Option<(bool, String, usize)>) -> bool {
        let same_query = match (&self.mention_menu_key, &key) {
            (Some((old_at, old_query, _)), Some((at, query, _))) => old_at == at && old_query == query,
            _ => false,
        };
        if !same_query {
            self.mention_menu_scroll = 0.0;
        }
        let reveal = self.mention_menu_key != key;
        if reveal && self.scroll_motion.as_ref().is_some_and(|motion| motion.id.as_str() == "mention_menu") {
            self.scroll_motion = None;
        }
        self.mention_menu_key = key;
        reveal
    }

    pub(crate) fn register_right_scroll(&mut self, rect: Rect, modal: bool) {
        let offset = if self.turn_detail_target().is_some() {
            self.turn_detail.scroll
        } else if self.active_member_peek().is_some() && !self.peek_activity.changes {
            self.peek_activity.scroll.scroll_y
        } else {
            self.diff_scroll_y
        };
        self.register_scroll("right_stage", rect, ScrollAxes::Vertical, offset, self.right_stage_metrics.max_scroll_y, modal);
    }

    pub(crate) fn register_nested_scroll(&mut self, frame: &SceneFrame) {
        let rect_of = |id: &str| frame.hit_regions.iter().rev().find(|h| h.id == id).map(|h| h.rect).unwrap_or_default();
        let position = self.scroll_router_regions.iter().position(|r| r.id.as_str() == "timeline");
        if let Some(position) = position {
            let mut content = Vec::new();
            if let (Some(rect), Some(card)) = (self.btw.rect, &self.btw.card) {
                content.push(scroll_region("btw", rect, ScrollAxes::Vertical, card.scroll_y, self.btw.max_scroll, false));
            }
            if let Some(rect) = self.queue_tray.rect.filter(|_| self.queue_tray.expanded) {
                // The queue owns its bounds. Its native scroll step clamps at the last visible row.
                let draft = self.active_rail_uid().map(|uid| self.composer.draft_for(uid, self.state.active_branch_id().unwrap_or("main")));
                let count = draft.map_or(0.0, |draft| crate::tray_queue::rows_for(&draft).len() as f32);
                let max = (count - if frame.width < crate::tokens::NARROW_BREAKPOINT { crate::tray_queue::OPEN_ROWS_NARROW as f32 } else { crate::tray_queue::OPEN_ROWS as f32 }).max(0.0) * crate::tray_queue::ROW_H;
                content.push(scroll_region("queue", rect, ScrollAxes::Vertical, self.queue_tray.scroll_y, max, false));
            }
            for hit in &frame.hit_regions {
                if hit.action == "proc:output"
                    && let Some(tail) = hit.payload.parse().ok().and_then(|node| self.fold.commands.get(&node))
                {
                    let (offset, max) = tail.scroll_bounds();
                    content.push(scroll_region(&hit.id, hit.rect, ScrollAxes::Vertical, offset, max, false)
                        .with_chain_parent(ScrollId::new("timeline")));
                } else if !self.modality.coarse_pointer
                    && hit.action == "thought:scroll"
                    && let Some((offset, max)) = hit.payload.parse().ok().and_then(|node| self.fold.thought_scroll_bounds(node))
                {
                    content.push(scroll_region(&hit.id, hit.rect, ScrollAxes::Vertical, offset, max, false)
                        .with_chain_parent(ScrollId::new("timeline")));
                }
            }
            self.scroll_router_regions.splice(position + 1..position + 1, content);
        }
        let attachments = self.tray_attachments.borrow();
        let rect = rect_of("tray:attachments");
        if rect.w > 0.0 {
            let index = self.scroll_router_regions.iter().position(|r| r.modal).unwrap_or(self.scroll_router_regions.len());
            self.scroll_router_regions.insert(index, scroll_region("attachments", rect, ScrollAxes::Horizontal,
                attachments.scroll_x, attachments.max_scroll, false));
        }
        drop(attachments);
        if let Some(parent_idx) = self.scroll_router_regions.iter().position(|r| r.id.as_str() == "right_stage") {
            let detail = self.turn_detail_target().is_some();
            let mut children = frame.hit_regions.iter().filter_map(|hit| {
                let file = hit.id.strip_prefix("diff:scroll:")?;
                let max = *self.right_stage_metrics.diff_max_scroll_x.get(file)?;
                let offsets = if detail { &self.turn_detail.scroll_x } else { &self.diff_scroll_x };
                Some(scroll_region(&format!("diff_code:{file}"), hit.rect, ScrollAxes::Horizontal,
                    offsets.get(file).copied().unwrap_or_default(), max, false)
                    .with_chain_parent(ScrollId::new("right_stage")))
            }).collect::<Vec<_>>();
            if !self.modality.coarse_pointer {
                for hit in &frame.hit_regions {
                    if hit.action == "team:peek_thought_scroll"
                        && let Some((offset, max)) = hit.payload.parse().ok().and_then(|node| self.peek_activity.fold.thought_scroll_bounds(node))
                    {
                        children.push(scroll_region(&hit.id, hit.rect, ScrollAxes::Vertical, offset, max, false)
                            .with_chain_parent(ScrollId::new("right_stage")));
                    }
                }
            }
            if matches!(self.right_stage, crate::inspector::RightStageMode::Team)
                && self.right_stage_metrics.team_roster_rect.h > 0.0
            {
                children.push(scroll_region(
                    "team_roster",
                    self.right_stage_metrics.team_roster_rect,
                    ScrollAxes::Vertical,
                    self.team_roster_scroll_y,
                    self.right_stage_metrics.team_roster_max_scroll_y,
                    false,
                ));
            }
            self.scroll_router_regions.splice(parent_idx + 1..parent_idx + 1, children);
        }
        if let Some(d) = &self.rollback {
            let (y, max, diff, diff_max) = (d.scroll_y, d.max_scroll_y, d.diff_scroll, d.diff_max_scroll);
            self.register_scroll("rollback", rect_of("rollback:scroll"), ScrollAxes::Vertical, y, max, true);
            self.register_scroll("rollback_diff", rect_of("rollback:diff_area"), ScrollAxes::Vertical, diff, diff_max, false);
        } else if self.has_blocking_dialog() || self.viewer.is_open() {
            let (y, max) = self.dialogs.active.as_ref().map_or((0.0, 0.0), |d| (d.scroll_y, d.max_scroll_y));
            self.register_scroll("dialog", rect_of("dialog:scroll"), ScrollAxes::Vertical, y, max, true);
        }
        if self.host_menu_open && let Some(index) = self.scroll_router_regions.iter().position(|r| r.id.as_str() == "host_menu") {
            let host = self.scroll_router_regions.remove(index);
            self.scroll_router_regions.push(host);
        }
    }

    fn wheel_scroll(&mut self, wheel: WheelInput) {
        let mut wheel = wheel;
        if self.scroll_router_regions.iter().rev().find(|region| region.rect.contains(wheel.x, wheel.y))
            .is_some_and(|region| !region.modal && (matches!(region.id.as_str(), "attachments" | "bento")
                || region.id.as_str().starts_with("plugin_strip/") || region.id.as_str() == "plugin_categories" && region.axes == ScrollAxes::Horizontal))
            && wheel.delta_y.abs() > wheel.delta_x.abs()
        {
            (wheel.delta_x, wheel.delta_y) = (wheel.delta_y, 0.0);
        }
        let direct = wheel.delta_mode == 0 || self.reduced_motion;
        // Reserve the pending wheel distance so multiple events can share one target.
        let mut regions = self.scroll_router_regions.clone();
        if !direct && let Some(motion) = &self.scroll_motion
            && let Some(target) = motion.wheel_target
            && let Some(r) = regions.iter_mut().find(|r| r.id == motion.id)
        {
            if motion.horizontal { r.offset_x = target as f32; } else { r.offset_y = target as f32; }
        }
        let Some(delta) = self.scroll_router.route(&regions, wheel) else { return };
        if direct {
            self.scroll_motion = None;
            self.apply_scroll(&delta.id, delta.dx, delta.dy);
        } else {
            self.animate_wheel(delta);
        }
    }

    fn animate_wheel(&mut self, delta: ScrollDelta) {
        let horizontal = delta.dx != 0.0;
        let step = f64::from(if horizontal { delta.dx } else { delta.dy });
        if step == 0.0 { return; }
        let Some(region) = self.scroll_router_regions.iter().find(|r| r.id == delta.id) else { return };
        let offset = f64::from(if horizontal { region.offset_x } else { region.offset_y });
        let now = self.now_ms as f64;
        let mut motion = self.scroll_motion.take()
            .filter(|m| m.id == delta.id && m.horizontal == horizontal && m.wheel_target.is_some())
            .unwrap_or_else(|| ScrollMotion {
                id: delta.id, horizontal, spring: SpringValue::new(offset, SpringSpec::WHEEL, now),
                wheel_target: None,
            });
        let target = motion.wheel_target.unwrap_or(offset) + step;
        motion.spring.retarget(target, SpringSpec::WHEEL, now, MotionCause::Interactive, false);
        let snapped = self.snap_scroll_pixel(motion.spring.position());
        self.apply_axis_scroll(&motion.id, horizontal, (snapped - offset) as f32);
        motion.wheel_target = Some(target);
        self.scroll_motion = Some(motion);
    }

    pub(crate) fn advance_scroll(&mut self) {
        let Some(mut motion) = self.scroll_motion.take() else { return };
        let mut visible = self.scroll_router_regions.iter().rev();
        let region = visible.find(|r| r.id == motion.id || r.modal);
        let Some(region) = region.filter(|r| r.id == motion.id) else { return };
        let (offset, max) = if motion.horizontal { (region.offset_x, region.max_x) } else { (region.offset_y, region.max_y) };
        let offset = f64::from(offset);
        let active = motion.spring.advance(self.now_ms as f64);
        let next = motion.spring.position();
        let bounded = next.clamp(0.0, f64::from(max));
        let snapped = self.snap_scroll_pixel(bounded).clamp(0.0, f64::from(max));
        self.apply_axis_scroll(&motion.id, motion.horizontal, (snapped - offset) as f32);
        if active && bounded == next {
            self.scroll_motion = Some(motion);
        }
    }

    fn snap_scroll_pixel(&self, position: f64) -> f64 {
        let dpr = f64::from(self.last_viewport.2.max(1.0));
        (position * dpr).round() / dpr
    }

    fn apply_axis_scroll(&mut self, id: &ScrollId, horizontal: bool, step: f32) {
        let (dx, dy) = if horizontal { (step, 0.0) } else { (0.0, step) };
        self.apply_scroll(id, dx, dy);
    }

    fn apply_scroll(&mut self, id: &ScrollId, dx: f32, dy: f32) {
        let Some(r) = self.scroll_router_regions.iter_mut().find(|r| &r.id == id) else { return };
        r.offset_x = (r.offset_x + dx).clamp(0.0, r.max_x);
        r.offset_y = (r.offset_y + dy).clamp(0.0, r.max_y);
        let (x, y, max_y) = (r.offset_x, r.offset_y, r.max_y);
        match id.as_str() {
            "timeline" => {
                self.transcript_scroll.scroll_by(dy, &self.last_transcript_metrics, self.last_transcript_viewport_h);
                if dy < 0.0 { self.transcript_scroll.follow_tail = false; }
                if dy > 0.0 && max_y - y <= 1.0 { self.transcript_scroll.follow_tail = true; }
            }
            "rail" => self.sessions.scroll_by(dy),
            "global_stage" => self.global.scroll = y,
            "global_rail" => self.global.more_scroll = y,
            "right_stage" if self.turn_detail_target().is_some() => self.turn_detail.scroll = y,
            "right_stage" if self.active_member_peek().is_some()
                && !self.peek_activity.changes =>
            {
                self.peek_activity.scroll.scroll_y = y;
                self.peek_activity.scroll.follow_tail = y + 1.0 >= max_y;
            }
            "team_roster" => {
                self.team_roster_scroll_y = y;
                self.close_team_context_popover();
            }
            "right_stage" => self.diff_scroll_y = y,
            "plugin_choice" => self.page_interaction.menu_scroll = y,
            "plugin_picker" => if let Some(picker) = &mut self.page_interaction.picker { picker.scroll = y; },
            "plugin_picker_group" => if let Some(picker) = &mut self.page_interaction.picker { picker.group_scroll = y; },
            "plugin_sidebar" => self.page_interaction.sidebar_scroll = y,
            "plugin_drawer" => self.page_interaction.drawer_offset = y,
            "plugin_categories" => self.page_interaction.category_offset = x + y,
            name if name.starts_with("plugin_strip/") => {
                self.page_interaction.strip_offsets.insert(name["plugin_strip/".len()..].to_owned(), x);
            }
            "plugin_tabs" => self.plugin_views.overflow_scroll = y,
            "palette" => self.palette_scroll = y,
            "mention_menu" => self.mention_menu_scroll = y,
            "tree_nav" => if let Some(panel) = &mut self.tree_nav.open { panel.scroll = y; },
            "host_menu" => self.popover_scroll_y = y,
            "model_menu" => self.model_menu_scroll = y,
            "team_model_menu" => self.team_model_menu_scroll = y,
            "processes" => self.processes.scroll_y = y,
            "rollback" => if let Some(d) = &mut self.rollback { d.scroll_y = y; },
            "rollback_diff" => if let Some(d) = &mut self.rollback { d.diff_scroll = y; },
            "dialog" => if let Some(d) = &mut self.dialogs.active { d.scroll_y = y; },
            "attachments" => self.tray_attachments.borrow_mut().scroll_by(dx),
            "queue" => self.queue_tray.scroll_by(dy),
            "btw" => self.btw.scroll_by(dy),
            id => {
                if let Some(file) = id.strip_prefix("diff_code:") {
                    let offsets = if self.turn_detail_target().is_some() { &mut self.turn_detail.scroll_x } else { &mut self.diff_scroll_x };
                    offsets.insert(file.to_owned(), x);
                } else if let Some(node) = id.strip_prefix("proc:output:").and_then(|s| s.parse().ok())
                    && let Some(tail) = self.fold.commands.get_mut(&node)
                {
                    tail.scroll(dy);
                } else if let Some(node) = id.strip_prefix("thought:scroll:").and_then(|s| s.parse().ok()) {
                    self.fold.scroll_thought(node, dy, self.now_ms);
                } else if let Some(node) = id.strip_prefix("team:peek_thought_scroll:").and_then(|s| s.parse().ok()) {
                    self.peek_activity.fold.scroll_thought(node, dy, self.now_ms);
                }
            }
        }
        self.needs_rerender |= dx != 0.0 || dy != 0.0;
    }

    fn plugin_page_accepts_keys(&self) -> bool {
        (matches!(self.global.route, Some(crate::global_stage::GlobalRoute::Page { .. }))
            || self.global.route.is_none() && matches!(self.right_stage, crate::inspector::RightStageMode::PluginPanel { .. }))
            && !self.has_drawer_blocking_overlay() && !self.state.has_pending_approval()
    }

    fn move_page_focus(&mut self, reverse: bool) -> Option<String> {
        let mut fields: Vec<_> = self.page_frame.actions.iter().filter(|action| action.input.is_some())
            .map(|action| action.id.as_str()).collect();
        let frame = self.last_frame.as_ref();
        if let Some(frame) = frame {
            let menu = self.page_interaction.menu.as_deref();
            fields.extend(frame.hit_regions.iter().filter(|hit| matches!(hit.action.as_str(), "view:menu" | "view:picker")
                || hit.id.starts_with("view:tip:")
                || matches!(hit.action.as_str(), "view:button" | "view:fold") && frame.tooltips.contains_key(&hit.id)
                || hit.action == "view:button" && menu.is_some_and(|id|
                    hit.payload.strip_prefix(id).is_some_and(|tail| tail.starts_with('/')))
                || hit.action == "view:button" && frame.hit_regions.iter().any(|tail| tail.action == "view:menu"
                    && tail.payload.strip_suffix("/menu") == Some(hit.payload.as_str()))).map(|hit| {
                    hit.id.strip_prefix("view:tip:").unwrap_or(&hit.payload)
                }));
        }
        let current = self.page_interaction.focus.as_deref().and_then(|id| fields.iter().position(|field| *field == id));
        let index = match (current, reverse) {
            (Some(i), false) => Some(i + 1),
            (Some(i), true) => i.checked_sub(1),
            (None, true) => fields.len().checked_sub(1),
            (None, false) => Some(0),
        };
        let focus = index.and_then(|i| fields.get(i)).map(|id| (*id).to_owned());
        let tip = focus.as_ref().and_then(|id| {
            let frame = frame?;
            let hit = frame.hit_regions.iter().rev().find(|hit|
                (hit.payload == *id || hit.id.strip_prefix("view:tip:") == Some(id)) && frame.tooltips.contains_key(&hit.id))?;
            let tip = frame.tooltips.get(&hit.id)?;
            Some((hit.id.as_str(), crate::tooltip::TooltipTarget {
                rect: hit.rect, label: tip.label.clone(), keycap: tip.keycap.clone(),
            }))
        });
        let (tip_id, tip) = tip.map_or((None, None), |(id, tip)| (Some(id), Some(tip)));
        self.tooltip.on_focus_visible(tip_id, tip, true, false, self.now_ms);
        self.needs_rerender |= self.page_interaction.focus != focus;
        self.page_interaction.focus = focus.clone();
        focus
    }

    fn start_page_slide(&mut self, x: f32, y: f32, intents: &mut Vec<ClientIntent>) -> bool {
        if self.has_modal_overlay() { return false; }
        let hit = self.last_frame.as_ref().and_then(|frame| hit_test(&frame.hit_regions, x, y));
        if hit.is_some_and(|hit| hit.action == "view:resize_inspector")
            && let Some((width, min, max)) = self.page_frame.inspector_resize {
            self.page_interaction.inspector_drag = Some((x, width, min, max));
            return true;
        }
        let action = hit.filter(|hit| hit.action == "view:slide")
            .and_then(|hit| self.page_action(&hit.payload));
        let Some(action) = action else { return false };
        let Some(value) = action.input.as_ref().and_then(|input| input.at(x)) else { return false };
        self.commit_page_edit(false, intents);
        self.page_interaction.close_menu();
        self.page_interaction.focus = Some(action.id.clone());
        self.page_interaction.drag = Some((action, value));
        self.needs_rerender = true;
        true
    }

    fn move_page_slide(&mut self, x: f32) -> bool {
        if let Some((start, width, min, max)) = self.page_interaction.inspector_drag {
            self.page_interaction.inspector_width = Some((width + start - x).clamp(min, max));
            self.pointer_changed = true;
            return true;
        }
        let Some((action, value)) = &mut self.page_interaction.drag else { return false };
        if let Some(next) = action.input.as_ref().and_then(|input| input.at(x)) {
            self.pointer_changed = next != *value;
            *value = next;
        }
        true
    }

    fn release_page_slide(&mut self, x: f32, cancelled: bool, intents: &mut Vec<ClientIntent>) -> bool {
        if self.page_interaction.inspector_drag.is_some() {
            if !cancelled { self.move_page_slide(x); }
            self.page_interaction.inspector_drag = None;
            self.needs_rerender = true;
            return true;
        }
        let Some((mut action, value)) = self.page_interaction.drag.take() else { return false };
        self.page_interaction.focus = None;
        if !cancelled && !self.has_modal_overlay() {
            action.value = json!(action.input.as_ref().and_then(|input| input.at(x)).unwrap_or(value));
            self.activate_view_action(action, intents);
        }
        self.needs_rerender = true;
        true
    }

    fn pointer_hit(&self, x: f32, y: f32, touch: bool) -> Option<&vf_gpui::input::HitRegion> {
        let hits = &self.last_frame.as_ref()?.hit_regions;
        if !touch {
            return hit_test(hits, x, y);
        }
        hit_test_touch(hits, x, y)
    }

    fn touch_start(&mut self, x: f32, y: f32, clicks: u8) {
        self.scroll_motion = None;
        self.interaction.clear_pointer(self.now_ms);
        self.tooltip.dismiss(self.now_ms);
        self.hovered_hit_id = None;
        self.hovered_turn = None;
        self.sessions.set_hovering(false);
        self.sessions.hovered_row = None;
        let hit = self.pointer_hit(x, y, true);
        self.touch_scroll = Some(TouchScroll {
            origin: (x, y), last: (x, y), clicks,
            pressed: hit.map(|h| h.id.clone()),
            axis: None, region: None,
            samples: [(self.now_ms, x, y)].into(),
            hold_at: Some(self.now_ms + 500),
            held: false,
        });
    }

    fn touch_region(&self, origin: (f32, f32), horizontal: bool, step: f32) -> Option<ScrollId> {
        let (delta_x, delta_y) = if horizontal { (step, 0.0) } else { (0.0, step) };
        ScrollRouter::touch_target(&self.scroll_router_regions, origin, delta_x, delta_y)
    }

    fn touch_move(&mut self, x: f32, y: f32) {
        let Some(mut touch) = self.touch_scroll.take() else { return };
        if touch.axis.is_none() {
            let dx = touch.origin.0 - x;
            let dy = touch.origin.1 - y;
            if dx.abs().max(dy.abs()) > 8.0 {
                let preferred = dx.abs() > dy.abs();
                let first = self.touch_region(touch.origin, preferred, if preferred { dx } else { dy });
                let (horizontal, region) = if first.is_some() {
                    (preferred, first)
                } else {
                    (!preferred, self.touch_region(touch.origin, !preferred, if preferred { dy } else { dx }))
                };
                touch.axis = Some(horizontal);
                self.context_menu = None;
                touch.region = region;
                touch.hold_at = None;
                touch.pressed = None;
            }
        }
        if let Some(horizontal) = touch.axis {
            let coord = if horizontal { x } else { y };
            let prev = if horizontal { touch.last.0 } else { touch.last.1 };
            let step = prev - coord;
            if let Some(id) = &touch.region {
                self.apply_axis_scroll(id, horizontal, step);
            }
            self.pointer_changed = true;
        }
        touch.samples.push_back((self.now_ms, x, y));
        while touch.samples.front().is_some_and(|(ms, _, _)| self.now_ms.saturating_sub(*ms) > 100) {
            touch.samples.pop_front();
        }
        touch.last = (x, y);
        self.touch_scroll = Some(touch);
    }

    fn touch_end(&mut self, x: f32, y: f32, cancelled: bool) -> Option<UiEvent> {
        let touch = self.touch_scroll.take()?;
        if cancelled || touch.held { return None; }
        if let Some(horizontal) = touch.axis {
            let Some(id) = touch.region else { return None };
            let (start, from_x, from_y) = *touch.samples.iter().find(|(ms, _, _)| self.now_ms.saturating_sub(*ms) <= 100)?;
            let from = if horizontal { from_x } else { from_y };
            let end = if horizontal { x } else { y };
            let elapsed = self.now_ms.saturating_sub(start).max(1) as f64 / 1000.0;
            let velocity = f64::from(from - end) / elapsed;
            let r = self.scroll_router_regions.iter().find(|r| r.id == id)?;
            let (offset, max) = if horizontal { (r.offset_x, r.max_x) } else { (r.offset_y, r.max_y) };
            let can_fling = if velocity < 0.0 { offset > 0.0 } else { offset < max };
            let offset = f64::from(offset);
            let mut spring = SpringValue::new(offset, SpringSpec::FLING, self.now_ms as f64);
            if can_fling && velocity.abs() >= 50.0 {
                spring.fling(offset, velocity, SpringSpec::FLING, self.now_ms as f64, self.reduced_motion);
                if spring.velocity() != 0.0 {
                    self.scroll_motion = Some(ScrollMotion { id, horizontal, spring, wheel_target: None });
                }
            }
            return None;
        }
        let hit = self.pointer_hit(x, y, true);
        (touch.pressed.as_deref() == hit.map(|h| h.id.as_str())).then_some(UiEvent::PointerDown {
            x, y, clicks: touch.clicks, shift: false, mod_primary: false, button: 0, touch: true,
        })
    }

    pub fn dispatch_ui_event(&mut self, event: UiEvent) -> Vec<ClientIntent> {
        if !matches!(event, UiEvent::Tick { .. } | UiEvent::PointerMove { .. } | UiEvent::PointerUp { .. }) {
            self.note_motion_event();
        }
        let mut intents = Vec::new();
        let session_uid = self
            .state
            .session
            .as_ref()
            .map(|s| s.uid.clone())
            .unwrap_or_default();
        let branch_id = self.state.active_branch_id().unwrap_or("main").to_owned();

        self.pointer_changed = false;
        if self.viewer_pointer(&event) || self.stage_pointer(&event) {
            self.pointer_changed = true;
            self.needs_rerender = true;
            return intents;
        }
        match event {
            UiEvent::GlobalRoute { route } => self.set_global_route(route),
            UiEvent::GlobalSettings { payload } => self.apply_global_settings(&payload),
            UiEvent::PluginReply { kind, plugin_id, request, status, payload } => {
                self.plugin_reply(kind, plugin_id, request, status, serde_json::from_str(&payload).unwrap_or_default(), &mut intents);
            }
            UiEvent::PointerMove { x, y } => {
                if self.move_page_slide(x) { return intents; }
                let dragging = self.selection.is_dragging() || self.detail_selection.is_dragging();
                if dragging && self.selection_pointer != Some((x, y)) {
                    self.selection_pointer = Some((x, y));
                    self.extend_text_selection();
                    self.pointer_changed = true;
                }
                let hit = self
                    .last_frame
                    .as_ref()
                    .and_then(|frame| hit_test(&frame.hit_regions, x, y));
                let cursor = if self.over_stream_text(x, y, hit) {
                    CursorKind::Text
                } else {
                    hit.map_or(CursorKind::Default, |r| r.cursor)
                };
                self.pointer_changed |= cursor != self.current_cursor
                    || hit.map(|r| r.id.as_str()) != self.hovered_hit_id.as_deref();
                self.hovered_hit_id = hit.map(|r| r.id.clone());
                let tooltip_target = hit.and_then(|r| {
                    let spec = self.last_frame.as_ref()?.tooltips.get(&r.id)?;
                    Some(crate::tooltip::TooltipTarget {
                        rect: r.rect,
                        label: spec.label.clone(),
                        keycap: spec.keycap.clone(),
                    })
                });
                self.tooltip.on_hover_change(
                    self.hovered_hit_id.as_deref(),
                    tooltip_target,
                    self.now_ms,
                );
                let hovered_turn = self.last_frame.as_ref().and_then(|frame| {
                    frame
                        .hit_regions
                        .iter()
                        .rev()
                        .find(|r| r.action == "turn:hover" && r.rect.contains(x, y))
                        .and_then(|r| r.payload.parse().ok())
                });
                self.pointer_changed |= self.hovered_turn != hovered_turn;
                self.hovered_turn = hovered_turn;
                if let Some((start_x, start_w)) = self.inspector_drag {
                    let max_w = (self.last_viewport.0 - crate::workbench::STAGE_MIN_W)
                        .clamp(crate::tokens::INSPECTOR_MIN_W, crate::tokens::INSPECTOR_MAX_W);
                    let width = (start_w + start_x - x)
                        .clamp(crate::tokens::INSPECTOR_MIN_W, max_w);
                    self.pointer_changed |= self.inspector_w != width || self.inspector_maximized;
                    self.inspector_w = width;
                    self.inspector_maximized = false;
                }
                let hovered_hit = hit
                    .filter(|r| self.modality.can_hover && r.cursor == CursorKind::Pointer)
                    .map(|r| r.id.clone());
                self.pointer_changed |= self.interaction.set_hovered(hovered_hit, self.now_ms);
                let over_row = hit.and_then(|r| {
                    r.id.strip_prefix("sessions:row:")
                        .or_else(|| r.id.strip_prefix("sessions:more:"))
                        .map(ToOwned::to_owned)
                });
                let over_list = self.sessions.list_rect.contains(x, y);
                let over_row = over_row.filter(|_| over_list);
                self.pointer_changed |= self.sessions.hovering != over_list
                    || self.sessions.hovered_row != over_row;
                self.sessions.set_hovering(over_list);
                self.sessions.hovered_row = over_row;
                self.current_cursor = cursor;
                if let Some(frame) = &mut self.last_frame {
                    frame.cursor = cursor;
                }
            }
            UiEvent::PointerDown {
                x,
                y,
                clicks,
                shift,
                mod_primary,
                button,
                touch,
            } => {
                self.tooltip.dismiss(self.now_ms);
                if touch || !self.modality.can_hover {
                    self.interaction.clear_pointer(self.now_ms);
                    self.hovered_hit_id = None;
                    self.hovered_turn = None;
                    self.sessions.set_hovering(false);
                    self.sessions.hovered_row = None;
                }
                self.last_shift_down = shift;
                self.last_mod_down = mod_primary;
                // Only the primary button presses. A right click acts through `ContextMenu`, so
                // it neither clears the selection nor runs the action under it.
                if button != 0 {
                    return intents;
                }
                let hit = self.pointer_hit(x, y, touch || !self.modality.can_hover).cloned();
                if !touch && self.start_page_slide(x, y, &mut intents) { return intents; }
                if self.page_interaction.menu.is_some()
                    && hit.as_ref().is_none_or(|region| !matches!(region.action.as_str(), "view:menu" | "view:menu_body" | "view:menu_search" | "view:button" | "view:edit"))
                {
                    self.page_interaction.close_menu();
                    self.needs_rerender = true;
                }
                if hit.as_ref().is_some_and(|region| region.action.is_empty()) {
                    let owner = self.last_frame.as_ref().and_then(|f| f.hit_regions.iter().rev()
                        .find(|r| !r.action.is_empty() && r.rect.contains(x, y)))
                        .map(|r| r.action.clone());
                    if let Some(action) = owner {
                        self.close_transient_menus(&action);
                        self.dismiss_host_menu_for_action(&action);
                    } else if !self.dialogs.is_open() {
                        self.close_transient_overlays();
                    }
                    return intents;
                }
                if button == 0 && !touch && self.can_start_selection_at(x, y, hit.as_ref()) {
                    let measurer = crate::browser_measure::LiveMeasurer::new(&self.measurer);
                    let selection = if self.detail_selection_bounds.contains(x, y) {
                        self.selection.clear();
                        &mut self.detail_selection
                    } else {
                        self.detail_selection.clear();
                        &mut self.selection
                    };
                    let pressed = selection.press(x, y, clicks.max(1).into(), shift, &measurer);
                    if let Some(turn) = hit.as_ref().filter(|r| r.action == "turn:hover").and_then(|r| r.payload.parse().ok()) {
                        self.set_focused_node(Some(turn));
                    }
                    self.selection_pointer = pressed.then_some((x, y));
                    self.close_transient_overlays();
                } else if let Some(region) = hit {
                    if !matches!(region.action.as_str(), "ctx:item" | "ctx:noop") {
                        self.clear_text_selection();
                    }
                    if region.cursor == CursorKind::Pointer && !touch && self.modality.can_hover
                        && !matches!(region.action.as_str(), "ring0:toggle_host_menu" | "composer:usage_menu")
                    {
                        self.interaction
                            .set_pressed(Some(region.id.clone()), self.now_ms);
                    }
                    self.close_transient_menus(&region.action);
                    if !self.dismiss_host_menu_for_action(&region.action) {
                        self.handle_hit_action(&region.action, &region.payload, &mut intents);
                        if region.action == "nav:row" && clicks == 2 { self.tree_key("Enter", false, false, &mut intents); }
                    }
                } else {
                    self.clear_text_selection();
                    if !self.dialogs.is_open() {
                        self.close_transient_overlays();
                    }
                }
            }
            UiEvent::PointerUp { x, .. } => {
                self.release_page_slide(x, false, &mut intents);
                self.selection.release();
                self.detail_selection.release();
                self.selection_pointer = None;
                self.inspector_drag = None;
                self.interaction.set_pressed(None, self.now_ms);
            }
            // Without a move inside the window the list would stay frozen.
            UiEvent::PointerLeave => {
                self.tooltip.on_hover_change(None, None, self.now_ms);
                self.sessions.set_hovering(false);
                self.hovered_turn = None;
                self.hovered_hit_id = None;
                self.sessions.hovered_row = None;
                self.current_cursor = CursorKind::Default;
                self.interaction.clear_pointer(self.now_ms);
            }
            UiEvent::Wheel { x, y, delta_x, delta_y, delta_mode } => {
                self.tooltip.dismiss(self.now_ms);
                self.context_menu = None;
                self.wheel_scroll(WheelInput {
                    x, y, delta_x, delta_y, delta_mode: delta_mode.into(), now_ms: self.now_ms,
                });
            }
            UiEvent::ContextMenu { x, y, touch } => {
                // A browser menu event during a touch repeats the long press.
                if touch || self.touch_scroll.is_none() {
                    self.open_context_menu(x, y, touch, &mut intents);
                }
            }
            UiEvent::TouchStart { x, y, clicks } => {
                let press = UiEvent::PointerDown { x, y, clicks, shift: false, mod_primary: false, button: 0, touch: true };
                if !self.viewer_pointer(&press) && !self.stage_pointer(&press) && !self.start_page_slide(x, y, &mut intents) {
                    self.touch_start(x, y, clicks);
                }
            }
            UiEvent::TouchMove { x, y } => {
                if self.viewer_pointer(&UiEvent::PointerMove { x, y }) || self.stage_pointer(&UiEvent::PointerMove { x, y }) {
                    self.pointer_changed = true;
                    self.needs_rerender = true;
                    return intents;
                }
                if !self.move_page_slide(x) { self.touch_move(x, y); }
            }
            UiEvent::TouchEnd { x, y, cancelled } => {
                if self.release_page_slide(x, cancelled, &mut intents) { return intents; }
                if let Some(tap) = self.touch_end(x, y, cancelled) {
                    intents.extend(self.dispatch_ui_event(tap));
                }
                if cancelled {
                    self.viewer.cancel_press();
                    self.page_interaction.stage_press = None;
                } else {
                    self.viewer_pointer(&UiEvent::PointerUp { x, y });
                    self.stage_pointer(&UiEvent::PointerUp { x, y });
                }
            }
            UiEvent::KeyDown {
                mod_primary,
                ctrl,
                alt,
                shift,
                key,
                repeat,
            } => {
                if !matches!(
                    key.as_str(),
                    "Tab" | "ArrowUp" | "ArrowDown" | "ArrowLeft" | "ArrowRight"
                ) {
                    self.tooltip.dismiss(self.now_ms);
                }
                let (_, key_intents) = self.route_key_down_with_repeat(
                    mod_primary,
                    ctrl,
                    alt,
                    shift,
                    key,
                    repeat,
                    &session_uid,
                    &branch_id,
                );
                intents.extend(key_intents);
            }
            UiEvent::Tick { now_ms } => {
                self.now_ms = now_ms;
                self.interaction.tick(now_ms);
                if let Some(touch) = self.touch_scroll.as_mut()
                    && touch.hold_at.is_some_and(|at| now_ms >= at)
                {
                    touch.hold_at = None;
                    touch.pressed = None;
                    touch.held = true;
                    let (x, y) = touch.origin;
                    intents.extend(self.dispatch_ui_event(UiEvent::ContextMenu { x, y, touch: true }));
                }
                if self
                    .state
                    .toast_action
                    .as_ref()
                    .is_some_and(|a| now_ms >= a.expires_at_ms)
                {
                    self.note_motion_event();
                    self.state.toast = None;
                    self.state.toast_action = None;
                }
            }
            UiEvent::ComposerWrap { text, width, lines } => {
                let wrap = crate::composer::DomWrap { text, width, lines: lines.max(1) };
                if self.composer.dom_wrap.as_ref() != Some(&wrap) {
                    self.composer.dom_wrap = Some(wrap);
                    self.needs_rerender = true;
                }
            }
            UiEvent::ComposerInput { text } => {
                if self.state.is_read_only_member() {
                    return intents;
                }
                let is_at = !self.composer.is_composing
                    && crate::mention_menu::active_at_token(&text).is_some();
                let at_query = crate::mention_menu::active_at_token(&text)
                    .map(|(_, q)| q.to_owned())
                    .unwrap_or_default();
                if let Some(tkey) = self.active_team_draft_key() {
                    self.composer.set_draft_text(&tkey, "main", text);
                    self.composer.slash_completed();
                    self.mention_open = is_at;
                    self.mention_selected = 0;
                    return intents;
                }
                if !session_uid.is_empty() {
                    let is_slash = !self.composer.is_composing && text.starts_with('/');
                    self.composer.set_draft_text(&session_uid, &branch_id, text);
                    self.sync_deny_and_steer_binding();
                    if is_at {
                        self.mention_open = true;
                        self.mention_selected = 0;
                        if self.last_files_query_sent.as_deref() != Some(at_query.as_str()) {
                            self.last_files_query_sent = Some(at_query.clone());
                            intents.push(ClientIntent::FetchWorkspaceFiles {
                                session_uid: session_uid.clone(),
                                query: at_query,
                            });
                        }
                    } else {
                        self.mention_open = false;
                        self.mention_selected = 0;
                    }
                    if is_slash && !self.state.skills_loaded {
                        intents.push(ClientIntent::FetchWorkspaceSkills {
                            session_uid: session_uid.clone(),
                        });
                    }
                }
            }
            UiEvent::ClearTextSelection => self.clear_text_selection(),
            UiEvent::ComposerFocus { focused } => {
                if focused {
                    self.clear_text_selection();
                    self.needs_rerender |= self.page_interaction.focus.take().is_some();
                }
                self.composer.focused = focused;
                if !focused {
                    self.composer.deny_and_steer_focused = false;
                }
                if focused {
                    self.tooltip
                        .on_focus_visible(None, None, false, true, self.now_ms);
                    self.close_transient_menus("composer:focus");
                }
            }
            UiEvent::ComposerComposition { active } => {
                self.last_escape_ms = None;
                self.composer.is_composing = active;
            }
            UiEvent::ComposerKeyDown {
                key,
                shift,
                key_code,
                is_composing,
                modified,
                inner,
            } => {
                if key == "Escape" && shift { return intents; }
                if !is_composing && self.viewer.is_open() && self.viewer_key(&key) {
                    return intents;
                }
                if !is_composing && self.tree_nav.is_visible() && self.tree_key(&key, false, shift, &mut intents) {
                    return intents;
                }
                if self.state.is_read_only_member() {
                    return intents;
                }
                if key == "Escape" && !is_composing && !self.composer.is_composing && key_code != 229 {
                    if self.composer.slash_menu_open || self.mention_open {
                        self.last_escape_ms = None;
                    } else if self.close_escape_layer_with_intents(&mut intents) {
                        return intents;
                    }
                }
                if self.has_blocking_dialog() {
                    return intents;
                }
                let ime = is_composing || key_code == 229;
                if let Some(step) = self.recall_step(&key, shift || modified || ime, inner) {
                    self.apply_recall(step, &mut intents);
                    return intents;
                }
                if let Some(tkey) = self.active_team_draft_key() {
                    if !self.composer.is_composing && !is_composing && key_code != 229 {
                        if self.mention_open {
                            let draft = self.composer.draft_for(&tkey, "main");
                            if let Some((at_idx, q)) =
                                crate::mention_menu::active_at_token(&draft.text)
                            {
                                let items = crate::mention_menu::build_at_items(
                                    &self.state,
                                    self.team.as_ref(),
                                    q,
                                );
                                match key.as_str() {
                                    "ArrowDown" if !items.is_empty() => {
                                        self.mention_selected =
                                            (self.mention_selected + 1) % items.len();
                                        return intents;
                                    }
                                    "ArrowUp" if !items.is_empty() => {
                                        self.mention_selected = self
                                            .mention_selected
                                            .checked_sub(1)
                                            .unwrap_or(items.len().saturating_sub(1));
                                        return intents;
                                    }
                                    "Enter" | "Tab" if !shift && !items.is_empty() => {
                                        let sel = self.mention_selected.min(items.len() - 1);
                                        if let Some(item) = items.get(sel) {
                                            let prefix = draft.text.get(..at_idx).unwrap_or("");
                                            let next_text = format!("{prefix}{}", item.insert_text);
                                            self.composer
                                                .set_draft_text(&tkey, "main", next_text);
                                            self.mention_selected = 0;
                                            self.mention_open = false;
                                            return intents;
                                        }
                                    }
                                    "Escape" => {
                                        self.mention_open = false;
                                        self.mention_selected = 0;
                                        return intents;
                                    }
                                    _ => {}
                                }
                            } else {
                                self.mention_open = false;
                            }
                        }
                        if key == "Enter" && !shift {
                            if let Some(intent) = self.submit_team_post() {
                                intents.push(intent);
                            }
                        } else if key == "Tab" && let Some(team) = self.team.as_mut()
                            && let Some(id) = team.latest_question()
                        {
                            team.question_focus = Some(id);
                            team.question_cursor = 0;
                            self.composer.focused = false;
                            self.handle_hit_action("team:post_locate", &id.to_string(), &mut intents);
                            intents.push(ClientIntent::BlurComposer);
                        } else if key == "Escape"
                            && let Some(team) = self.team.as_mut()
                        {
                            team.reply_to = None;
                        }
                    }
                    return intents;
                }
                if self.state.external_approval().is_some() {
                    self.composer.slash_completed();
                }
                if key == "Tab"
                    && !shift
                    && !self.composer.is_composing
                    && !is_composing
                    && key_code != 229
                    && !self.composer.slash_menu_open
                    && self.deny_and_steer_binding.is_some()
                {
                    self.composer.deny_and_steer_focused = !self.composer.deny_and_steer_focused;
                    return intents;
                }
                if self.composer.deny_and_steer_focused
                    && !self.composer.is_composing
                    && !is_composing
                    && key_code != 229
                {
                    if key == "Enter" && !shift {
                        self.trigger_deny_and_steer(&mut intents);
                        return intents;
                    }
                    if key == "Escape" {
                        self.composer.deny_and_steer_focused = false;
                        return intents;
                    }
                }
                // `Escape` leaves one layer at a time: the slash menu, an edit, then the run.
                if key == "Escape"
                    && !self.composer.is_composing
                    && !is_composing
                    && key_code != 229
                    && !self.composer.slash_menu_open
                    && !self.mention_open
                {
                    if self.composer.cancel_queue_edit(&session_uid, &branch_id) {
                        return intents;
                    }
                    if self.composer.cancel_fork_edit(&session_uid, &branch_id) {
                        self.composer.focused = true;
                        return intents;
                    }
                    if self.ask_other_active {
                        self.ask_other_active = false;
                        self.composer.focused = false;
                        if let Some(req) = self.state.active_question() {
                            self.fold.pause_focus =
                                Some(crate::stream::PauseFocus::Ask(req.call_node_id));
                        }
                        intents.push(ClientIntent::BlurComposer);
                        return intents;
                    }
                    if self.dismiss_btw(&mut intents) {
                        return intents;
                    }
                    if let Some(intent) = self.stop_active_run(&session_uid, &branch_id) {
                        self.escape_stopped_ms = Some(self.now_ms);
                        self.last_escape_ms = Some(self.now_ms);
                        intents.push(intent);
                        return intents;
                    }
                }
                if self.mention_open
                    && !self.composer.is_composing
                    && !is_composing
                    && key_code != 229
                {
                    let draft = self.composer.draft_for(&session_uid, &branch_id);
                    if let Some((at_idx, q)) = crate::mention_menu::active_at_token(&draft.text) {
                        let items =
                            crate::mention_menu::build_at_items(&self.state, self.team.as_ref(), q);
                        match key.as_str() {
                            "ArrowDown" if !items.is_empty() => {
                                self.mention_selected = (self.mention_selected + 1) % items.len();
                                return intents;
                            }
                            "ArrowUp" if !items.is_empty() => {
                                self.mention_selected = self
                                    .mention_selected
                                    .checked_sub(1)
                                    .unwrap_or(items.len().saturating_sub(1));
                                return intents;
                            }
                            "Enter" | "Tab" if !shift && !items.is_empty() => {
                                let sel = self.mention_selected.min(items.len() - 1);
                                if let Some(item) = items.get(sel) {
                                    let prefix = draft.text.get(..at_idx).unwrap_or("");
                                    let next_text = format!("{prefix}{}", item.insert_text);
                                    self.composer.set_draft_text(&session_uid, &branch_id, next_text);
                                    self.mention_selected = 0;
                                    if item.is_dir {
                                        self.mention_open = true;
                                        let dir_q = item.insert_text.trim_start_matches('@').to_owned();
                                        intents.push(ClientIntent::FetchWorkspaceFiles {
                                            session_uid: session_uid.clone(),
                                            query: dir_q,
                                        });
                                    } else {
                                        self.mention_open = false;
                                    }
                                    return intents;
                                }
                            }
                            "Escape" => {
                                self.mention_open = false;
                                self.mention_selected = 0;
                                return intents;
                            }
                            _ => {}
                        }
                    } else {
                        self.mention_open = false;
                    }
                }
                if self.composer.slash_menu_open
                    && !self.composer.is_composing
                    && !is_composing
                    && key_code != 229
                {
                    let draft = self.composer.draft_for(&session_uid, &branch_id);
                    let items = crate::mention_menu::build_slash_items(&self.composer, &self.state, &draft.text, self.hide_solo_slash());
                    if !items.is_empty() {
                        match key.as_str() {
                            "ArrowDown" => {
                                self.composer.slash_selected =
                                    (self.composer.slash_selected + 1) % items.len();
                                return intents;
                            }
                            "ArrowUp" => {
                                self.composer.slash_selected = self
                                    .composer
                                    .slash_selected
                                    .checked_sub(1)
                                    .unwrap_or(items.len().saturating_sub(1));
                                return intents;
                            }
                            "Enter" | "Tab" if !shift => {
                                let sel = self.composer.slash_selected.min(items.len() - 1);
                                if let Some(item) = items.get(sel)
                                    && item.kind == crate::mention_menu::MentionKind::Skill
                                {
                                    self.composer.set_draft_text(
                                        &session_uid,
                                        &branch_id,
                                        item.insert_text.clone(),
                                    );
                                    self.composer.slash_completed();
                                    return intents;
                                }
                            }
                            _ => {}
                        }
                    }
                }
                let outcome = self.composer.handle_key_down(
                    &session_uid,
                    &branch_id,
                    &key,
                    shift,
                    key_code,
                    is_composing,
                    self.hide_solo_slash(),
                );
                match outcome {
                    ComposerKeyOutcome::Submit => {
                        // `↵` on a queued item open for editing puts it back in its place.
                        let editing = self
                            .composer
                            .draft_for(&session_uid, &branch_id)
                            .editing_queue_id
                            .is_some();
                        if editing {
                            self.queue_composer_draft(&session_uid, &branch_id);
                        } else if let Some(intent) =
                            self.submit_or_expand_slash(&session_uid, &branch_id)
                        {
                            intents.push(intent);
                        }
                    }
                    ComposerKeyOutcome::RunSlash(cmd) => {
                        self.execute_slash_command(&cmd, &session_uid, &branch_id, &mut intents);
                    }
                    ComposerKeyOutcome::InterruptOrBlur => {
                        if self.ask_other_active {
                            self.ask_other_active = false;
                            if let Some(req) = self.state.active_question() {
                                self.fold.pause_focus =
                                    Some(crate::stream::PauseFocus::Ask(req.call_node_id));
                            }
                            self.composer.focused = false;
                            intents.push(ClientIntent::BlurComposer);
                        } else if !self.escape_twice(&mut intents) {
                            self.composer.focused = false;
                            intents.push(ClientIntent::BlurComposer);
                        }
                    }
                    _ => {}
                }
            }
            UiEvent::ComposerPasteFiles { files } | UiEvent::StageDropFiles { files } => {
                self.composer.drop_target_active = false;
                if let Some((scope, branch)) = self.active_composer_draft_key() {
                    for f in files {
                        self.composer.add_attachment(
                            &scope,
                            &branch,
                            DraftAttachment {
                                id: f.id,
                                name: f.name,
                                mime: f.mime,
                                byte_len: f.byte_len,
                                state: AttachmentUploadState::Uploading { progress_pct: 0 },
                                size: f.width.zip(f.height).map(|(w, h)| [w, h]),
                                preview: f.preview,
                            },
                        );
                    }
                }
            }
            UiEvent::StageDragOver { active } => {
                self.composer.drop_target_active = active && self.active_composer_draft_key().is_some();
            }
            UiEvent::ComposerAttachmentUpdated { id, state } => {
                if let Some((scope, branch)) = self.active_composer_draft_key() {
                    self.composer.update_attachment_state(&scope, &branch, &id, state);
                }
            }
            UiEvent::ComposerAttachmentRemoved { id } => {
                if let Some((scope, branch)) = self.active_composer_draft_key() {
                    self.composer.remove_attachment(&scope, &branch, &id);
                }
            }
            UiEvent::Visibility { hidden } => {
                self.page_hidden = hidden;
                self.context_menu = None;
                self.away = None;
                self.away_busy = self.run_busy();
                if hidden {
                    self.model_poll_at = None;
                    self.sync_away();
                } else {
                    self.snap_motion();
                    self.deck_pulse_started_ms = None;
                    self.mention_flash = None;
                    self.force_full_frame = true;
                    *self.page_paint.borrow_mut() = None;
                    self.resync_review(&mut intents);
                    if self.needs_model_poll() && !self.model_poll_in_flight {
                        self.model_poll_in_flight = true;
                        self.model_poll_at = None;
                        intents.push(ClientIntent::RefreshModels);
                    }
                }
            }
            UiEvent::EventStreamOpened => {
                if let Some(run) = self.state.active_runs.get_mut(&branch_id) {
                    run.streaming_text.clear();
                    run.streaming_reasoning.clear();
                }
                self.streaming_reveal = crate::ui::StreamingReveal::default();
                self.streaming_reveal.set_reduced_motion(self.reduced_motion);
                self.resync_review(&mut intents);
                self.plugin_views.refresh();
                self.plugin_views.check_tasks = true;
                self.needs_rerender = true;
            }
            UiEvent::ExportSnapshotLoaded {
                snapshot,
                title,
                copy,
                file_name,
            } => {
                if let Ok(snap) = serde_json::from_str::<PathSnapshot>(&snapshot) {
                    let mut cs = ClientState::new(self.state.safe_mode);
                    cs.load_path_snapshot(snap);
                    let turns = crate::bridge::build_stream_turns(&cs, self.now_ms);
                    let text = crate::stream::conversation_markdown(&title, &turns);
                    intents.push(markdown_intent(text, copy, file_name));
                }
            }
            UiEvent::NotifyAway { enabled } => {
                self.state.notify_when_away = enabled;
            }
            UiEvent::ModelsLoaded { page, error } => {
                self.model_poll_in_flight = false;
                if let Some(text) = error {
                    // A failed action (such as an unload the server refused) keeps the existing list.
                    if !page.models.is_empty() {
                        self.state.models = page.models;
                        self.state.wired_limit_bytes = page.wired_limit_bytes;
                    }
                    self.state.toast = Some(ToastMessage { text, tone: ToastTone::Warning });
                    if self.needs_model_poll() {
                        self.model_poll_at = Some(self.now_ms.saturating_add(MODEL_POLL_INTERVAL_MS));
                    }
                } else {
                    self.state.apply_model_catalog(page);
                    if self.state.model_catalog_unavailable() {
                        self.composer.model_menu_open = false;
                        self.model_poll_at = (!self.page_hidden)
                            .then(|| self.now_ms.saturating_add(MODEL_POLL_INTERVAL_MS));
                    } else {
                        self.model_poll_at = None;
                    }
                }
            }
            UiEvent::FsDirsLoaded { seq, response } => {
                if let Some(editor) = self.workspace_editor.as_mut()
                    && editor.edited
                    && seq >= editor.applied_seq
                {
                    editor.applied_seq = seq;
                    editor.fetched_dirs = response
                        .dirs
                        .into_iter()
                        .map(|d| crate::launchpad::WorkspaceCandidate {
                            path: d.path,
                            display: d.display,
                            selectable: d.selectable,
                        })
                        .collect();
                    editor.selected = 0;
                    editor.selection_active = false;
                    self.needs_rerender = true;
                }
            }
            UiEvent::PluginRunReply { session_uid, op, run_id, message } => {
                self.settle_plugin_run_reply(&session_uid, &op, run_id, message, &mut intents);
            }
            UiEvent::EphemeralInput {
                id,
                purpose,
                text,
                is_composing,
            } => {
                if purpose.starts_with("plugin-field") {
                    if self.page_interaction.picker.as_ref().is_some_and(|picker| picker.id == id) {
                        self.picker_input(text, is_composing);
                    } else if id.strip_prefix("search/").is_some_and(|menu| self.page_interaction.menu.as_deref() == Some(menu)) {
                        self.page_interaction.menu_query = text;
                        self.page_interaction.menu_scroll = 0.0;
                    } else if let Some((action, draft)) = &mut self.page_interaction.edit && action.id == id {
                        *draft = text;
                        self.page_interaction.edit_composing = is_composing;
                        self.page_interaction.edit_due = (!is_composing && action.on_change.is_some())
                            .then_some(self.now_ms.saturating_add(400));
                    }
                    self.needs_rerender = true;
                } else if purpose.starts_with("tree-") {
                    self.tree_input(&purpose, text, &mut intents);
                } else if purpose == "palette" && self.command_palette_open {
                    let trimmed = text.trim().to_owned();
                    self.palette_query = text;
                    self.palette_scroll = 0.0;
                    self.command_palette_selected = 0;
                    self.needs_rerender = true;
                    if let Some(rest) = trimmed.strip_prefix('@') {
                        let q = rest.trim().to_owned();
                        if !session_uid.is_empty()
                            && self.last_files_query_sent.as_deref() != Some(q.as_str())
                        {
                            self.last_files_query_sent = Some(q.clone());
                            intents.push(ClientIntent::FetchWorkspaceFiles {
                                session_uid: session_uid.clone(),
                                query: q,
                            });
                        }
                    } else if trimmed.starts_with('/')
                        && !self.state.skills_loaded
                        && !session_uid.is_empty()
                    {
                        intents.push(ClientIntent::FetchWorkspaceSkills {
                            session_uid: session_uid.clone(),
                        });
                    }
                } else if purpose == "workspace"
                    && let Some(editor) = self.workspace_editor.as_mut()
                {
                    editor.text = text.clone();
                    editor.edited = true;
                    editor.error = None;
                    editor.submitting_since_ms = None;
                    editor.selected = 0;
                    editor.selection_active = false;
                    editor.next_seq = editor.next_seq.saturating_add(1);
                    let seq = editor.next_seq;
                    intents.push(ClientIntent::FetchFsDirs { seq, prefix: text });
                    self.needs_rerender = true;
                }
            }
            UiEvent::EphemeralKeyDown {
                id,
                purpose,
                key,
                shift,
                mod_primary,
            } => {
                if purpose.starts_with("plugin-field") {
                    if !mod_primary && self.page_interaction.picker.as_ref().is_some_and(|picker| picker.id == id) {
                        self.picker_key(&key, &mut intents);
                    } else if self.page_interaction.edit.as_ref().is_some_and(|(act, _)| act.id == id) {
                        if key == "Enter" {
                            self.commit_page_edit(true, &mut intents);
                        } else if key == "Tab" && !mod_primary {
                            self.commit_page_edit(false, &mut intents);
                            self.page_interaction.focus = Some(id);
                            if self.plugin_page_accepts_keys() && let Some(next) = self.move_page_focus(shift) {
                                self.handle_hit_action("view:edit", &next, &mut intents);
                            }
                        }
                    }
                } else if purpose.starts_with("tree-") {
                    self.tree_key(&key, mod_primary, shift, &mut intents);
                } else if purpose == "palette" && self.command_palette_open {
                    match key.as_str() {
                        "ArrowDown" => {
                            self.command_palette_selected =
                                self.command_palette_selected.saturating_add(1);
                        }
                        "ArrowUp" => {
                            self.command_palette_selected =
                                self.command_palette_selected.saturating_sub(1);
                        }
                        "Escape" => {
                            self.command_palette_open = false;
                            self.palette_query.clear();
                        }
                        "Enter" => {
                            let rows = self.palette_list().rows;
                            if let Some(row) = rows.get(
                                self.command_palette_selected
                                    .min(rows.len().saturating_sub(1)),
                            ) {
                                let act = row.action().to_owned();
                                let payload = row.payload();
                                self.command_palette_open = false;
                                self.palette_query.clear();
                                self.handle_hit_action(&act, &payload, &mut intents);
                            }
                        }
                        _ => {}
                    }
                    self.needs_rerender = true;
                } else if purpose == "workspace" && self.workspace_editor.is_some() {
                    let rows = self.workspace_editor_rows();
                    let visible_len = rows.len().min(8);
                    match key.as_str() {
                        "ArrowDown" => {
                            if let Some(editor) = self.workspace_editor.as_mut()
                                && visible_len > 0
                            {
                                if editor.selection_active {
                                    editor.selected = (editor.selected + 1) % visible_len;
                                } else {
                                    editor.selected = 0;
                                    editor.selection_active = true;
                                }
                            }
                        }
                        "ArrowUp" => {
                            if let Some(editor) = self.workspace_editor.as_mut()
                                && visible_len > 0
                            {
                                if editor.selection_active {
                                    editor.selected = if editor.selected == 0 {
                                        visible_len - 1
                                    } else {
                                        editor.selected - 1
                                    };
                                } else {
                                    editor.selected = visible_len - 1;
                                    editor.selection_active = true;
                                }
                            }
                        }
                        "Tab" => {
                            let target = self
                                .workspace_editor
                                .as_ref()
                                .and_then(|e| rows.get(e.selected).or_else(|| rows.first()))
                                .map(|r| r.display.clone());
                            if let Some(display) = target {
                                self.drill_down_workspace(&display, &mut intents);
                            }
                        }
                        "Enter" => {
                            self.confirm_workspace_editor(&mut intents);
                        }
                        "Escape" => {
                            self.workspace_editor = None;
                        }
                        _ => {}
                    }
                    self.needs_rerender = true;
                }
            }
            UiEvent::EphemeralBlur { id, purpose } => {
                if purpose.starts_with("plugin-field") {
                    if self.page_interaction.edit.as_ref().is_some_and(|(act, _)| act.id == id) {
                        self.commit_page_edit(false, &mut intents);
                        self.page_interaction.focus = None;
                    } else if self.page_interaction.menu.as_deref().is_some_and(|menu| id.strip_prefix("search/") == Some(menu)) {
                        self.page_interaction.menu_search_focused = false;
                        self.needs_rerender = true;
                    } else {
                        self.blur_picker(&id);
                    }
                }
            }
            UiEvent::SessionsLoaded { page, now_ms } => {
                let current_uid = self.active_rail_uid().map(ToOwned::to_owned);
                let current = current_uid.as_deref();
                if std::mem::take(&mut self.sessions.list_archive_changed) {
                    self.sessions.loading = false;
                } else {
                    self.sessions.clock_sample_ms = self.now_ms;
                    self.sessions.apply_page(page, now_ms, current);
                    if self.sessions.row(&session_uid).is_some_and(|row| {
                        row.running_jobs as usize != self.state.running_jobs()
                    }) && self.team.is_none() && !self.processes.syncing && !self.address_loading {
                        self.processes.syncing = true;
                        intents.push(ClientIntent::RefreshJobs {
                            session_uid: session_uid.clone(),
                            branch_id: branch_id.clone(),
                            revision: self.state.job_revision,
                        });
                    }
                    self.sessions.refresh_at = self
                        .sessions
                        .has_live_rows(current)
                        .then(|| self.now_ms.saturating_add(LIVE_REFRESH_MS));
                }
            }
            UiEvent::SessionsStale => {
                self.sessions.stale = true;
            }
            UiEvent::ArchivedSessionsLoaded { page } => self.sessions.apply_archived_page(page, self.now_ms),
            UiEvent::ArchivedSessionsFailed => self.sessions.archived_loading = false,
            UiEvent::SessionListAborted { archived: true } => {
                self.sessions.archived_loading = false;
                self.sessions.archived_stale = true;
            }
            UiEvent::SessionListAborted { archived: false } => {
                self.sessions.loading = false;
                self.sessions.list_archive_changed = false;
                self.sessions.refresh_at = None;
                self.sessions.stale = true;
            }
            UiEvent::SessionArchiveStale => self.sessions.archive_changed(),
            UiEvent::RestoreCollapsedGroups { groups } => self.sessions.collapsed = groups.into_iter().collect(),
            UiEvent::SessionsFailed => {
                self.sessions.loading = false;
                self.sessions.list_archive_changed = false;
                self.sessions.failed = true;
                self.sessions.refresh_at = Some(self.now_ms.saturating_add(LIVE_REFRESH_MS));
            }
            UiEvent::SessionUpdated { summary, archive_requested } => {
                let row = self.sessions.row(&summary.uid);
                if !row.is_some_and(|row| row.meta_rev > summary.meta_rev) {
                    let archive_changed = row.is_none_or(|row| row.archived != summary.archived);
                    let open_changed = self.update_open_session_archive(&summary.uid, summary.archived);
                    let workspace_changed = self
                        .state
                        .session
                        .as_ref()
                        .is_some_and(|s| s.uid == summary.uid && s.workspace_root != summary.workspace);
                    let ws_edit_settled = self
                        .workspace_editor
                        .as_ref()
                        .is_some_and(|e| e.submitting_since_ms.is_some())
                        && self.state.session.as_ref().is_some_and(|s| s.uid == summary.uid);
                    if let Some(session) = self.state.session.as_mut().filter(|s| s.uid == summary.uid) {
                        session.workspace_root.clone_from(&summary.workspace);
                        self.state.session_meta_rev = Some(summary.meta_rev);
                    }
                    if workspace_changed || ws_edit_settled {
                        self.workspace_editor = None;
                        self.launchpad_worktree = false;
                        self.sessions.stale = true;
                        let reload_branch = self.state.active_branch_id().unwrap_or("main").to_owned();
                        intents.push(ClientIntent::CheckoutBranch {
                            session_uid: summary.uid.clone(),
                            branch_id: reload_branch,
                        });
                    }
                    if archive_changed || open_changed || archive_requested {
                        self.sessions.archive_changed();
                    }
                    if archive_requested && summary.archived {
                        self.state.toast = None;
                        self.archive_undo = Some((summary.uid.clone(), summary.meta_rev));
                        self.undo_toast = Some(UndoToast {
                            text: "Archived".to_owned(),
                            action_label: "Undo".to_owned(),
                            action: "sessions:unarchive".to_owned(),
                            payload: summary.uid.clone(),
                            until_ms: self.now_ms.saturating_add(UNDO_TOAST_MS),
                            tone: ToastTone::Default,
                        });
                    }
                    self.sessions.apply_update(summary);
                }
            }
            UiEvent::SessionCreateFailed { message } => {
                self.global.pending_compose = None;
                if matches!(
                    self.pending_fork_edit.as_ref().map(|p| &p.kind),
                    Some(PendingForkEditKind::NewSession { .. })
                ) {
                    self.pending_fork_edit = None;
                }
                self.state.toast = Some(ToastMessage {
                    text: message,
                    tone: ToastTone::Danger,
                });
            }
            UiEvent::SessionUpdateFailed { session_uid: failed_uid, code, message } => {
                // A stale row reloads, so the next try starts from the current metadata.
                if code.as_deref() == Some("session_meta_stale") {
                    self.sessions.archive_changed();
                }
                if self.state.session.as_ref().is_some_and(|s| s.uid == failed_uid)
                    && let Some(editor) = self.workspace_editor.as_mut()
                    && editor.submitting_since_ms.is_some()
                {
                    editor.submitting_since_ms = None;
                    editor.error = Some(format_workspace_error(&message));
                } else {
                    self.state.toast = Some(ToastMessage {
                        text: message,
                        tone: ToastTone::Danger,
                    });
                }
            }
            UiEvent::SessionTitleEdited {
                session_uid: uid,
                title,
            } => {
                if self.sessions.editing.as_deref() == Some(&uid) {
                    self.sessions.editing = None;
                }
                let Some(row) = self.sessions.row(&uid) else {
                    return intents;
                };
                let title = title.map(|t| t.trim().to_owned()).filter(|t| !t.is_empty());
                if let Some(title) = title.filter(|t| *t != row.title) {
                    intents.push(ClientIntent::UpdateSession {
                        session_uid: uid,
                        expected_meta_rev: row.meta_rev,
                        title: Some(title),
                        archived: None,
                        cwd: None,
                    });
                }
            }
            UiEvent::ApprovalResolved {
                approval,
                decision,
                ok,
                message,
            } => {
                self.handle_approval_resolved(
                    approval,
                    decision,
                    ok,
                    message.as_deref(),
                    &mut intents,
                );
            }
            UiEvent::SessionRulesUpdated {
                session_uid: ev_session,
                session_rules,
                revoked_id,
                revoked_label,
                restored,
            } => {
                if self.state.matches_session(&ev_session) {
                    self.state.session_rules = session_rules;
                    if restored {
                        self.state.toast = None;
                        self.state.toast_action = None;
                    } else if let Some(id) = revoked_id {
                        let lbl = revoked_label.unwrap_or_else(|| id.clone());
                        self.state.toast = Some(ToastMessage {
                            text: format!("Revoked {lbl}"),
                            tone: ToastTone::Default,
                        });
                        self.state.toast_action = Some(crate::state::ToastAction {
                            label: "Undo".to_owned(),
                            action: "perm:restore".to_owned(),
                            payload: id,
                            expires_at_ms: self.now_ms.saturating_add(6_000),
                        });
                    }
                }
            }
            UiEvent::WorkspaceFilesLoaded {
                session_uid: ev_session,
                query,
                files,
            } => {
                if self.state.matches_session(&ev_session) {
                    let active_deck_q = if self.mention_open {
                        let (sid, bid) = self
                            .active_team_draft_key()
                            .map_or_else(|| (session_uid.clone(), branch_id.clone()), |k| (k, "main".to_owned()));
                        let draft = self.composer.draft_for(&sid, &bid);
                        crate::mention_menu::active_at_token(&draft.text)
                            .map(|(_, q)| q.to_owned())
                    } else {
                        None
                    };
                    let active_cmdk_q = if self.command_palette_open {
                        self.palette_query
                            .trim()
                            .strip_prefix('@')
                            .map(|q| q.trim().to_owned())
                    } else {
                        None
                    };
                    let is_current = active_deck_q.as_deref() == Some(query.as_str())
                        || active_cmdk_q.as_deref() == Some(query.as_str());
                    if is_current {
                        self.state.workspace_files_query = query;
                        self.state.workspace_files = files;
                    }
                }
            }
            UiEvent::WorkspaceSkillsLoaded {
                session_uid: ev_session,
                skills,
            } => {
                if self.state.matches_session(&ev_session) {
                    self.state.skills_loaded = true;
                    self.state.workspace_skills = skills;
                }
            }
            UiEvent::BtwFrame { req, frame } => self.handle_btw_frame(req, frame),
            UiEvent::BtwFailed { req, message } => self.handle_btw_failed(req, &message),
            UiEvent::BtwKept { req, session_uid, ok, branch, node, name, anchor_head, question, message } => {
                self.handle_btw_kept(crate::app::composer_flow::BtwKept { req, session_uid, ok, branch, node, name, anchor_head, question, message });
            }
            UiEvent::MessageSearchLoaded { seq, query, response, now_ms } => {
                self.apply_message_search(seq, &query, response, now_ms);
            }
            UiEvent::SessionRuleOpFailed { message } => {
                self.state.toast = Some(ToastMessage {
                    text: message,
                    tone: ToastTone::Danger,
                });
                self.state.toast_action = None;
            }
        }

        intents
    }

    fn reset_viewer(&mut self) {
        self.viewer = Default::default();
        self.viewer.set_reduced_motion(self.reduced_motion);
    }

    fn drop_orphaned_viewer(&mut self) {
        fn contains_hash(value: &Value, hash: &str) -> bool {
            match value {
                Value::Array(items) => items.iter().any(|item| contains_hash(item, hash)),
                Value::Object(fields) => fields.values().any(|item| contains_hash(item, hash)),
                _ => value.as_str() == Some(hash),
            }
        }
        let Some(item) = self.viewer.current() else { return };
        let hash = item.hash.as_str();
        let in_team = self.team.as_ref().is_some_and(|team| {
            team.snapshot.main.iter().filter_map(|entry| match entry {
                team::TeamMainEntry::Post(post) => Some(post),
                _ => None,
            }).chain(team.pending_posts.iter().map(|(_, post)| post))
                .any(|post| post.blobs.iter().any(|blob| blob.content_hash == hash))
        }) || self.team_create.as_ref().is_some_and(|create| create.blobs().iter().any(|blob| blob.content_hash == hash));
        let in_peek = self.active_member_peek().and_then(|_| self.peek_stream.as_deref())
            .is_some_and(|state| state.active_branch_path().iter().flat_map(|node| &node.blobs)
                .any(|blob| blob.content_hash == hash));
        if !self.state.active_branch_path().iter().flat_map(|node| &node.blobs).any(|blob| blob.content_hash == hash)
            && !in_peek
            && !in_team
            && !self.active_draft_attachments().iter().any(|a| crate::tray_attachments::image_handle(a) == Some(hash))
            && !self.active_plugin().and_then(|id| self.state.plugin_view_data.get(id)).is_some_and(|data| contains_hash(data, hash))
        {
            self.reset_viewer();
        }
    }

    /// The team post and file index a thumbnail payload names: `post:{message}:{index}`, or a
    /// brief's prompt drawn before the Lead stored it, whose node id is the negated message id.
    pub(crate) fn team_post_image(&self, payload: &str) -> Option<(i64, usize)> {
        payload.strip_prefix("post:").and_then(parse_viewer_payload).or_else(|| {
            parse_viewer_payload(payload).filter(|(node, _)| *node < 0 && self.team.is_some()).map(|(node, idx)| (-node, idx))
        })
    }

    /// The files of a team post by its message id, the person's pending posts included. Message
    /// `0` is the brief of a team still starting.
    pub(crate) fn team_post_files(&self, message: i64) -> Option<Vec<crate::stream::StreamAttachment>> {
        if message == 0 && let Some(create) = &self.team_create {
            return Some(create.blobs().iter().map(crate::bridge::stream_attachment).collect());
        }
        let team = self.team.as_ref()?;
        team.snapshot.main.iter().find_map(|entry| match entry {
            team::TeamMainEntry::Post(post) if post.message == message => Some(post),
            _ => None,
        }).or_else(|| team.pending_posts.iter().map(|(_, post)| post).find(|post| post.message == message))
            .map(crate::team_feed::post_attachments)
    }

    /// Opens the image viewer on a stream thumbnail (`node:index`), a team post thumbnail
    /// (`post:message:index`) or a draft attachment.
    fn open_viewer(&mut self, action: &str, payload: &str) {
        let origin = self.last_frame.as_ref().and_then(|f| {
            let id = format!("{action}:{payload}");
            f.hit_regions.iter().rev().find(|r| r.id == id).map(|r| r.rect)
        });
        let post = self.team_post_image(payload);
        let (items, index) = if action == "viewer:open_draft" {
            let draft = self.active_draft_attachments();
            let all = crate::tray_attachments::viewer_items(&draft);
            let index = all.iter().position(|(id, _)| id == payload);
            (all.into_iter().map(|(_, item)| item).collect::<Vec<_>>(), index)
        } else if let Some((message, idx)) = post {
            let Some(files) = self.team_post_files(message) else { return };
            let images: Vec<_> = files.iter().enumerate().filter(|(_, a)| a.is_image())
                .map(|(i, a)| (i, a.viewer_item())).collect();
            let index = images.iter().position(|(i, _)| *i == idx);
            (images.into_iter().map(|(_, item)| item).collect(), index)
        } else {
            let Some((node, idx)) = payload
                .split_once(':')
                .and_then(|(n, i)| Some((n.parse::<i64>().ok()?, i.parse::<usize>().ok()?)))
            else {
                return;
            };
            let member = self.active_member_peek().and_then(|_| self.peek_stream.as_deref())
                .filter(|state| state.nodes.contains_key(&node));
            let turns = member.map_or_else(|| self.stream_turns(), |state| {
                crate::bridge::build_stream_turns(state, self.job_wall_ms())
            });
            let (attachments, call) = match turns.iter().find(|turn| turn.node_id == node) {
                Some(turn) => (&turn.attachments, None),
                None => {
                    let Some(images) = turns.iter().flat_map(|turn| &turn.blocks).find_map(|block| match block {
                        crate::stream::TurnBlock::Images(block) if block.call_node_id == node => Some(&block.images),
                        _ => None,
                    }) else { return };
                    (images, Some(node))
                }
            };
            // A tool image without a file name takes its batch label from the plugin receipt of its call.
            let state = member.unwrap_or(&self.state);
            let receipt_label = |hash: &str| call.and_then(|call| state.plugin_view_data.values().find_map(|data| {
                plugin_attachments(data).into_iter().find(|a| a["blob_hash"].as_str() == Some(hash) && call_node(a) == Some(call))
            })).map_or_else(String::new, |a| plugin_attachment_label(a.get("meta")));
            let images: Vec<(usize, crate::lightbox::ViewerItem)> = attachments
                .iter()
                .enumerate()
                .filter(|(_, a)| a.is_image())
                .map(|(i, a)| {
                    let mut item = a.viewer_item();
                    if item.name.is_empty() { item.name = receipt_label(&item.hash); }
                    (i, item)
                })
                .collect();
            let index = images.iter().position(|(i, _)| *i == idx);
            (images.into_iter().map(|(_, item)| item).collect(), index)
        };
        if let Some(index) = index {
            self.close_transient_menus("viewer:open");
            self.viewer.open(items, index, origin, self.now_ms);
        }
    }


    /// Opens a plugin image with the rest of its batch, so the viewer can step and compare.
    fn open_plugin_image(&mut self, hash: &str) {
        let plugin = self.active_plugin().unwrap_or_default().to_owned();
        let (entries, index) = self.state.plugin_view_data.get(&plugin).and_then(|data| find_plugin_group(data, hash))
            .unwrap_or_else(|| (vec![Value::from(hash)], 0));
        self.open_plugin_viewer(&plugin, ("view:image", hash), &Value::Array(entries), &Value::Null, index, false);
    }

    /// Opens plugin images. `origin` names the hit region the first image grows from.
    fn open_plugin_viewer(&mut self, plugin: &str, origin: (&str, &str), entries: &Value, labels: &Value, index: usize, compare: bool) {
        use crate::lightbox::ViewerItem;

        fn dimensions(attachment: &Value) -> Option<[u32; 2]> {
            let width = u32::try_from(attachment["width"].as_u64()?).ok()?;
            let height = u32::try_from(attachment["height"].as_u64()?).ok()?;
            (width > 0 && height > 0).then_some([width, height])
        }

        let data = self.state.plugin_view_data.get(plugin);
        let entries = entries.as_array().map_or_else(|| std::slice::from_ref(entries), Vec::as_slice);
        let mut active = 0;
        let items = entries.iter().enumerate().filter_map(|(slot, entry)| {
            let hash = entry.as_str().or_else(|| entry["blob_hash"].as_str()).filter(|hash| !hash.is_empty())?;
            let receipt = data.and_then(|data| find_plugin_attachment(data, hash));
            let node_blob = || self.state.nodes.values().flat_map(|node| &node.blobs)
                .find(|blob| blob.content_hash == hash);
            let size = dimensions(entry).or_else(|| receipt.and_then(dimensions))
                .or_else(|| node_blob().and_then(|blob| blob.image_size));
            let label = labels.get(slot).and_then(Value::as_str).filter(|label| !label.trim().is_empty());
            let name = label.map_or_else(|| plugin_attachment_label(entry.get("meta")
                .or_else(|| receipt.and_then(|attachment| attachment.get("meta")))), str::to_owned);
            if slot < index { active += 1; }
            Some(ViewerItem { hash: hash.to_owned(), name, size, byte_len: 0 })
        }).collect::<Vec<_>>();
        if items.is_empty() { return; }
        // The viewer holds at most 16 images and keeps the focused one among them.
        let active = active.min(items.len() - 1);
        let start = (active + 1).saturating_sub(16);
        let items = items.into_iter().skip(start).take(16).collect();
        let origin = self.last_frame.as_ref().and_then(|frame| frame.hit_regions.iter().rev()
            .find(|region| region.action == origin.0 && region.payload == origin.1).map(|region| region.rect));
        self.close_transient_menus("viewer:open");
        self.viewer.open_compare(items, active - start, origin, self.now_ms, compare);
    }

    fn stage_pointer(&mut self, event: &UiEvent) -> bool {
        use crate::view_renderer::StagePress;
        let (x, y, clicks, wheel) = match *event {
            UiEvent::PointerDown { x, y, clicks, button: 0, .. } => (x, y, clicks, None),
            UiEvent::Wheel { x, y, delta_y, .. } => (x, y, 0, Some(delta_y)),
            UiEvent::PointerMove { x, y } | UiEvent::PointerUp { x, y } => {
                let Some(press) = &self.page_interaction.stage_press else { return false; };
                if let Some(frame) = self.page_frame.stages.get(&press.id) {
                    self.page_interaction.stages.entry(press.id.clone()).or_default().drag(frame, press, x, y);
                }
                if matches!(event, UiEvent::PointerUp { .. }) { self.page_interaction.stage_press = None; }
                return true;
            }
            _ => return false,
        };
        let Some(hit) = self.pointer_hit(x, y, false) else { return false; };
        let divider = hit.action == "view:stage_divider";
        let (id, index) = if divider { (hit.payload.as_str(), 0) }
            else if hit.action == "view:stage_image" || wheel.is_some() && hit.action == "view:button"
                && hit.payload.contains("/overlay/box/")
            {
                let Some((id, tail)) = hit.payload.rsplit_once("/image/") else { return false; };
                let Some(index) = tail.split('/').next().and_then(|index| index.parse().ok()) else { return false; };
                (id, index)
            } else { return false; };
        let id = id.to_owned();
        let Some(frame) = self.page_frame.stages.get(&id) else { return false; };
        let Some(&cell) = frame.cells.get(index) else { return false; };
        self.page_interaction.stage_focus = Some(id.clone());
        if wheel.is_none() { self.page_interaction.query_focus = None; }
        let state = self.page_interaction.stages.entry(id.clone()).or_default();
        if let Some(delta) = wheel {
            let container = self.scroll_router_regions.iter().rev().find(|region| region.rect.contains(x, y));
            if !state.zoomed() && container.is_some_and(|region| region.max_y > 0.0) { return false; }
            state.wheel(cell, frame.dpr, x, y, delta);
        } else if clicks == 2 && !divider {
            state.toggle_zoom();
        } else {
            let (ox, oy) = cell.overflow(state.scale(cell, frame.dpr));
            if !divider && (!state.zoomed() || ox <= 0.0 && oy <= 0.0) { return false; }
            self.page_interaction.stage_press = Some(StagePress { id, index, x, y, pan: state.pan, divider });
        }
        true
    }

    /// Pointer input over the open viewer: a press on the image, its drag and the wheel.
    fn viewer_pointer(&mut self, event: &UiEvent) -> bool {
        if !self.viewer.is_open() {
            return false;
        }
        match *event {
            UiEvent::PointerDown { x, y, button: 0, touch, .. } => {
                // A press beside the context menu closes only the menu.
                if self.context_menu.is_some() {
                    let on_menu = self.pointer_hit(x, y, touch || !self.modality.can_hover)
                        .is_some_and(|hit| matches!(hit.action.as_str(), "ctx:item" | "ctx:noop"));
                    if on_menu { return false; }
                    self.context_menu = None;
                    self.needs_rerender = true;
                    return true;
                }
                let Some(hit) = self.pointer_hit(x, y, touch || !self.modality.can_hover) else { return false };
                let cell = match hit.action.as_str() {
                    "viewer:image" => None,
                    "viewer:focus_cell" => hit.payload.parse().ok(),
                    _ => return false,
                };
                self.tooltip.dismiss(self.now_ms);
                self.viewer.press(x, y, cell);
                true
            }
            UiEvent::PointerMove { x, y } if self.viewer.is_pressed() => {
                self.viewer.drag(x, y);
                true
            }
            UiEvent::PointerUp { x, y } if self.viewer.is_pressed() => {
                self.viewer.drag(x, y);
                self.viewer.release();
                true
            }
            UiEvent::Wheel { x, y, delta_y, .. } => {
                self.viewer.wheel(x, y, delta_y);
                true
            }
            _ => false,
        }
    }

    /// Builds an on-demand context cache probe intent for the active branch (never polls).
    pub fn probe_context_cache_intent(&self, handoff: bool) -> Option<ClientIntent> {
        if self.is_offline()
            || self.state.stream_fenced
            || self.state.is_read_only_member()
            || self.team.is_some()
        {
            return None;
        }
        let fence = self.state.current_probe_fence()?;
        Some(ClientIntent::ProbeContextCache {
            session_uid: fence.session_uid,
            branch_id: fence.branch_id,
            head_node_id: fence.head_node_id,
            handoff,
        })
    }

    /// Applies a context cache probe response only if its version fence still matches.
    pub fn handle_context_probe_response(
        &mut self,
        session_uid: &str,
        branch_id: &str,
        probe: crate::state::ContextProbeResult,
    ) -> bool {
        self.state
            .apply_context_probe(session_uid, branch_id, probe)
    }

    fn toggle_safe_mode_url(&mut self) -> String {
        self.state.safe_mode = !self.state.safe_mode;
        self.composer.slash_completed();
        self.sync_project_declarations();
        let mut query_parts = Vec::new();
        if let Some(session) = &self.state.session {
            query_parts.push(format!("session={}", encode_query_component(&session.uid)));
            if session.active_branch != "main" {
                query_parts.push(format!(
                    "branch={}",
                    encode_query_component(&session.active_branch)
                ));
            }
        }
        if self.state.safe_mode {
            query_parts.push("safe=1".to_owned());
        }
        if query_parts.is_empty() {
            "/".to_owned()
        } else {
            format!("/?{}", query_parts.join("&"))
        }
    }

    /// Shows or hides the session sidebar: docked when space allows, as an overlay drawer otherwise.
    /// Every sidebar control (top bar button, shortcut and host menu) calls this one function.
    fn toggle_sidebar_left(&mut self) {
        let vw = self.last_viewport.0.max(320.0);
        let global = self.global.route.is_some();
        let right_open = !global && self.right_stage.is_drawer();
        let plugin_panel = !global
            && matches!(self.right_stage, crate::inspector::RightStageMode::PluginPanel { .. });
        let probe = crate::workbench::resolve_panes(
            vw,
            true,
            false,
            right_open,
            plugin_panel,
            self.plugin_views.full_stage,
            self.inspector_maximized,
            self.inspector_w,
        );
        if probe.left_uses_overlay {
            self.panels.drawer_left_open = !self.panels.drawer_left_open;
            if self.panels.drawer_left_open && probe.right_overlay() {
                self.close_right_stage();
            }
            return;
        }
        if probe.right_overlay() {
            self.close_right_stage();
            self.rail_open_override = Some(true);
            self.panels.sidebar_left = true;
            return;
        }
        let open = !self.rail_open_override.unwrap_or_else(|| {
            global || !crate::rail::should_auto_collapse_rail(
                &self.sessions,
                self.team.is_some(),
                self.active_rail_uid(),
                vw,
            )
        });
        self.rail_open_override = Some(open);
        self.panels.sidebar_left = open;
    }

    /// Closes the Right Stage and records that the reader explicitly dismissed this team's panel.
    fn close_right_stage_by_user(&mut self) {
        if let Some(team_id) = self.team.as_ref().map(|t| t.snapshot.team).filter(|&id| id > 0) {
            self.closed_team_panels.insert(team_id);
        }
        self.close_right_stage();
    }

    pub(crate) fn can_pick_team_member_model(&self, uid: &str) -> bool {
        !self.is_offline() && !self.address_loading && self.team.as_ref().is_some_and(|team| {
            !team.snapshot.archived && team.snapshot.members.iter().any(|m| {
                m.session == uid && m.status != "exited" && !crate::bridge::team::member_has_live_run(m)
            })
        })
    }

    pub(crate) fn reconcile_team_context_popover(&mut self) {
        let Some(uid) = self.team_context_member.as_deref() else {
            return;
        };
        let member_exists = self.team.as_ref().is_some_and(|team| {
            team.snapshot.members.iter().any(|m| m.session == uid)
        });
        if !matches!(self.right_stage, crate::inspector::RightStageMode::Team) || !member_exists {
            self.close_team_context_popover();
        } else if !self.can_pick_team_member_model(uid) {
            self.team_model_menu_open = false;
            self.team_model_menu_scroll = 0.0;
        }
    }

    pub(crate) fn close_team_context_popover(&mut self) {
        self.team_context_member = None;
        self.team_context_anchor = None;
        self.team_model_menu_open = false;
        self.team_model_menu_scroll = 0.0;
    }

    /// Closes the Right Stage and drops its maximized state, scroll and transient menus.
    fn close_right_stage(&mut self) {
        self.pending_team_auto_open = None;
        self.close_team_context_popover();
        if matches!(self.right_stage, crate::inspector::RightStageMode::PluginPanel { .. }) {
            self.plugin_views.full_stage = false;
        } else {
            self.inspector_maximized = false;
        }
        self.save_plugin_scroll();
        self.right_stage = crate::inspector::RightStageMode::Closed;
        self.peek_stream = None;
        self.file_action_menu = None;
    }

    /// Shows or hides the on-demand Right Stage (`Changes` / `Closed`).
    fn toggle_sidebar_right(&mut self) {
        let opening = !self.right_stage.is_drawer();
        if opening {
            if let Some(team) = &self.team {
                if team.snapshot.team > 0 {
                    self.closed_team_panels.remove(&team.snapshot.team);
                }
                self.pending_team_auto_open = None;
                if self.team_selected_member.is_none() {
                    self.team_selected_member = Some(team.snapshot.lead.clone());
                }
                self.peek_activity.fold.default_work_open = true;
                self.peek_activity.fold.follow_last_step = true;
                self.right_stage = crate::inspector::RightStageMode::Team;
            } else {
                self.right_stage = crate::inspector::RightStageMode::Changes;
            }
            self.panels.drawer_left_open = false;
        } else {
            self.close_right_stage_by_user();
        }
    }

    /// Settles `POST /v1/sessions/:id/diff/revert-hunk`.
    pub fn handle_revert_diff_result(
        &mut self,
        session_uid: &str,
        ok: bool,
        status: u16,
        raw: &str,
        intents: &mut Vec<ClientIntent>,
    ) {
        let pending = self
            .pending_diff_revert
            .take_if(|p| p.session_uid == session_uid);
        let is_current = self
            .state
            .session
            .as_ref()
            .is_some_and(|s| s.uid == session_uid);
        if !is_current {
            return;
        }
        if ok {
            if let Ok(res) = serde_json::from_str::<vf_harness_proto::workspace::RevertDiffResult>(raw) {
                self.note_motion_event();
                self.state.workspace_diff = Some(res.diff);
                if res.needs_confirm {
                    if let Some(p) = pending {
                        self.irreversible_revert_dialog = Some(crate::inspector::IrreversibleRevertDialog {
                            session_uid: p.session_uid,
                            hunk_idx: p.hunk_idx,
                            request: p.request,
                            opened_at_ms: self.now_ms,
                            hint_until_ms: None,
                        });
                    }
                    return;
                }
                if res.reverted {
                    if let Some(undo_id) = res.undo_id.filter(|id| !id.is_empty()) {
                        self.last_diff_undo = Some(DiffUndoSlot {
                            session_uid: session_uid.to_owned(),
                            undo_id: undo_id.clone(),
                            expires_at_ms: self.now_ms.saturating_add(DIFF_UNDO_TTL_MS),
                        });
                        self.state.toast = None;
                        self.state.toast_action = None;
                        self.undo_toast = Some(UndoToast {
                            text: "Reverted".to_owned(),
                            action_label: "Undo".to_owned(),
                            action: "diff:undo_revert".to_owned(),
                            payload: undo_id,
                            until_ms: self.now_ms.saturating_add(UNDO_TOAST_MS),
                            tone: ToastTone::Default,
                        });
                    } else {
                        self.last_diff_undo = None;
                        self.undo_toast = None;
                        self.state.toast_action = None;
                        self.state.toast = Some(ToastMessage {
                            text: "Reverted".to_owned(),
                            tone: ToastTone::Default,
                        });
                    }
                }
            }
            return;
        }
        if status == 401 {
            return;
        }
        let parsed = serde_json::from_str::<Value>(raw).ok();
        let code = parsed
            .as_ref()
            .and_then(|v| v.get("code").and_then(Value::as_str))
            .unwrap_or("");
        let msg = parsed
            .as_ref()
            .and_then(|v| v.get("message").and_then(Value::as_str))
            .filter(|s| !s.is_empty());
        self.undo_toast = None;
        self.state.toast_action = None;
        let text = if matches!(code, "hunk_conflict" | "hunk_truncated" | "file_changed") || status == 409 {
            "File changed on disk. Nothing reverted.".to_owned()
        } else {
            msg.unwrap_or("Could not revert.").to_owned()
        };
        self.state.toast = Some(ToastMessage {
            text,
            tone: ToastTone::Danger,
        });
        if !session_uid.is_empty() && status != 0 {
            intents.push(ClientIntent::FetchSessionDiff {
                session_uid: session_uid.to_owned(),
            });
        }
    }

    /// Settles `POST /v1/sessions/:id/diff/undo-revert`.
    pub fn handle_undo_diff_revert_result(
        &mut self,
        session_uid: &str,
        ok: bool,
        status: u16,
        raw: &str,
        intents: &mut Vec<ClientIntent>,
    ) {
        let is_current = self
            .state
            .session
            .as_ref()
            .is_some_and(|s| s.uid == session_uid);
        if !is_current {
            return;
        }
        if ok {
            if let Ok(res) = serde_json::from_str::<vf_harness_proto::workspace::RevertDiffResult>(raw) {
                self.state.workspace_diff = Some(res.diff);
            }
            self.last_diff_undo = None;
            self.undo_toast = None;
            return;
        }
        self.last_diff_undo = None;
        self.undo_toast = None;
        if status == 401 {
            return;
        }
        let parsed = serde_json::from_str::<Value>(raw).ok();
        let code = parsed
            .as_ref()
            .and_then(|v| v.get("code").and_then(Value::as_str))
            .unwrap_or("");
        if code == "undo_expired" {
            // Expired undo slot is silently dropped.
            return;
        }
        self.state.toast_action = None;
        let text = if code == "file_changed" {
            "File changed on disk. Nothing restored.".to_owned()
        } else {
            parsed
                .as_ref()
                .and_then(|v| v.get("message").and_then(Value::as_str))
                .filter(|s| !s.is_empty())
                .unwrap_or("Could not restore.")
                .to_owned()
        };
        self.state.toast = Some(ToastMessage {
            text,
            tone: ToastTone::Danger,
        });
        if !session_uid.is_empty() && status != 0 {
            intents.push(ClientIntent::FetchSessionDiff {
                session_uid: session_uid.to_owned(),
            });
        }
    }

    /// Local wall clock (UTC plus the browser offset) used for failure times.
    pub fn set_local_clock_ms(&mut self, local_ms: u64) {
        #[cfg(feature = "visual-fixture")]
        let local_ms = self.fixture_wall_ms.map_or(local_ms, |base| {
            base.saturating_add(if self.team.is_some() { self.now_ms } else { 0 })
        });
        self.local_clock_ms = local_ms;
    }

    /// Browser time zone offset. A loaded visual fixture keeps it at zero so captures match in every zone.
    pub fn set_clock_offset_ms(&mut self, offset_ms: i64) {
        #[cfg(feature = "visual-fixture")]
        if self.fixture_wall_ms.is_some() {
            return;
        }
        self.state.clock_offset_ms = offset_ms;
    }


    /// The last prompt on the active path.
    fn last_user_turn(&self) -> Option<i64> {
        self.state
            .active_branch_path()
            .iter()
            .rev()
            .find(|n| n.kind == NodeKind::User)
            .map(|n| n.id)
    }

    /// The turns the stream shows, as the copy and export actions read them.
    pub(crate) fn stream_turns(&self) -> Vec<crate::stream::StreamTurn> {
        crate::bridge::build_stream_turns(&self.state, self.job_wall_ms())
    }

    /// Whether a run of the active branch is running or parked.
    pub(crate) fn run_busy(&self) -> bool {
        self.state
            .active_branch_id()
            .and_then(|b| self.state.active_runs.get(b))
            .is_some_and(|r| matches!(r.phase, RunPhase::Running | RunPhase::Parked))
    }

    /// Tracks what a hidden page should flag: a run that waits for the reader, or one that ended.
    fn sync_away(&mut self) {
        if !self.page_hidden {
            self.away = None;
            return;
        }
        let branch = self.state.active_branch_id().unwrap_or("main").to_owned();
        let waiting = self.state.has_pending_approval()
            || self.state.has_pending_sandbox_grant()
            || self.state.has_pending_question()
            || matches!(composer_route(&self.state, &branch), ComposerRoute::Reply { .. });
        let busy = self.run_busy();
        let next = if waiting {
            Some(AwayMark::Waiting)
        } else if self.away_busy && !busy {
            Some(AwayMark::Done).filter(|_| self.away != Some(AwayMark::Waiting)).or(self.away)
        } else {
            self.away
        };
        self.away_busy = busy;
        if next != self.away {
            self.away = next;
            if self.state.notify_when_away && next.is_some() {
                let title = short_session_title_for(self);
                let mark = if next == Some(AwayMark::Waiting) { "●" } else { "✓" };
                self.frame_intents.push(ClientIntent::NotifyAway {
                    title: format!("{mark} {title}"),
                });
            }
        }
    }

    /// Copies or saves a conversation as Markdown. The active session is read here, another one
    /// through its snapshot.
    fn export_markdown(&mut self, session_uid: &str, copy: bool, intents: &mut Vec<ClientIntent>) {
        let active = self.state.session.as_ref().map(|s| s.uid.clone()).unwrap_or_default();
        let uid = if session_uid.is_empty() { active.clone() } else { session_uid.to_owned() };
        let title = if uid == active {
            short_session_title_for(self)
        } else {
            self.sessions
                .row(&uid)
                .map(|r| display_title(&r.title, &r.uid, None).0)
                .unwrap_or_default()
        };
        let file_name = markdown_file_name(&title);
        if uid == active || uid.is_empty() {
            let text = crate::stream::conversation_markdown(&title, &self.stream_turns());
            intents.push(markdown_intent(text, copy, file_name));
        } else {
            intents.push(ClientIntent::FetchExportSnapshot {
                session_uid: uid,
                branch_id: "main".to_owned(),
                title,
                copy,
                file_name,
            });
        }
    }
}

fn encode_query_component(raw: &str) -> String {
    use std::fmt::Write;

    let mut out = String::with_capacity(raw.len());
    for byte in raw.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(byte as char);
        } else {
            let _ = write!(&mut out, "%{byte:02X}");
        }
    }
    out
}

/// The short title of the active session, as the top bar shows it.
fn short_session_title_for(app: &VfWebApp) -> String {
    let uid = app.state.session.as_ref().map_or("", |s| s.uid.as_str());
    crate::rail::short_session_title(&app.current_title_string(), uid)
}

/// A file name for a conversation saved as Markdown: the title in lower case, with words joined
/// by `-`.
fn markdown_file_name(title: &str) -> String {
    let mut name = String::new();
    for word in title
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
    {
        if !name.is_empty() {
            name.push('-');
        }
        name.push_str(&word.to_lowercase());
        if name.chars().count() >= 60 {
            break;
        }
    }
    if name.is_empty() {
        name.push_str("conversation");
    }
    format!("{name}.md")
}

/// Copies Markdown to the clipboard or saves it as a file.
fn markdown_intent(text: String, copy: bool, file_name: String) -> ClientIntent {
    if copy {
        ClientIntent::CopyText { text }
    } else {
        ClientIntent::DownloadText { file_name, text }
    }
}


/// Delay before the inline workspace editor shows its trailing validation spinner.
pub const WORKSPACE_SPINNER_DELAY_MS: u64 = 150;

/// Polling cadence for `/v1/models` while the catalog is empty or the engine is unreachable.
pub const MODEL_POLL_INTERVAL_MS: u64 = 5_000;

/// State of the Launchpad inline workspace path editor.
#[derive(Clone, Debug, Default)]
pub struct WorkspaceEditorState {
    pub text: String,
    /// False while still showing the untouched pre-filled path (shows recent workspaces).
    pub edited: bool,
    /// Directory completions returned by `GET /v1/fs/dirs`.
    pub fetched_dirs: Vec<crate::launchpad::WorkspaceCandidate>,
    pub next_seq: u64,
    pub applied_seq: u64,
    pub selected: usize,
    /// True once the user moved selection with Up/Down arrows.
    pub selection_active: bool,
    /// Frame clock when `PATCH /v1/sessions/{uid}` started. Spinner shows after 150 ms.
    pub submitting_since_ms: Option<u64>,
    pub error: Option<String>,
}

fn format_workspace_error(message: &str) -> String {
    let trimmed = message.trim();
    if trimmed.starts_with("No such directory:") {
        "No such directory".to_owned()
    } else if trimmed.starts_with("Not a directory:") {
        "Not a directory".to_owned()
    } else {
        trimmed.to_owned()
    }
}

impl VfWebApp {
    /// True when the client should poll `/v1/models` for auto-recovery.
    pub(crate) fn needs_model_poll(&self) -> bool {
        #[cfg(feature = "visual-fixture")]
        if self.demo.active {
            return false;
        }
        self.state.model_catalog_unavailable() && !self.page_hidden
    }

    /// Computes the honest empty/unreachable notice for Launchpad, or `None` when models exist.
    pub(crate) fn empty_catalog_notice(&self) -> Option<crate::launchpad::EmptyCatalogNotice> {
        use crate::launchpad::EmptyCatalogNotice;
        if !self.state.model_catalog_unavailable() {
            return None;
        }
        if !self.state.models_reachable {
            return Some(EmptyCatalogNotice::Unreachable {
                endpoint: self.state.models_endpoint.clone(),
                error: self.state.models_error.clone(),
            });
        }
        if let Some(dir) = self.state.models_dir.as_deref().filter(|s| !s.is_empty()) {
            return Some(EmptyCatalogNotice::ModelsDir {
                display: abbreviate_home(dir, None),
                full_path: dir.to_owned(),
            });
        }
        if let Some(cfg) = self.state.models_config_path.as_deref().filter(|s| !s.is_empty()) {
            return Some(EmptyCatalogNotice::ConfigPath {
                display: abbreviate_home(cfg, None),
                full_path: cfg.to_owned(),
            });
        }
        Some(EmptyCatalogNotice::NoModels)
    }

    /// Opens the Launchpad inline workspace path editor pre-filled with the current workspace.
    pub(crate) fn open_workspace_editor(&mut self) {
        if !self.is_empty_launchpad() {
            return;
        }
        self.workspace_menu_open = false;
        self.composer.model_menu_open = false;
        self.permission_menu_open = false;
        self.host_menu_open = false;
        let raw_path = self.current_workspace().unwrap_or_default();
        let prefill = if raw_path.is_empty() {
            self.workspace_identity().1
        } else {
            abbreviate_home(&raw_path, None)
        };
        self.workspace_editor = Some(WorkspaceEditorState {
            text: prefill,
            edited: false,
            fetched_dirs: Vec::new(),
            next_seq: 0,
            applied_seq: 0,
            selected: 0,
            selection_active: false,
            submitting_since_ms: None,
            error: None,
        });
        self.needs_rerender = true;
    }

    /// Candidate rows currently shown in the workspace editor dropdown.
    pub(crate) fn workspace_editor_rows(&self) -> Vec<crate::launchpad::WorkspaceCandidate> {
        let Some(editor) = self.workspace_editor.as_ref() else {
            return Vec::new();
        };
        if editor.edited {
            return editor.fetched_dirs.clone();
        }
        let current_ws = self.current_workspace().unwrap_or_default();
        let mut recent: Vec<(&str, i64)> = self
            .sessions
            .rows
            .iter()
            .filter_map(|r| {
                let ws = r.source_workspace.as_deref().unwrap_or(&r.workspace);
                (!ws.is_empty() && ws != current_ws).then_some((ws, r.updated_ms))
            })
            .collect();
        recent.sort_by(|a, b| b.1.cmp(&a.1));
        let mut seen = BTreeSet::new();
        let mut out = Vec::new();
        for (ws, _) in recent {
            if seen.insert(ws) {
                out.push(crate::launchpad::WorkspaceCandidate {
                    path: ws.to_owned(),
                    display: abbreviate_home(ws, None),
                    selectable: true,
                });
            }
        }
        out
    }

    /// Completes `display` into the workspace editor with a trailing `/` and queries `/v1/fs/dirs`.
    pub(crate) fn drill_down_workspace(
        &mut self,
        display: &str,
        intents: &mut Vec<ClientIntent>,
    ) {
        let Some(editor) = self.workspace_editor.as_mut() else {
            return;
        };
        let next_text = if display.ends_with('/') {
            display.to_owned()
        } else {
            format!("{display}/")
        };
        editor.text = next_text.clone();
        editor.edited = true;
        editor.error = None;
        editor.submitting_since_ms = None;
        editor.selected = 0;
        editor.selection_active = false;
        editor.next_seq = editor.next_seq.saturating_add(1);
        let seq = editor.next_seq;
        intents.push(ClientIntent::FetchFsDirs {
            seq,
            prefix: next_text,
        });
        self.needs_rerender = true;
    }

    /// Handles clicking row `idx` in the workspace editor dropdown.
    pub(crate) fn pick_workspace_candidate(
        &mut self,
        idx: usize,
        intents: &mut Vec<ClientIntent>,
    ) {
        if self
            .workspace_editor
            .as_ref()
            .is_some_and(|e| e.submitting_since_ms.is_some())
        {
            return;
        }
        let rows = self.workspace_editor_rows();
        let Some(row) = rows.get(idx).cloned() else {
            return;
        };
        if !row.selectable {
            self.drill_down_workspace(&row.display, intents);
        } else {
            self.submit_workspace_cwd(row.path, intents);
        }
    }

    /// Handles pressing `Enter` in the workspace editor.
    pub(crate) fn confirm_workspace_editor(&mut self, intents: &mut Vec<ClientIntent>) {
        let Some(editor) = self.workspace_editor.as_ref() else {
            return;
        };
        if editor.submitting_since_ms.is_some() {
            return;
        }
        let selection_active = editor.selection_active;
        let selected = editor.selected;
        let typed = editor.text.trim().to_owned();
        let rows = self.workspace_editor_rows();
        if selection_active
            && let Some(row) = rows.get(selected)
        {
            if !row.selectable {
                self.drill_down_workspace(&row.display, intents);
            } else {
                self.submit_workspace_cwd(row.path.clone(), intents);
            }
            return;
        }
        let typed_norm = typed.trim_end_matches('/');
        if let Some(non_sel) = rows.iter().find(|r| {
            !r.selectable
                && (r.display.trim_end_matches('/') == typed_norm
                    || r.path.trim_end_matches('/') == typed_norm)
        }) {
            self.drill_down_workspace(&non_sel.display, intents);
            return;
        }
        self.submit_workspace_cwd(typed, intents);
    }

    /// Sends `PATCH /v1/sessions/{uid}` with `cwd` for the active empty session.
    pub(crate) fn submit_workspace_cwd(&mut self, cwd: String, intents: &mut Vec<ClientIntent>) {
        if self
            .workspace_editor
            .as_ref()
            .is_some_and(|e| e.submitting_since_ms.is_some())
        {
            return;
        }
        let trimmed = cwd.trim();
        if trimmed.is_empty() {
            return;
        }
        let current_raw = self.current_workspace().unwrap_or_default();
        let current_short = abbreviate_home(&current_raw, None);
        if !current_raw.is_empty() && (trimmed == current_raw || trimmed == current_short) {
            self.workspace_editor = None;
            self.needs_rerender = true;
            return;
        }
        let Some(session_uid) = self.state.session.as_ref().map(|s| s.uid.clone()) else {
            self.workspace_editor = None;
            return;
        };
        let expected_meta_rev = self
            .sessions
            .row(&session_uid)
            .map(|r| r.meta_rev)
            .or(self.state.session_meta_rev)
            .unwrap_or(0);
        if let Some(editor) = self.workspace_editor.as_mut() {
            editor.submitting_since_ms = Some(self.now_ms);
            editor.error = None;
        }
        intents.push(ClientIntent::UpdateSession {
            session_uid,
            expected_meta_rev,
            title: None,
            archived: None,
            cwd: Some(trimmed.to_owned()),
        });
        self.needs_rerender = true;
    }
}

/// The batch label of a plugin image, `#2 / Cape` or `#2`, or empty when its metadata has neither.
fn plugin_attachment_label(meta: Option<&Value>) -> String {
    let Some(meta) = meta else { return String::new() };
    let ordinal = meta["ordinal"].as_u64().map(|ordinal| format!("#{ordinal}"));
    let cell = meta["cell_label"].as_str().or_else(|| meta["provenance"]["cell_label"].as_str())
        .filter(|cell| !cell.is_empty()).map(str::to_owned);
    ordinal.into_iter().chain(cell).collect::<Vec<_>>().join(" / ")
}

fn call_node(attachment: &Value) -> Option<i64> {
    attachment["call_node_id"].as_i64().or_else(|| attachment["receipt"]["call_node_id"].as_i64())
}

/// Every object with a `blob_hash` in plugin data, recent receipts first.
fn plugin_attachments(data: &Value) -> Vec<&Value> {
    fn walk<'a>(value: &'a Value, out: &mut Vec<&'a Value>) {
        match value {
            Value::Object(fields) if fields.get("blob_hash").is_some_and(Value::is_string) => out.push(value),
            Value::Object(fields) => fields.values().for_each(|value| walk(value, out)),
            Value::Array(items) => items.iter().for_each(|value| walk(value, out)),
            _ => {}
        }
    }
    let mut out = Vec::new();
    walk(&data["recent_media_receipts"], &mut out);
    walk(data, &mut out);
    out
}

fn find_plugin_attachment<'a>(data: &'a Value, hash: &str) -> Option<&'a Value> {
    plugin_attachments(data).into_iter().find(|attachment| attachment["blob_hash"].as_str() == Some(hash))
}

/// The images of the run that made `hash` and its position among them. A recent receipt gives the run
/// directly. Older images, such as gallery pages, are grouped by their call node.
fn find_plugin_group(data: &Value, hash: &str) -> Option<(Vec<Value>, usize)> {
    let matches = |attachment: &Value| attachment["blob_hash"].as_str() == Some(hash);
    let receipt = data["recent_media_receipts"].as_array().into_iter().flatten()
        .filter_map(|receipt| receipt["attachments"].as_array()).find(|group| group.iter().any(matches));
    let group = match receipt {
        Some(group) => group.clone(),
        None => {
            let all = plugin_attachments(data);
            let found = *all.iter().find(|attachment| matches(attachment))?;
            let Some(call) = call_node(found) else { return Some((vec![found.clone()], 0)) };
            let mut group: Vec<Value> = Vec::new();
            for attachment in all.into_iter().filter(|attachment| call_node(attachment) == Some(call)) {
                if !group.iter().any(|seen| seen["blob_hash"] == attachment["blob_hash"]) {
                    group.push(attachment.clone());
                }
            }
            group
        }
    };
    let index = group.iter().position(matches)?;
    Some((group, index))
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod menu_tests;
#[cfg(test)]
mod team_default_tests;

#[cfg(all(test, feature = "visual-fixture"))]
mod fixture_clock_tests {
    use super::*;

    #[test]
    fn loaded_fixture_ignores_the_browser_time_zone_offset() {
        for offset_ms in [-28_800_000_i64, 0, 19_800_000] {
            let mut app = VfWebApp::new(ThemeMode::Dark, false);
            app.load_demo_state("active");
            let wall_ms = app.job_wall_ms();
            app.set_local_clock_ms(4_242);
            app.set_clock_offset_ms(offset_ms);
            assert_eq!(app.state.clock_offset_ms, 0, "offset {offset_ms}");
            assert_eq!(app.job_wall_ms(), wall_ms, "offset {offset_ms}");
            assert_eq!(wall_ms, crate::demo::SEARCH_WALL_MS);
        }
        let mut live = VfWebApp::new(ThemeMode::Dark, false);
        live.set_clock_offset_ms(-28_800_000);
        assert_eq!(live.state.clock_offset_ms, -28_800_000);
    }
}

/// Splits a viewer payload `id:index`.
fn parse_viewer_payload(payload: &str) -> Option<(i64, usize)> {
    let (id, index) = payload.rsplit_once(':')?;
    Some((id.parse().ok()?, index.parse().ok()?))
}
