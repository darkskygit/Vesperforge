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
    KeyRouter, ReservedAction, hit_test,
};
use vf_gpui::layout::Rect;
use vf_gpui::scene::SceneFrame;
use vf_gpui::text::{CachedTextMeasurer, truncate_middle};
use vf_gpui::theme::{ThemeMode, ThemeOverrideRequest, ThemeTokenStore};
use vf_gpui::virtual_list::{VirtualItemMetrics, VirtualListState};
use vf_harness_proto::events::{
    ActionRequest, ActionResponse, ApprovalDecision, ApprovalId, RunPhase, ServerEventEnvelope,
};
use vf_harness_proto::expr::{EvalBudget, EvalContext, eval_expr, eval_template};
use vf_harness_proto::layout::{BuiltinStageLayout, StageLayoutRef};
use vf_harness_proto::rollback::{
    FileRollbackBlocked, FileRollbackChoice, FileRollbackDiff, FileRollbackOutcome,
    FileRollbackPlan, FileRollbackResult, FileRollbackVersion,
};
use vf_harness_proto::tree::NodeKind;
use vf_harness_proto::view::{Tone, ViewAction};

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
use crate::slot_panels::{PanelMenu, PanelTab, SlotPanelsState, panel_tabs};
use crate::stage_layout::{
    CHAT_TAB, DeferredLayoutOp, GalleryFocus, GalleryState, HostSlot, PreviewState,
    STAGE_TRANSITION_MS, StageDivider, StageSolve, StripFocus,
    can_preview, drag_divider, find_template, gallery_templates,
};
use crate::state::{
    AttachmentBlobRef, ClientIntent, ClientState, PathSnapshot, SandboxDecisionState,
    SandboxUiDetails, SessionPage, SessionSnapshot, SessionSummary, SubmitKind, ToastMessage,
    abbreviate_home, grant_allows_elevation,
};
use crate::view_renderer::ViewButtonAction;

pub(crate) mod sessions;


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

/// Incoming browser/host UI event dispatched to `VfWebApp`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum UiEvent {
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
        button: u8,
    },
    PointerUp {
        x: f32,
        y: f32,
    },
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
    EphemeralInput {
        id: String,
        purpose: String,
        text: String,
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
    ComposerFocus {
        focused: bool,
    },
    ComposerComposition {
        active: bool,
    },
    ComposerKeyDown {
        key: String,
        shift: bool,
        key_code: u32,
        is_composing: bool,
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
    /// The first page of `GET /v1/sessions`, read at wall clock `now_ms`.
    SessionsLoaded {
        page: SessionPage,
        now_ms: u64,
    },
    SessionsFailed,
    /// The list may be out of date. The next frame reads it unless a read is in flight.
    SessionsStale,
    /// The row `PATCH /v1/sessions/{uid}` returned.
    SessionUpdated {
        summary: SessionSummary,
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
#[derive(Clone, Debug, PartialEq, Eq)]
struct PendingRewind {
    record: i64,
    node_id: i64,
    files: usize,
}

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

#[derive(Clone, Debug, PartialEq, Eq)]
enum PendingForkEditKind {
    ForkParent {
        source_session: String,
        source_branch: String,
        parent_node_id: i64,
    },
    NewSession {
        source_session: String,
        source_branch: String,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct PendingForkEdit {
    kind: PendingForkEditKind,
    text: String,
    attachments: Vec<DraftAttachment>,
}

/// Theme styling synced to the native DOM `<textarea>` overlay.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ComposerDomTheme {
    pub foreground: String,
    pub muted_foreground: String,
    pub font_sans: String,
    pub font_size_px: f32,
    pub line_height_px: f32,
}

/// Complete frame payload consumed by `boot.js` or host tests.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RenderedAppFrame {
    pub scene: SceneFrame,
    pub composer_text: String,
    pub composer_placeholder: String,
    pub composer_disabled: bool,
    pub composer_theme: ComposerDomTheme,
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
    /// Clip rect of the composer while a layout transition animates (section 14.5).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub composer_clip: Option<Rect>,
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
                    SubmitKind::Prompt => KernelCommand::Prompt {
                        addr,
                        op,
                        content,
                        expected_head: *head_node_id,
                        turn_key: Some(turn_key.clone()),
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
    pub tone: Tone,
}

/// A rollback preflight in flight.
#[derive(Clone, Debug, PartialEq)]
pub struct PendingPreflight {
    pub session_uid: String,
    pub branch_id: String,
    pub request: RollbackRequest,
    pub node_id: Option<i64>,
    pub started_ms: u64,
    pub return_focus: Option<i64>,
    /// A rewind of the turn `node_id`: the conversation moves back with the files.
    pub rewind: bool,
}

/// Read only state of `Host(CompareTranscript)` (section 14.6).
#[derive(Clone, Debug, Default)]
pub struct CompareView {
    pub branch_id: Option<String>,
    pub state: Option<ClientState>,
    pub previous_layout: Option<StageLayoutRef>,
    pub scroll: VirtualListState,
    pub loading: Option<String>,
    pub menu_open: bool,
    pub focused_node: Option<i64>,
    pub has_focus: bool,
    pub ahead: usize,
    pub behind: usize,
    pub metrics: Vec<VirtualItemMetrics>,
    pub viewport_h: f32,
    pub error: Option<String>,
}

/// Panel visibility and narrow-viewport drawer flags.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShellPanels {
    pub sidebar_left: bool,
    pub sidebar_right: bool,
    pub panel_bottom: bool,
    pub drawer_left_open: bool,
    pub drawer_right_open: bool,
}

impl Default for ShellPanels {
    fn default() -> Self {
        Self {
            sidebar_left: true,
            sidebar_right: true,
            panel_bottom: false,
            drawer_left_open: false,
            drawer_right_open: false,
        }
    }
}

/// Top-level browser client application coordinating GPUI and domain state.
pub struct VfWebApp {
    pub theme: ThemeTokenStore,
    pub mode: ThemeMode,
    pub state: ClientState,
    pub team: Option<team::TeamState>,
    pub create_team_dialog: team::CreateTeamDialogState,
    pub copy_member_dialog: member::CopyMemberPathDialogState,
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
    pub gallery: Option<GalleryState>,
    pub preview: Option<PreviewState>,
    pub deferred_layout: Option<DeferredLayoutOp>,
    pub stage_tab: String,
    pub stage_tab_focused: bool,
    pub pane_overrides: BTreeMap<String, f32>,
    pub drag: Option<StageDivider>,
    pub stage_failed: Option<(String, String)>,
    pub compare: CompareView,
    pub panels_state: SlotPanelsState,
    pub rollback: Option<RollbackDialog>,
    pub rollback_pending: Option<PendingPreflight>,
    pub rollback_retry: Option<PendingPreflight>,
    /// A settled preflight waiting for its dialog: the plan, the request, the focus to return to
    /// and the turn a rewind moves back from.
    pub rollback_queued: Option<(FileRollbackPlan, RollbackRequest, Option<i64>, Option<i64>)>,
    pub undo_toast: Option<UndoToast>,
    /// Session, branch and record of a rollback whose settlement still owes a receipt toast. It
    /// outlives the toast that announced it and clears when the view moves elsewhere.
    pending_rollback_toast: Option<(String, String, i64)>,
    pub local_clock_ms: u64,
    reset_op: Option<(String, StageLayoutRef)>,
    host_rects: BTreeMap<HostSlot, Rect>,
    transition: Option<(u64, BTreeMap<HostSlot, Rect>)>,
    pub(crate) composer_clip: Option<Rect>,
    pub(crate) frame_tree_in_stage: bool,
    pub(crate) frame_intents: Vec<ClientIntent>,
    pub(crate) last_stage_solve: Option<StageSolve>,
    pub(crate) needs_rerender: bool,
    pub(crate) last_frame: Option<SceneFrame>,
    pub(crate) last_actions: Vec<ViewButtonAction>,
    pub(crate) last_viewport: (f32, f32, f32),
    pub(crate) current_cursor: CursorKind,
    pub(crate) interaction: InteractionState,
    pub(crate) overlays: crate::ui::OverlayAnimator,
    pub(crate) tooltip: crate::tooltip::TooltipState,
    pub(crate) deck_tray: crate::deck_tray::DeckTrayState,
    pub(crate) tray_attachments: std::cell::RefCell<crate::tray_attachments::TrayAttachmentsState>,
    pub(crate) viewer: crate::lightbox::ViewerState,
    pub(crate) handoff_tick: crate::deck_popovers::TickTween,
    pub(crate) streaming_reveal: crate::ui::StreamingReveal,
    pub(crate) last_transcript_metrics: Vec<VirtualItemMetrics>,
    pub(crate) last_transcript_viewport_h: f32,
    pub telemetry: crate::pulse::TelemetryTracker,
    pub right_stage: crate::inspector::RightStageMode,
    pub inspector_w: f32,
    pub inspector_maximized: bool,
    pub rail_open_override: Option<bool>,
    pub palette_query: String,
    pub launchpad_transition: crate::launchpad::LaunchpadTransition,
    pub drawer_anim: crate::layout_row::SurfaceAnim,
    pub map_anim: crate::layout_row::SurfaceAnim,
    /// A pinned branch map stays open when a click lands outside it.
    pub map_pinned: bool,
    pub palette_anim: crate::layout_row::SurfaceAnim,
    pub pulse_anim: crate::layout_row::SurfaceAnim,
    pub last_active_pulse: Option<crate::pulse::PulseState>,
    #[cfg(feature = "visual-fixture")]
    pub demo: crate::demo::DemoOverride,
    pub hovered_hit_id: Option<String>,
    /// Prompt under the pointer, from the prompt's own region. The action buttons it shows sit
    /// inside that region, so moving onto a button keeps the same prompt hovered.
    pub hovered_turn: Option<i64>,
    /// Prompt whose actions a narrow layout shows after a tap on its `···` button.
    pub turn_menu: Option<i64>,
    /// Top of each prompt in the work stream, relative to the start of the stream content.
    pub turn_tops: Vec<(i64, f32)>,
    pub fold: crate::stream::StreamFold,
    /// Pointer x and drawer width when a drag on the right drawer edge began.
    pub inspector_drag: Option<(f32, f32)>,
    pub permission_menu_open: bool,
    pub recipient_menu_open: bool,
    pub workspace_menu_open: bool,
    pub launchpad_worktree: bool,
    pub mention_open: bool,
    pub mention_selected: usize,
    pub last_files_query_sent: Option<String>,
    /// Mode the right drawer showed when it was last open, so it keeps its content while it
    /// slides closed.
    pub last_drawer_mode: crate::inspector::RightStageMode,
    pub expanded_diffs: BTreeSet<String>,
    pub collapsed_diffs: BTreeSet<String>,
    pub full_diffs: BTreeSet<String>,
    pub diff_scroll_x: BTreeMap<String, f32>,
    pub diff_scroll_y: f32,
    pub right_stage_metrics: crate::inspector::RightStageMetrics,
    pub bento_scroll_x: f32,
    pub focused_diff_line: Option<(String, usize)>,
    pub last_mention: Option<(String, usize, usize)>,
    pub mention_flash: Option<(String, usize, u64)>,
    pub deck_pulse_started_ms: Option<u64>,
    pub last_shift_down: bool,
    pub apply_dialog: Option<crate::inspector::ApplyPreflightDialog>,
    pub archive_worktree_dialog: Option<crate::inspector::ArchiveWorktreeDialog>,
    pub pending_archive_check: Option<(String, u64)>,
    pub selection: vf_gpui::selection::SelectionIndex,
    pub queue_tray: crate::tray_queue::QueueTrayState,
    /// The queued item the last delete removed, for its `Undo`.
    queue_undo: Option<(String, String, usize, crate::composer::QueuedMessage)>,
    /// When `Escape` last reached the app, and when one stopped a run.
    last_escape_ms: Option<u64>,
    escape_stopped_ms: Option<u64>,
    pending_rewind: Option<PendingRewind>,
    /// The rollback record whose undo review waits until the server moved the head back onto
    /// it, and the branch revision when `Undo` asked for that move.
    pending_undo_rewind: Option<(i64, u64)>,
    page_hidden: bool,
    away: Option<AwayMark>,
    /// Whether a run was active at the last check while the page was hidden.
    away_busy: bool,
}

/// Two `Escape` presses this close open a rewind of the last turn.
const ESCAPE_TWICE_MS: u64 = 400;
/// An `Escape` this soon after one that stopped a run never opens a rewind.
const ESCAPE_AFTER_STOP_MS: u64 = 1_000;
/// How long a toast with `Undo` stays.
const UNDO_TOAST_MS: u64 = 6_000;

impl VfWebApp {
    pub fn composer_has_slash_matches(&self) -> bool {
        let sid = self.state.session.as_ref().map_or("", |s| s.uid.as_str());
        let bid = self.state.active_branch_id().unwrap_or("main");
        let draft = self.composer.draft_for(sid, bid);
        self.composer.slash_menu_open
            && self.state.external_approval().is_none()
            && !self
                .composer
                .filtered_slash_commands(&draft.text)
                .is_empty()
    }
    pub fn new(mode: ThemeMode, safe_mode: bool) -> Self {
        Self {
            theme: ThemeTokenStore::from_embedded(),
            mode,
            state: ClientState::new(safe_mode),
            team: None,
            create_team_dialog: team::CreateTeamDialogState::default(),
            copy_member_dialog: member::CopyMemberPathDialogState::default(),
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
            gallery: None,
            preview: None,
            deferred_layout: None,
            stage_tab: CHAT_TAB.to_owned(),
            stage_tab_focused: false,
            pane_overrides: BTreeMap::new(),
            drag: None,
            stage_failed: None,
            compare: CompareView::default(),
            panels_state: SlotPanelsState::default(),
            rollback: None,
            rollback_pending: None,
            rollback_retry: None,
            rollback_queued: None,
            undo_toast: None,
            pending_rollback_toast: None,
            local_clock_ms: 0,
            reset_op: None,
            host_rects: BTreeMap::new(),
            transition: None,
            composer_clip: None,
            frame_tree_in_stage: false,
            frame_intents: Vec::new(),
            last_stage_solve: None,
            needs_rerender: false,
            last_frame: None,
            last_actions: Vec::new(),
            last_viewport: (1280.0, 800.0, 1.0),
            current_cursor: CursorKind::Default,
            interaction: InteractionState::default(),
            overlays: crate::ui::OverlayAnimator::default(),
            tooltip: crate::tooltip::TooltipState::default(),
            deck_tray: crate::deck_tray::DeckTrayState::default(),
            tray_attachments: std::cell::RefCell::default(),
            viewer: crate::lightbox::ViewerState::default(),
            handoff_tick: crate::deck_popovers::TickTween::default(),
            streaming_reveal: crate::ui::StreamingReveal::default(),
            last_transcript_metrics: Vec::new(),
            last_transcript_viewport_h: 400.0,
            telemetry: crate::pulse::TelemetryTracker::default(),
            right_stage: crate::inspector::RightStageMode::Closed,
            inspector_w: crate::tokens::INSPECTOR_DEFAULT_W,
            inspector_maximized: false,
            rail_open_override: None,
            palette_query: String::new(),
            launchpad_transition: crate::launchpad::LaunchpadTransition::default(),
            drawer_anim: crate::layout_row::SurfaceAnim::new(crate::tokens::M_DRAWER),
            map_anim: crate::layout_row::SurfaceAnim::new(crate::tokens::M_ENTER),
            map_pinned: false,
            palette_anim: crate::layout_row::SurfaceAnim::new(crate::tokens::M_ENTER),
            pulse_anim: crate::layout_row::SurfaceAnim::new(crate::tokens::M_ENTER),
            last_active_pulse: None,
            #[cfg(feature = "visual-fixture")]
            demo: crate::demo::DemoOverride::default(),
            hovered_hit_id: None,
            hovered_turn: None,
            turn_menu: None,
            turn_tops: Vec::new(),
            fold: crate::stream::StreamFold::default(),
            inspector_drag: None,
            permission_menu_open: false,
            recipient_menu_open: false,
            workspace_menu_open: false,
            launchpad_worktree: false,
            mention_open: false,
            mention_selected: 0,
            last_files_query_sent: None,
            last_drawer_mode: crate::inspector::RightStageMode::Changes,
            expanded_diffs: BTreeSet::new(),
            collapsed_diffs: BTreeSet::new(),
            full_diffs: BTreeSet::new(),
            diff_scroll_x: BTreeMap::new(),
            diff_scroll_y: 0.0,
            right_stage_metrics: crate::inspector::RightStageMetrics::default(),
            bento_scroll_x: 0.0,
            focused_diff_line: None,
            last_mention: None,
            mention_flash: None,
            deck_pulse_started_ms: None,
            last_shift_down: false,
            apply_dialog: None,
            archive_worktree_dialog: None,
            pending_archive_check: None,
            selection: vf_gpui::selection::SelectionIndex::new(),
            queue_tray: crate::tray_queue::QueueTrayState::default(),
            queue_undo: None,
            last_escape_ms: None,
            escape_stopped_ms: None,
            pending_rewind: None,
            pending_undo_rewind: None,
            page_hidden: false,
            away: None,
            away_busy: false,
        }
    }

    /// What the tab title and icon show while the page is hidden.
    pub fn away_mark(&self) -> Option<AwayMark> {
        self.away.filter(|_| self.page_hidden)
    }

    #[cfg(feature = "visual-fixture")]
    pub fn trigger_demo_action(&mut self, action: &str) {
        if !self.demo.active {
            return;
        }
        if action == "demo:launchpad_send" {
            let start_y = (self.last_viewport.1 * 0.34).max(240.0);
            self.launchpad_transition.start(start_y, self.now_ms);
            self.demo = crate::demo::load_demo("active", self.mode);
            self.needs_rerender = true;
        } else if action == "demo:toggle_pulse" {
            let currently_open = self
                .demo
                .pulse
                .as_ref()
                .is_some_and(|p| !matches!(p, crate::pulse::PulseState::Idle));
            if currently_open {
                self.last_active_pulse = self.demo.pulse.clone();
                self.demo.pulse = Some(crate::pulse::PulseState::Idle);
                self.pulse_anim.trigger(false, self.now_ms, self.reduced_motion);
            } else {
                let restored = self.last_active_pulse.clone().unwrap_or_else(|| {
                    crate::demo::load_demo("active", self.mode)
                        .pulse
                        .unwrap_or(crate::pulse::PulseState::Idle)
                });
                self.demo.pulse = Some(restored);
                self.pulse_anim.trigger(true, self.now_ms, self.reduced_motion);
            }
            self.needs_rerender = true;
        }
    }

    #[cfg(feature = "visual-fixture")]
    pub fn load_demo_state(&mut self, name: &str) {
        if name.is_empty() || name == "none" {
            self.demo = crate::demo::DemoOverride::default();
            self.command_palette_open = false;
            self.palette_query.clear();
            return;
        }
        self.sessions = crate::demo::build_demo_sessions();
        self.demo = crate::demo::load_demo(name, self.mode);
        self.command_palette_open = self.demo.palette_open;
        self.palette_query = self.demo.palette_query.clone();
        self.right_stage = self.demo.right_stage.clone();
        if self.demo.permission_full_access {
            self.state.permissions = Some(crate::state::PermissionsView {
                mode: crate::state::PermissionMode::FullAccess,
                sandbox: vf_harness_proto::ext::SandboxMode::DangerFullAccess,
                allow_network: true,
                has_wider_project_guards: false,
            });
        }
        self.composer.usage_popover_open = self.demo.context_popover_open;
        self.composer.model_menu_open = self.demo.model_menu_open;
        if let Some((models, wired, selected)) = self.demo.catalog.clone() {
            self.state.models = models;
            self.state.wired_limit_bytes = wired;
            self.state.model_selection = Some(crate::state::PathModelSelection {
                model: selected,
                effort: String::new(),
            });
        }
        if let Some((context, usage)) = self.demo.context.clone() {
            self.state.context = Some(context);
            self.state.usage_detail = usage;
        }
        if let Some((node, index, actual)) = self.demo.viewer {
            self.open_viewer("viewer:open", &format!("{node}:{index}"));
            if actual {
                self.viewer.toggle_zoom();
            }
        }
        self.rail_open_override = None;
        self.panels.drawer_left_open = false;
        let branch = self.state.active_branch_id().unwrap_or("main").to_owned();
        let sid = self.state.session.as_ref().map_or_else(String::new, |s| s.uid.clone());
        self.composer.drafts.clear();
        if let Some(draft) = self.demo.draft.clone() {
            self.composer.drafts.insert((sid, branch), draft);
        }
        self.queue_tray = crate::tray_queue::QueueTrayState::default();
        self.queue_tray.expanded = self.demo.queue_expanded;
        self.undo_toast = self.demo.undo_toast.clone().map(|(text, action_label)| UndoToast {
            text,
            action_label,
            action: "toast:dismiss".to_owned(),
            payload: String::new(),
            until_ms: u64::MAX,
            tone: Tone::Success,
        });
        self.rollback = self.demo.rewind.clone().and_then(|(plan, files_only)| {
            let plan: FileRollbackPlan = serde_json::from_value(plan).ok()?;
            let mut dialog = RollbackDialog::open(
                plan,
                RollbackRequest::Range { anchor: Some(1), tip: 9 },
                &self.state,
                0,
                None,
            );
            dialog.set_rewind(Some(1));
            dialog.files_only = files_only;
            Some(dialog)
        });
        self.fold = crate::stream::StreamFold::default();
        self.fold.reduced_motion = self.reduced_motion;
        for key in self.demo.open_work.clone() {
            self.fold.work.insert(key);
        }
        self.sessions.menu = self.demo.rail_menu.clone();
        // On a narrow screen the rail is a drawer, so a fixture with an open row menu opens it.
        self.panels.drawer_left_open = self.demo.rail_menu.is_some();
        self.inspector_maximized = name == "changes-maximized";
        self.hovered_hit_id = if name == "changes-line-hover" {
            Some("diff:line:src/net.rs:1".to_owned())
        } else {
            None
        };
        self.state.worktree_info = if matches!(
            name,
            "topbar-worktree-crumb" | "changes-apply-header" | "rail-worktree-row"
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
        self.archive_worktree_dialog = if name == "archive-dirty-worktree" {
            Some(crate::inspector::ArchiveWorktreeDialog {
                session_uid: "demo-cli".to_owned(),
                expected_meta_rev: 1,
                files: vec!["src/net.rs".to_owned(), "tests/net_retry.rs".to_owned()],
            })
        } else {
            None
        };
        self.fold.split_menu_for =
            matches!(name, "approval-split-menu" | "approval-split-menu-bottom")
                .then(|| "appr-1".to_owned());
        self.permission_menu_open = name == "perm-menu-rules";
        self.mention_open = matches!(
            name,
            "at-empty-query" | "at-files" | "at-folder-drill" | "at-team-members"
        );
        self.composer.slash_menu_open = name == "slash-with-skills";
        if name == "approval-split-menu-bottom" {
            self.transcript_scroll.scroll_y = 420.0;
        }
        if matches!(
            name,
            "perm-menu-rules"
                | "at-empty-query"
                | "at-files"
                | "at-folder-drill"
                | "at-team-members"
                | "slash-with-skills"
        ) {
            self.state.session = Some(vf_harness_proto::tree::SessionMeta {
                uid: "s-demo".to_owned(),
                workspace_root: "~/Source/Vesperforge".to_owned(),
                title: "Demo".to_owned(),
                active_branch: "main".to_owned(),
                created_ms: 0,
                archived: false,
            });
            self.state.permissions = Some(crate::state::PermissionsView {
                mode: crate::state::PermissionMode::Ask,
                sandbox: vf_harness_proto::ext::SandboxMode::WorkspaceWrite,
                allow_network: false,
                has_wider_project_guards: false,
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
            if name == "at-team-members" {
                self.team = Some(team::TeamState::new(team::TeamSnapshot {
                    team: 1,
                    name: Some("Release checklist".to_owned()),
                    lead: "s-lead".to_owned(),
                    last_seq: 1,
                    receive_external: false,
                    members: vec![
                        team::TeamMemberView {
                            session: "s-lead".to_owned(),
                            name: "Lead".to_owned(),
                            lead: true,
                            status: "running".to_owned(),
                            run: None,
                            context_used: None,
                            context_window: None,
                            context_effective: None,
                        },
                        team::TeamMemberView {
                            session: "s-w1".to_owned(),
                            name: "worker-1".to_owned(),
                            lead: false,
                            status: "parked".to_owned(),
                            run: None,
                            context_used: None,
                            context_window: None,
                            context_effective: None,
                        },
                        team::TeamMemberView {
                            session: "s-w2".to_owned(),
                            name: "worker-2".to_owned(),
                            lead: false,
                            status: "active".to_owned(),
                            run: None,
                            context_used: None,
                            context_window: None,
                            context_effective: None,
                        },
                    ],
                    wait_for: Vec::new(),
                    main: Vec::new(),
                    activity: Vec::new(),
                    changes: Vec::new(),
                    external_leads: Vec::new(),
                }));
                self.composer.set_draft_text("team:1", "main", "@".to_owned());
            } else {
                let draft = match name {
                    "at-empty-query" => "@",
                    "at-files" => "@web",
                    "at-folder-drill" => "@crates/",
                    "slash-with-skills" => "/",
                    _ => "",
                };
                self.composer.set_draft_text("s-demo", "main", draft.to_owned());
            }
            self.mention_open = matches!(
                name,
                "at-empty-query" | "at-files" | "at-folder-drill" | "at-team-members"
            );
            self.composer.slash_menu_open = name == "slash-with-skills";
        }
    }

    pub(crate) fn is_demo_team(&self) -> bool {
        #[cfg(feature = "visual-fixture")]
        {
            self.demo.is_team
        }
        #[cfg(not(feature = "visual-fixture"))]
        {
            false
        }
    }

    pub(crate) fn tick_timers(&mut self) {
        self.activate_queued_rollback();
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
            self.undo_toast = None;
        }
        if self
            .pending_rollback_toast
            .as_ref()
            .is_some_and(|(session, branch, _)| !self.rollback_view_is(session, branch))
        {
            self.pending_rollback_toast = None;
        }
        if self
            .transition
            .as_ref()
            .is_some_and(|(start, _)| self.now_ms.saturating_sub(*start) >= STAGE_TRANSITION_MS)
        {
            self.transition = None;
        }
        let wants_list = self.state.session.is_some()
            && (self.sessions.stale
                || self.sessions.refresh_at.is_some_and(|at| self.now_ms >= at));
        if wants_list && !self.sessions.loading {
            self.sessions.loading = true;
            self.sessions.stale = false;
            self.sessions.refresh_at = None;
            self.frame_intents.push(ClientIntent::LoadSessions);
        }
        if let Some((_, _, shown_at)) = self.state.reload_success
            && self.now_ms.saturating_sub(shown_at) >= 3000
        {
            self.state.reload_success = None;
        }
        self.sync_health_cues();
        self.sync_rollback_diffs();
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

    pub(crate) fn is_empty_launchpad(&self) -> bool {
        self.team.is_none()
            && self.state.active_branch_path().is_empty()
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
        self.reduced_motion = reduced;
        self.interaction.set_reduced_motion(reduced);
        self.overlays.set_reduced_motion(reduced);
        self.deck_tray.set_reduced_motion(reduced);
        self.tray_attachments.borrow_mut().set_reduced_motion(reduced);
        self.viewer.set_reduced_motion(reduced);
        self.streaming_reveal.set_reduced_motion(reduced);
        self.fold.reduced_motion = reduced;
    }

    pub fn focus_node(&mut self, node_id: Option<i64>) {
        self.set_focused_node(node_id);
    }

    pub fn load_snapshot(&mut self, snap: SessionSnapshot) {
        self.address_loading = false;
        self.team = None;
        self.copy_member_dialog.open = false;
        self.copy_member_dialog.error = None;
        let before = self.snapshot_marks();
        let previous_approval = self.state.external_approval().map(|(call_id, _)| call_id);
        if !snap.models.is_empty() {
            self.composer.available_models = snap.models.clone();
            if let Some(first) = snap.models.first() {
                self.composer.selected_model = first.clone();
            }
        }
        self.state.load_snapshot(snap);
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

    pub fn load_team_snapshot(&mut self, snap: team::TeamSnapshot) {
        let same_team = self.team.as_ref().filter(|t| t.snapshot.team == snap.team);
        let active_tab = same_team.map(|t| t.active_tab).unwrap_or_default();
        let selected_patch_member = same_team.and_then(|t| t.selected_patch_member.clone());
        let selected_patch_text = same_team.and_then(|t| t.selected_patch_text.clone());
        let selected_patch_error = same_team.and_then(|t| t.selected_patch_error.clone());
        let mut next = team::TeamState::new(snap);
        next.active_tab = active_tab;
        next.selected_patch_member = selected_patch_member;
        next.selected_patch_text = selected_patch_text;
        next.selected_patch_error = selected_patch_error;
        self.team = Some(next);
        self.state.member_view = None;
        self.copy_member_dialog.open = false;
        self.copy_member_dialog.error = None;
        self.state.stream_fenced = false;
        self.state.connection = crate::state::ConnectionStatus::Connected;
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
                tone: Tone::Success,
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
            tone: Tone::Danger,
        });
    }

    pub fn set_member_peek_data(
        &mut self,
        session_uid: &str,
        snap: Option<PathSnapshot>,
        diff: Option<vf_harness_proto::workspace::GitDiffView>,
    ) {
        let Some(team) = self.team.as_mut() else {
            return;
        };
        let mut cache = crate::app::team::MemberPeekCache::default();
        if let Some(snap) = snap {
            if let Some(call) = snap.nodes.iter().rev().find(|n| {
                n.kind == vf_harness_proto::tree::NodeKind::ToolCall
                    && n.meta
                        .as_ref()
                        .and_then(|m| m.get("tool").or_else(|| m.get("tool_name")))
                        .and_then(Value::as_str)
                        .is_some_and(|t| matches!(t, "bash" | "shell" | "run_command"))
            }) {
                let cmd = call
                    .meta
                    .as_ref()
                    .and_then(|m| {
                        m.get("arguments")
                            .and_then(|a| a.get("command").or_else(|| a.get("cmd")))
                            .or_else(|| m.get("command"))
                            .or_else(|| m.get("summary"))
                    })
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(call.body.as_str())
                    .to_owned();
                cache.bash_cmd = Some(cmd);
                let result = snap.nodes.iter().rev().find(|n| {
                    n.kind == vf_harness_proto::tree::NodeKind::ToolResult
                        && n.call_node_id == Some(call.id)
                });
                if let Some(res) = result {
                    cache.bash_running = false;
                    let lines: Vec<&str> = res.body.lines().collect();
                    cache.bash_tail = lines[lines.len().saturating_sub(5)..]
                        .iter()
                        .map(|l| (*l).to_owned())
                        .collect();
                } else {
                    cache.bash_running = snap
                        .run
                        .as_ref()
                        .is_some_and(|r| r.status == "running");
                }
            }
        }
        if let Some(diff) = diff {
            let empty = BTreeSet::new();
            let (_, files) = crate::bridge::from_git_diff_view(&diff, &empty);
            cache.files = files;
        }
        team.peek_cache.insert(session_uid.to_owned(), cache);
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
        if diff.files.is_empty() {
            intents.push(ClientIntent::RemoveWorktreeAndArchive {
                session_uid: session_uid.to_owned(),
                expected_meta_rev: rev,
            });
        } else {
            self.archive_worktree_dialog = Some(crate::inspector::ArchiveWorktreeDialog {
                session_uid: session_uid.to_owned(),
                expected_meta_rev: rev,
                files: diff.files.into_iter().map(|f| f.path).collect(),
            });
        }
    }

    pub(crate) fn current_workspace(&self) -> Option<String> {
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
        if let Some(team) = &self.team
            && let Some(row) = self.sessions.rows.iter().find(|r| {
                r.team.as_ref().is_some_and(|t| t.id == team.snapshot.team)
                    || r.uid == team.snapshot.lead
            })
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

    fn open_create_team_dialog(&mut self) {
        self.host_menu_open = false;
        self.sessions_new_menu_open = false;
        self.command_palette_open = false;
        self.create_team_dialog.workspace = self.current_workspace().unwrap_or_default();
        self.create_team_dialog.brief.clear();
        self.create_team_dialog.has_wider_project_guards = self
            .state
            .permissions
            .is_some_and(|p| p.has_wider_project_guards);
        self.create_team_dialog.open = true;
    }

    pub fn ingest_team_event(&mut self, ev: team::TeamEvent) -> bool {
        if self.state.stream_fenced {
            return false;
        }
        let Some(team) = self.team.as_mut() else {
            return false;
        };
        self.state.connection = crate::state::ConnectionStatus::Connected;
        team.apply_event(ev)
    }

    pub fn active_team_id(&self) -> Option<i64> {
        self.team.as_ref().map(|t| t.snapshot.team)
    }

    pub fn team_last_seq(&self) -> u64 {
        self.team.as_ref().map_or(0, |t| t.snapshot.last_seq)
    }

    pub fn load_path_snapshot(&mut self, snap: PathSnapshot) {
        self.address_loading = false;
        let is_member = snap.member.is_some();
        if !is_member {
            self.team = None;
        }
        self.copy_member_dialog.open = false;
        self.copy_member_dialog.error = None;
        let before = self.snapshot_marks();
        let previous_approval = self.state.external_approval().map(|(call_id, _)| call_id);
        self.state.load_path_snapshot(snap);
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

    /// Session, branch and saved layout before a snapshot replaces them.
    fn snapshot_marks(&self) -> (Option<String>, Option<String>, StageLayoutRef) {
        (
            self.state.session.as_ref().map(|s| s.uid.clone()),
            self.state.active_branch_id().map(ToOwned::to_owned),
            self.state.stage_layout_saved.clone(),
        )
    }

    /// Drops the transient state a new snapshot makes stale. Rollback reviews, preflights, the
    /// gallery and a pending reset belong to the path they were opened on. A session switch or
    /// Safe mode also ends the preview and the window fallback (section 14.4).
    fn settle_after_load(
        &mut self,
        before: (Option<String>, Option<String>, StageLayoutRef),
        previous_approval: Option<i64>,
    ) {
        let (prev_session, prev_branch, prev_saved) = before;
        let session = self.state.session.as_ref().map(|s| s.uid.clone());
        let branch = self.state.active_branch_id().map(ToOwned::to_owned);
        self.rollback = None;
        self.rollback_pending = None;
        self.rollback_retry = None;
        self.rollback_queued = None;
        self.gallery = None;
        self.reset_op = None;
        self.deferred_layout = None;
        self.drag = None;
        self.state.rollback_checking = None;
        let session_changed = prev_session != session;
        if session_changed || prev_branch != branch {
            self.set_focused_node(None);
            self.reconcile_external_approval(None);
            self.pending_deny_and_steer = None;
            self.composer.model_menu_open = false;
            self.composer.usage_popover_open = false;
            self.command_palette_open = false;
            self.shortcuts_open = false;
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
        if session_changed || self.state.safe_mode {
            self.preview = None;
            self.stage_failed = None;
            self.stage_tab = CHAT_TAB.to_owned();
        }
        if session_changed {
            self.compare = CompareView::default();
            self.state.workspace_diff = None;
            self.state.worktree_info = None;
            self.collapsed_diffs.clear();
            self.full_diffs.clear();
            self.diff_scroll_x.clear();
            self.diff_scroll_y = 0.0;
            self.bento_scroll_x = 0.0;
            self.focused_diff_line = None;
            self.last_mention = None;
            self.apply_dialog = None;
            self.archive_worktree_dialog = None;
            self.launchpad_worktree = false;
        } else if prev_branch != branch {
            if self.compare.branch_id == branch {
                self.compare.branch_id = None;
            }
            self.compare.state = None;
            self.compare.loading = None;
            self.compare.error = None;
            self.compare.scroll = VirtualListState::new();
        }
        self.apply_saved_layout_panels(&prev_saved);
    }

    /// A saved `focused` layout starts with the three panels closed (section 14.1).
    fn apply_saved_layout_panels(&mut self, prev_saved: &StageLayoutRef) {
        let focused = StageLayoutRef::Builtin {
            template_id: BuiltinStageLayout::Focused,
        };
        if self.preview.is_none()
            && self.state.stage_layout_saved == focused
            && *prev_saved != focused
        {
            self.panels.sidebar_left = false;
            self.panels.sidebar_right = false;
            self.panels.panel_bottom = false;
        }
    }

    pub fn ingest_server_event(&mut self, env: ServerEventEnvelope) {
        match &env.event {
            // The agent renamed the session: the row changes in place.
            vf_harness_proto::events::ServerEvent::DocPatch {
                session_uid,
                scope,
                value,
                ..
            } if scope == "session_meta" => {
                if let Some(title) = value.get("title").and_then(Value::as_str) {
                    let meta_rev = value.get("meta_rev").and_then(Value::as_u64).unwrap_or(0);
                    self.sessions.apply_title(session_uid, title, meta_rev);
                }
                // Every client of the session follows a switched approval mode.
                if let Some(mode) = value
                    .get("mode")
                    .and_then(|m| serde_json::from_value::<crate::state::PermissionMode>(m.clone()).ok())
                    && self.state.session.as_ref().is_some_and(|s| &s.uid == session_uid)
                    && let Some(perms) = self.state.permissions.as_mut()
                {
                    perms.mode = mode;
                }
            }
            // A run starting, waiting or ending changes the row's status and preview.
            vf_harness_proto::events::ServerEvent::RunState { phase, .. } => {
                self.sessions.stale = true;
                if *phase == RunPhase::Running && self.telemetry.run_started_ms.is_none() {
                    self.telemetry.reset_for_run(self.now_ms);
                }
            }
            vf_harness_proto::events::ServerEvent::TokenDelta { delta, .. }
            | vf_harness_proto::events::ServerEvent::ReasoningDelta { delta, .. } => {
                let approx = ((delta.len() as u64) + 3) / 4;
                self.telemetry.record_delta(approx.max(1), self.now_ms);
            }
            vf_harness_proto::events::ServerEvent::UsageUpdated {
                input_tokens,
                cache_read_tokens,
                ..
            } => {
                let inp = input_tokens.unwrap_or(0).max(1) as f32;
                let cached = cache_read_tokens.unwrap_or(0) as f32;
                let pct = ((cached / inp) * 100.0).clamp(0.0, 100.0).round() as u8;
                self.telemetry.kv_percent = Some(pct);
                self.telemetry.prefill_k = Some(inp / 1000.0);
            }
            _ => {}
        }
        let prev_saved = self.state.stage_layout_saved.clone();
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
                ..
            } => Some((session_uid.clone(), branch_id.clone(), *phase)),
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
        let was_offline = self.is_offline();
        self.state.apply_server_event(env);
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
        if let Some((sid, bid, phase)) = run_state_event
            && self.state.session.as_ref().is_some_and(|s| s.uid == sid)
        {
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
        self.finish_pending_rewind();
        if self.pending_undo_rewind.is_some() {
            let mut intents = Vec::new();
            self.finish_pending_undo_rewind(&mut intents);
            self.frame_intents.extend(intents);
        }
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
        if is_trust_patch {
            self.sync_project_declarations();
            self.enqueue_pending_trust_if_idle();
        }
        if self.state.stage_layout_saved != prev_saved {
            self.apply_saved_layout_panels(&prev_saved);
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

    pub fn handle_action_response(&mut self, resp: ActionResponse) {
        let failed_fork_msg = match &resp {
            ActionResponse::Rejected { message, .. } => Some(message.clone()),
            ActionResponse::StaleView { .. } => {
                Some("Branch changed while forking. Your draft was kept.".to_owned())
            }
            ActionResponse::Accepted { .. } => None,
        };
        self.state.handle_action_response(resp);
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
                tone: Tone::Danger,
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
            tone: Tone::Danger,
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
        let offline = matches!(
            self.state.connection,
            crate::state::ConnectionStatus::Reconnecting { .. }
                | crate::state::ConnectionStatus::LoadError { .. }
        );
        let session_uid = self.state.session.as_ref()?.uid.clone();
        if session_uid.is_empty() {
            return None;
        }
        let branch_id = self.state.active_branch_id()?.to_owned();
        if !self.composer.can_send(&session_uid, &branch_id, offline) {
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
                tone: Tone::Warning,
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
                tone: Tone::Danger,
            });
            return;
        }
        let offline = matches!(
            self.state.connection,
            crate::state::ConnectionStatus::Reconnecting { .. }
                | crate::state::ConnectionStatus::LoadError { .. }
        );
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
                tone: Tone::Warning,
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

    fn begin_fork_edit_for_node(&mut self, node_id: i64, intents: &mut Vec<ClientIntent>) -> bool {
        if self.address_loading
            || self.is_offline()
            || self.dialogs.is_open()
            || self.rollback.is_some()
            || self.approval_dialog_open
            || self.pending_fork_edit.is_some()
            || !self.state.can_fork_edit()
        {
            return false;
        }
        let Some(session_uid) = self.state.session.as_ref().map(|s| s.uid.clone()) else {
            return false;
        };
        let Some(branch_id) = self.state.active_branch_id().map(ToOwned::to_owned) else {
            return false;
        };
        if composer_route(&self.state, &branch_id) != ComposerRoute::Prompt {
            return false;
        }
        let Some(node) = self
            .state
            .active_branch_path()
            .into_iter()
            .find(|n| n.id == node_id && n.kind == NodeKind::User)
        else {
            return false;
        };
        self.composer.begin_fork_edit(
            &session_uid,
            &branch_id,
            ForkEditTarget {
                node_id: node.id,
                parent_node_id: node.parent_id,
                original_body: node.body.clone(),
            },
        );
        self.composer.focused = true;
        intents.push(ClientIntent::FocusComposer);
        true
    }

    fn settle_pending_fork_edit(
        &mut self,
        loaded_session: Option<&str>,
        loaded_branch: Option<&str>,
    ) {
        let Some(pending) = self.pending_fork_edit.take() else {
            return;
        };
        let (Some(sid), Some(bid)) = (loaded_session, loaded_branch) else {
            return;
        };
        match pending.kind {
            PendingForkEditKind::ForkParent {
                source_session,
                source_branch,
                parent_node_id,
            } => {
                let current_head = self.state.branches.get(bid).and_then(|b| b.head_node_id);
                if sid == source_session
                    && bid != source_branch
                    && current_head == Some(parent_node_id)
                    && self.state.can_fork_edit()
                {
                    self.composer
                        .clear_branch_draft(&source_session, &source_branch);
                    self.composer
                        .seed_branch_draft(sid, bid, pending.text, pending.attachments);
                    if let Some(intent) = self.submit_composer(sid, bid) {
                        self.frame_intents.push(intent);
                    }
                }
            }
            PendingForkEditKind::NewSession {
                source_session,
                source_branch,
            } => {
                if sid != source_session && self.state.nodes.is_empty() {
                    self.composer
                        .clear_branch_draft(&source_session, &source_branch);
                    self.composer
                        .seed_branch_draft(sid, bid, pending.text, pending.attachments);
                    self.composer.focused = true;
                    self.frame_intents.push(ClientIntent::FocusComposer);
                }
            }
        }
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
        self.mode = mode;
        self.theme.replay_overrides_for_mode(mode);
    }

    pub fn begin_address_load(&mut self) {
        self.address_loading = true;
        self.set_focused_node(None);
        self.deny_and_steer_binding = None;
        self.pending_deny_and_steer = None;
        self.composer.deny_and_steer_focused = false;
        self.composer.slash_completed();
        self.sync_project_declarations();
    }

    fn sync_project_theme(&mut self) {
        let overrides = self.state.plugin_registrations.values().filter_map(|reg| {
            if self.address_loading
                || self.state.safe_mode
                || reg.disabled
                || reg.needs_trust
                || reg.diagnostic.is_some()
            {
                return None;
            }
            reg.declarations
                .theme
                .as_ref()
                .map(|theme| ThemeOverrideRequest {
                    plugin_id: reg.plugin_id.clone(),
                    colors: theme.colors.clone(),
                    geometry: theme.geometry.clone(),
                })
        });
        self.theme
            .replace_project_overrides(self.mode, self.last_viewport.1, overrides);
    }

    fn sync_project_declarations(&mut self) {
        self.sync_project_theme();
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
        crate::workbench::render_workbench_frame(self, viewport_w, viewport_h, dpr)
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
                .unwrap_or_else(|| format!("Team #{}", team.snapshot.team));
            return (title, false);
        }
        let listed = self
            .state
            .session
            .as_ref()
            .and_then(|s| self.sessions.row(&s.uid))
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
        self.drawer_anim.is_active(self.now_ms, self.reduced_motion)
            || self.map_anim.is_active(self.now_ms, self.reduced_motion)
            || self.palette_anim.is_active(self.now_ms, self.reduced_motion)
            || self.pulse_anim.is_active(self.now_ms, self.reduced_motion)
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

    pub(crate) fn compute_next_timer_ms(&self) -> Option<u64> {
        let mut next = self.dialogs.next_timer_ms(self.now_ms, self.reduced_motion);
        let mut at = |d: u64| {
            next = Some(next.map_or(d, |c: u64| c.min(d)));
        };
        if let Some(refresh) = self.sessions.refresh_at {
            at(refresh.saturating_sub(self.now_ms).max(1));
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
        if let Some(d) = self.tooltip.next_timer_ms(self.now_ms, self.reduced_motion) {
            at(d);
        }
        if self.transition.is_some()
            || self.needs_rerender
            || self.interaction.is_animating()
            || self.overlays.is_animating(self.now_ms)
            || self.deck_tray.is_animating(self.now_ms)
            || self.fold.approval_collapse.is_animating(self.now_ms)
            || self.queue_tray.is_animating(self.now_ms)
            || self.fold.is_animating(self.now_ms)
            || self.tray_attachments.borrow().is_animating(self.now_ms)
            || self.viewer.is_animating(self.now_ms)
            || self.handoff_tick.is_animating(self.now_ms)
            || self.send_waits_for_upload()
            || self.streaming_reveal.is_animating()
            || (self.launchpad_transition.is_animating(self.now_ms) && !self.reduced_motion)
            || self.any_surface_anim_active()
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
        if self.preview.as_ref().is_some_and(PreviewState::is_saving) && !self.reduced_motion {
            at(50);
        }
        if let Some(t) = &self.undo_toast
            && self.now_ms < t.until_ms
        {
            at(t.until_ms.saturating_sub(self.now_ms));
        }
        if let Some(d) = &self.apply_dialog {
            let arm_at = d.opened_at_ms.saturating_add(500);
            if self.now_ms < arm_at {
                at(arm_at.saturating_sub(self.now_ms).max(1));
            }
        }
        next
    }

    /// Processes a user interaction event and returns outbound intents for transport.
    pub fn dispatch_ui_event(&mut self, event: UiEvent) -> Vec<ClientIntent> {
        let mut intents = Vec::new();
        let session_uid = self
            .state
            .session
            .as_ref()
            .map(|s| s.uid.clone())
            .unwrap_or_default();
        let branch_id = self.state.active_branch_id().unwrap_or("main").to_owned();

        if self.viewer_pointer(&event) {
            self.needs_rerender = true;
            return intents;
        }
        match event {
            UiEvent::PointerMove { x, y } => {
                if self.selection.is_dragging() {
                    self.selection.drag(x, y);
                }
                let hit = self
                    .last_frame
                    .as_ref()
                    .and_then(|frame| hit_test(&frame.hit_regions, x, y));
                let cursor = hit.map_or(CursorKind::Default, |r| r.cursor);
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
                self.hovered_turn = self.last_frame.as_ref().and_then(|frame| {
                    frame
                        .hit_regions
                        .iter()
                        .rev()
                        .find(|r| r.action == "turn:hover" && r.rect.contains(x, y))
                        .and_then(|r| r.payload.parse().ok())
                });
                if let Some((start_x, start_w)) = self.inspector_drag {
                    self.inspector_w = (start_w + start_x - x)
                        .clamp(crate::tokens::INSPECTOR_MIN_W, crate::tokens::INSPECTOR_MAX_W);
                    self.inspector_maximized = false;
                }
                let hovered_hit = hit
                    .filter(|r| r.cursor == CursorKind::Pointer)
                    .map(|r| r.id.clone());
                self.interaction.set_hovered(hovered_hit, self.now_ms);
                let over_row = hit.and_then(|r| {
                    r.id.strip_prefix("sessions:row:")
                        .or_else(|| r.id.strip_prefix("sessions:more:"))
                        .map(ToOwned::to_owned)
                });
                let over_list = self.sessions.list_rect.contains(x, y);
                self.sessions.set_hovering(over_list);
                self.sessions.hovered_row = over_row.filter(|_| over_list);
                if let Some(divider) = self.drag.clone()
                    && let Some(solve) = self.last_stage_solve.as_ref()
                {
                    let panes = solve.panes.clone();
                    let ratio_area = solve.ratio_area;
                    drag_divider(
                        &divider,
                        x,
                        &panes,
                        ratio_area,
                        &["tree", "inspector"],
                        &mut self.pane_overrides,
                    );
                }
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
                button,
            } => {
                self.tooltip.dismiss(self.now_ms);
                self.last_shift_down = shift;
                let hit = self
                    .last_frame
                    .as_ref()
                    .and_then(|f| hit_test(&f.hit_regions, x, y))
                    .cloned();
                if let Some(region) = hit {
                    self.selection.clear();
                    if region.cursor == CursorKind::Pointer {
                        self.interaction
                            .set_pressed(Some(region.id.clone()), self.now_ms);
                    }
                    self.close_transient_menus(&region.action);
                    if self.host_menu_open
                        && !self.dialogs.is_open()
                        && !region.action.starts_with("health_pop:")
                        && !region.action.starts_with("ring0:")
                    {
                        self.host_menu_open = false;
                        self.state.popover_overflow_plugin = None;
                    } else {
                        self.handle_hit_action(&region.action, &region.payload, &mut intents);
                    }
                } else {
                    if button == 0 {
                        self.selection.press(x, y, clicks.max(1).into(), shift);
                    }
                    if !self.dialogs.is_open() {
                        self.close_transient_menus("");
                        self.host_menu_open = false;
                        self.state.popover_overflow_plugin = None;
                    }
                }
            }
            UiEvent::PointerUp { .. } => {
                self.selection.release();
                self.drag = None;
                self.inspector_drag = None;
                self.interaction.set_pressed(None, self.now_ms);
            }
            // Without a move inside the window the list would stay frozen.
            UiEvent::PointerLeave => {
                self.tooltip.on_hover_change(None, None, self.now_ms);
                self.sessions.set_hovering(false);
                self.hovered_turn = None;
                self.interaction.clear_pointer(self.now_ms);
            }
            UiEvent::Wheel {
                x,
                y,
                delta_x,
                delta_y,
                delta_mode: _,
            } => {
                self.tooltip.dismiss(self.now_ms);
                let hit_info = self
                    .last_frame
                    .as_ref()
                    .and_then(|f| hit_test(&f.hit_regions, x, y))
                    .map(|r| (r.action.clone(), r.id.clone(), r.payload.clone()));
                let over = hit_info.as_ref().map_or("", |(a, _, _)| a.as_str()).to_owned();
                let in_right_drawer = matches!(
                    self.right_stage,
                    crate::inspector::RightStageMode::Changes
                        | crate::inspector::RightStageMode::MemberPeek { .. }
                ) && x >= self.last_viewport.0 - self.inspector_w;
                if over == "team:bento_scroll"
                    || (over == "team:peek" && self.last_viewport.0 < crate::tokens::NARROW_BREAKPOINT)
                {
                    let dx = if delta_x.abs() > 0.1 { delta_x } else { delta_y };
                    let count = self.team.as_ref().map_or(0, |t| t.snapshot.members.len());
                    let slots = count.min(7) + usize::from(count > 8);
                    let content_w = (slots as f32) * 160.0 + (slots.saturating_sub(1) as f32) * 8.0;
                    let max_bento = (content_w - (self.last_viewport.0 - 20.0)).max(0.0);
                    self.bento_scroll_x = (self.bento_scroll_x + dx).clamp(0.0, max_bento);
                    return intents;
                }
                if in_right_drawer && delta_x.abs() > 0.1 {
                    if let Some((_, id, payload)) = &hit_info {
                        let path = if id.starts_with("diff:line:") {
                            payload.split_once(':').map(|(p, _)| p)
                        } else if id.starts_with("diff:") {
                            Some(payload.as_str())
                        } else {
                            None
                        };
                        if let Some(p) = path {
                            let max_x = self
                                .right_stage_metrics
                                .diff_max_scroll_x
                                .get(p)
                                .copied()
                                .unwrap_or(0.0);
                            let cur = self.diff_scroll_x.get(p).copied().unwrap_or(0.0);
                            self.diff_scroll_x.insert(p.to_owned(), (cur + delta_x).clamp(0.0, max_x));
                            return intents;
                        }
                    }
                }
                if in_right_drawer && delta_y.abs() > 0.1 {
                    let max_y = self.right_stage_metrics.max_scroll_y;
                    self.diff_scroll_y = (self.diff_scroll_y + delta_y).clamp(0.0, max_y);
                    return intents;
                }
                if matches!(
                    over.as_str(),
                    "tray:attachments" | "viewer:open_draft" | "composer:remove_attachment" | "composer:retry_attachment"
                ) {
                    // The attachment row scrolls sideways. A vertical wheel moves it too.
                    let dx = if delta_x.abs() > delta_y.abs() { delta_x } else { delta_y };
                    self.tray_attachments.borrow_mut().scroll_by(dx);
                    return intents;
                }
                if matches!(over.as_str(), "composer:slash_menu" | "composer:run_slash")
                    && self.composer.slash_menu_open
                    && !self.dialogs.is_open()
                    && self.rollback.is_none()
                {
                    self.composer
                        .scroll_slash(&session_uid, &branch_id, delta_y);
                } else if let Some(d) = self.rollback.as_mut() {
                    if over == "rollback:diff_area" {
                        d.diff_scroll = (d.diff_scroll + delta_y).clamp(0.0, d.diff_max_scroll);
                    } else {
                        d.scroll_y = (d.scroll_y + delta_y).clamp(0.0, d.max_scroll_y);
                    }
                } else if let Some(g) = self.gallery.as_mut() {
                    g.scroll_y = (g.scroll_y + delta_y).clamp(0.0, g.max_scroll_y);
                } else if self.panels_state.menu.is_some() && over.starts_with("panel:") {
                    let p = &mut self.panels_state;
                    p.menu_scroll = (p.menu_scroll + delta_y).clamp(0.0, p.menu_max_scroll);
                } else if over.starts_with("compare:")
                    || self
                        .host_rects
                        .get(&HostSlot::Compare)
                        .is_some_and(|r| r.contains(x, y))
                {
                    let CompareView {
                        scroll,
                        metrics,
                        viewport_h,
                        ..
                    } = &mut self.compare;
                    scroll.scroll_by(delta_y, metrics, *viewport_h);
                } else if let Some(active) = self.dialogs.active.as_mut() {
                    active.scroll_y = (active.scroll_y + delta_y).clamp(0.0, active.max_scroll_y);
                } else if self.host_menu_open {
                    self.popover_scroll_y =
                        (self.popover_scroll_y + delta_y).clamp(0.0, self.popover_max_scroll_y);
                } else if self.sessions.list_rect.contains(x, y) {
                    self.sessions.scroll_by(delta_y);
                } else if self.queue_tray.expanded
                    && self.queue_tray.rect.is_some_and(|r| r.contains(x, y))
                {
                    self.queue_tray.scroll_by(delta_y);
                } else {
                    self.transcript_scroll.scroll_by(
                        delta_y,
                        &self.last_transcript_metrics,
                        self.last_transcript_viewport_h,
                    );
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
                if self
                    .state
                    .toast_action
                    .as_ref()
                    .is_some_and(|a| now_ms >= a.expires_at_ms)
                {
                    self.state.toast = None;
                    self.state.toast_action = None;
                }
            }
            UiEvent::ComposerInput { text } => {
                if self.state.is_read_only_member() || self.create_team_dialog.open {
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
                    if is_at {
                        self.mention_open = true;
                        self.mention_selected = 0;
                        if !session_uid.is_empty()
                            && self.last_files_query_sent.as_deref() != Some(at_query.as_str())
                        {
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
            UiEvent::ComposerFocus { focused } => {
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
                self.composer.is_composing = active;
                if !active {
                    self.run_deferred_layout(&mut intents);
                }
            }
            UiEvent::ComposerKeyDown {
                key,
                shift,
                key_code,
                is_composing,
            } => {
                if !is_composing && self.viewer.is_open() && self.viewer_key(&key) {
                    return intents;
                }
                if !is_composing && self.escape_closes_map(&key) {
                    return intents;
                }
                if self.state.is_read_only_member()
                    || self.create_team_dialog.open
                    || self.dialogs.is_open()
                    || self.rollback.is_some()
                    || self.approval_dialog_open
                {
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
                                            if item.is_dir {
                                                self.mention_open = true;
                                                let dir_q = item
                                                    .insert_text
                                                    .trim_start_matches('@')
                                                    .to_owned();
                                                if !session_uid.is_empty() {
                                                    self.last_files_query_sent =
                                                        Some(dir_q.clone());
                                                    intents.push(
                                                        ClientIntent::FetchWorkspaceFiles {
                                                            session_uid: session_uid.clone(),
                                                            query: dir_q,
                                                        },
                                                    );
                                                }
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
                        if key == "Enter" && !shift {
                            if let Some(intent) = self.submit_team_post() {
                                intents.push(intent);
                            }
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
                {
                    if self.composer.cancel_queue_edit(&session_uid, &branch_id) {
                        return intents;
                    }
                    if self.composer.cancel_fork_edit(&session_uid, &branch_id) {
                        self.composer.focused = true;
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
                    let items =
                        crate::mention_menu::build_slash_items(&self.composer, &self.state, &draft.text);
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
                        if !self.escape_twice(&mut intents) {
                            self.composer.focused = false;
                        }
                    }
                    ComposerKeyOutcome::EditLastUserMessage => {
                        // `↑` in an empty draft edits the last queued item, or else the last
                        // prompt.
                        let last_queued = self
                            .composer
                            .draft_for(&session_uid, &branch_id)
                            .queued
                            .last()
                            .map(|q| q.id.clone());
                        if let Some(id) = last_queued {
                            self.composer.edit_queued(&session_uid, &branch_id, &id);
                        } else if let Some(last_user_id) = self
                            .state
                            .active_branch_path()
                            .iter()
                            .rev()
                            .find(|n| n.kind == NodeKind::User)
                            .map(|n| n.id)
                        {
                            self.begin_fork_edit_for_node(last_user_id, &mut intents);
                        }
                    }
                    _ => {}
                }
            }
            UiEvent::ComposerPasteFiles { files } | UiEvent::StageDropFiles { files } => {
                self.composer.drop_target_active = false;
                for f in files {
                    if !session_uid.is_empty() {
                        self.composer.add_attachment(
                            &session_uid,
                            &branch_id,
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
                self.composer.drop_target_active = active;
            }
            UiEvent::ComposerAttachmentUpdated { id, state } => {
                if !session_uid.is_empty() {
                    self.composer
                        .update_attachment_state(&session_uid, &branch_id, &id, state);
                }
            }
            UiEvent::ComposerAttachmentRemoved { id } => {
                if !session_uid.is_empty() {
                    self.composer
                        .remove_attachment(&session_uid, &branch_id, &id);
                }
            }
            UiEvent::Visibility { hidden } => {
                self.page_hidden = hidden;
                self.away = None;
                self.away_busy = self.run_busy();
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
                // A host without a selectable catalog answers with no models. The snapshot's
                // list stays then.
                if !page.models.is_empty() {
                    self.state.models = page.models;
                    self.state.wired_limit_bytes = page.wired_limit_bytes;
                }
                if let Some(text) = error {
                    self.state.toast = Some(ToastMessage { text, tone: Tone::Warning });
                }
            }
            UiEvent::EphemeralInput {
                id: _,
                purpose,
                text,
            } => {
                if purpose == "palette" && self.command_palette_open {
                    let trimmed = text.trim().to_owned();
                    self.palette_query = text;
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
                }
            }
            UiEvent::EphemeralKeyDown {
                id: _,
                purpose,
                key,
                shift: _,
                mod_primary: _,
            } => {
                if purpose == "palette" && self.command_palette_open {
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
                            self.palette_anim.trigger(false, self.now_ms, self.reduced_motion);
                        }
                        "Enter" => {
                            let project_cmds = self.composer.project_commands.clone();
                            let items = crate::bridge::build_palette_items(
                                &self.state,
                                &self.sessions,
                                &project_cmds,
                                self.now_ms,
                            );
                            let matches =
                                crate::palette::filter_palette_items(&items, &self.palette_query);
                            if let Some(m) = matches.get(
                                self.command_palette_selected
                                    .min(matches.len().saturating_sub(1)),
                            ) {
                                let act = m.item.action.clone();
                                let payload = m.item.payload.clone();
                                self.command_palette_open = false;
                                self.palette_query.clear();
                                self.palette_anim.trigger(false, self.now_ms, self.reduced_motion);
                                self.handle_hit_action(&act, &payload, &mut intents);
                            }
                        }
                        _ => {}
                    }
                    self.needs_rerender = true;
                }
            }
            UiEvent::EphemeralBlur { id: _, purpose: _ } => {}
            UiEvent::SessionsLoaded { page, now_ms } => {
                let current = (!session_uid.is_empty()).then_some(session_uid.as_str());
                self.sessions.apply_page(page, now_ms, current);
                self.sessions.refresh_at = self
                    .sessions
                    .has_live_rows(current)
                    .then(|| self.now_ms.saturating_add(LIVE_REFRESH_MS));
            }
            UiEvent::SessionsStale => {
                self.sessions.stale = true;
            }
            UiEvent::SessionsFailed => {
                self.sessions.loading = false;
                self.sessions.failed = true;
                self.sessions.refresh_at = Some(self.now_ms.saturating_add(LIVE_REFRESH_MS));
            }
            UiEvent::SessionUpdated { summary } => {
                self.sessions.apply_update(summary);
            }
            UiEvent::SessionCreateFailed { message } => {
                if matches!(
                    self.pending_fork_edit.as_ref().map(|p| &p.kind),
                    Some(PendingForkEditKind::NewSession { .. })
                ) {
                    self.pending_fork_edit = None;
                }
                self.state.toast = Some(ToastMessage {
                    text: message,
                    tone: Tone::Danger,
                });
            }
            UiEvent::SessionUpdateFailed { code, message, .. } => {
                // A stale row reloads, so the next try starts from the current metadata.
                if code.as_deref() == Some("session_meta_stale") {
                    self.sessions.stale = true;
                }
                self.state.toast = Some(ToastMessage {
                    text: message,
                    tone: Tone::Danger,
                });
            }
            UiEvent::SessionTitleEdited {
                session_uid: uid,
                title,
            } => {
                self.sessions.editing = None;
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
                            tone: Tone::Default,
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
            UiEvent::SessionRuleOpFailed { message } => {
                self.state.toast = Some(ToastMessage {
                    text: message,
                    tone: Tone::Danger,
                });
                self.state.toast_action = None;
            }
        }

        intents
    }

    /// Routes a key chord and reports whether a Ring 0, Host, or Plugin shortcut matched.
    #[allow(clippy::too_many_arguments)]
    pub fn route_key_down(
        &mut self,
        mod_primary: bool,
        ctrl: bool,
        alt: bool,
        shift: bool,
        key: String,
        session_uid: &str,
        branch_id: &str,
    ) -> (bool, Vec<ClientIntent>) {
        self.route_key_down_with_repeat(
            mod_primary,
            ctrl,
            alt,
            shift,
            key,
            false,
            session_uid,
            branch_id,
        )
    }

    /// Routes a key chord with explicit `repeat` tracking for dialog and approval safeguards.
    #[allow(clippy::too_many_arguments)]
    pub fn route_key_down_with_repeat(
        &mut self,
        mod_primary: bool,
        ctrl: bool,
        alt: bool,
        shift: bool,
        key: String,
        repeat: bool,
        session_uid: &str,
        branch_id: &str,
    ) -> (bool, Vec<ClientIntent>) {
        self.route_key_down_with_input_policy(
            mod_primary,
            ctrl,
            alt,
            shift,
            key,
            repeat,
            false,
            session_uid,
            branch_id,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn route_key_down_with_input_policy(
        &mut self,
        mod_primary: bool,
        ctrl: bool,
        alt: bool,
        shift: bool,
        key: String,
        repeat: bool,
        prefer_text: bool,
        session_uid: &str,
        branch_id: &str,
    ) -> (bool, Vec<ClientIntent>) {
        if !mod_primary && !ctrl && !alt && self.viewer_key(&key) {
            return (true, Vec::new());
        }
        if self.escape_closes_map(&key) {
            return (true, Vec::new());
        }
        if self.state.is_read_only_member() {
            if key == "Escape" && (self.host_menu_open || self.shortcuts_open) {
                self.host_menu_open = false;
                self.shortcuts_open = false;
                return (true, Vec::new());
            }
            return (false, Vec::new());
        }
        let mut intents = Vec::new();
        let chord = KeyChord {
            mod_primary,
            ctrl,
            alt,
            shift,
            key: key.clone(),
        };
        let ctx = KeyContext {
            in_text_input: self.composer.focused,
            approval_dialog_open: self.dialogs.is_open()
                || self.rollback.is_some()
                || self.approval_dialog_open
                || self.state.has_pending_approval(),
            focused_tool_card: self
                .focused_node_id
                .is_some_and(|id| self.state.execs.contains_key(&id)),
        };
        if ctx.approval_dialog_open
            && mod_primary
            && shift
            && !ctrl
            && !alt
            && key == "Enter"
        {
            if repeat {
                return (true, intents);
            }
            if let Some(cid) = self.focused_node_id
                && self.card_focused_for_500ms(cid)
                && let Some(ov) = self.state.execs.get(&cid)
                && ov.session_rule.is_some()
                && let Some(approval) = &self.focused_approval
                && let Some(intent) = self.approval_intent(approval, ApprovalDecision::AllowSession)
            {
                self.fold.split_menu_for = None;
                intents.push(intent);
            }
            return (true, intents);
        }

        if matches!(
            self.key_router.route(&chord, ctx, self.state.safe_mode),
            KeyRouteResult::Reserved(ReservedAction::ToggleSafeMode)
        ) {
            let url = self.toggle_safe_mode_url();
            intents.push(ClientIntent::NavigateUrl { url });
            return (true, intents);
        }

        if let Some(phase_two) =
            self.route_phase_two_key(mod_primary, ctrl, alt, shift, &key, repeat)
        {
            intents.extend(phase_two);
            return (true, intents);
        }

        if alt
            && !mod_primary
            && !ctrl
            && !shift
            && key == "Enter"
            && !repeat
            && self.composer.focused
            && !self.composer.is_composing
            && !self.dialogs.is_open()
            && self.rollback.is_none()
            && !self.approval_dialog_open
            && self.queue_composer_draft(session_uid, branch_id)
        {
            return (true, intents);
        }

        if self.dialogs.is_open() {
            let mut next_id = || self.state.next_op_id();
            let outcome = handle_dialog_key(
                &mut self.dialogs,
                mod_primary,
                alt,
                shift,
                &key,
                repeat,
                self.now_ms,
                session_uid,
                branch_id,
                &mut next_id,
            );
            self.apply_dialog_outcome(outcome, &mut intents);
            return (true, intents);
        }

        if self.command_palette_open {
            let project_cmds = self.composer.project_commands.clone();
            let items = {
                #[cfg(feature = "visual-fixture")]
                if self.demo.active && !self.demo.palette_items.is_empty() {
                    self.demo.palette_items.clone()
                } else {
                    crate::bridge::build_palette_items(&self.state, &self.sessions, &project_cmds, self.now_ms)
                }
                #[cfg(not(feature = "visual-fixture"))]
                {
                    crate::bridge::build_palette_items(&self.state, &self.sessions, &project_cmds, self.now_ms)
                }
            };
            let matches = crate::palette::filter_palette_items(&items, &self.palette_query);
            match key.as_str() {
                "Escape" => {
                    self.command_palette_open = false;
                    #[cfg(feature = "visual-fixture")]
                    {
                        self.demo.palette_open = false;
                    }
                    self.palette_query.clear();
                    return (true, intents);
                }
                "ArrowUp" => {
                    self.command_palette_selected = self.command_palette_selected.saturating_sub(1);
                    return (true, intents);
                }
                "ArrowDown" => {
                    if !matches.is_empty() {
                        self.command_palette_selected =
                            (self.command_palette_selected + 1).min(matches.len().saturating_sub(1));
                    }
                    return (true, intents);
                }
                "Backspace" => {
                    self.palette_query.pop();
                    self.command_palette_selected = 0;
                    return (true, intents);
                }
                "Enter" if !repeat => {
                    if let Some(m) = matches.get(self.command_palette_selected.min(matches.len().saturating_sub(1))) {
                        let act = m.item.action.clone();
                        let pay = m.item.payload.clone();
                        self.command_palette_open = false;
                        #[cfg(feature = "visual-fixture")]
                        {
                            self.demo.palette_open = false;
                        }
                        self.palette_query.clear();
                        self.handle_hit_action(&act, &pay, &mut intents);
                    }
                    return (true, intents);
                }
                _ if !mod_primary && !ctrl && !alt && key.chars().count() == 1 => {
                    self.palette_query.push_str(&key);
                    self.command_palette_selected = 0;
                    return (true, intents);
                }
                _ => return (true, intents),
            }
        }
        if self.shortcuts_open {
            if key == "Escape" {
                self.shortcuts_open = false;
            }
            return (true, intents);
        }
        if self.create_team_dialog.open {
            match key.as_str() {
                "Escape" => {
                    self.create_team_dialog.open = false;
                }
                "Backspace" => {
                    self.create_team_dialog.brief.pop();
                }
                "Enter" if !repeat => {
                    if !self.create_team_dialog.brief.trim().is_empty()
                        && !self.create_team_dialog.workspace.trim().is_empty()
                    {
                        self.handle_hit_action("team:create_submit", "", &mut intents);
                    }
                }
                _ if !mod_primary && !ctrl && !alt && key.chars().count() == 1 => {
                    self.create_team_dialog.brief.push_str(&key);
                }
                _ => {}
            }
            return (true, intents);
        }
        if self.copy_member_dialog.open {
            match key.as_str() {
                "Escape" => {
                    self.copy_member_dialog.open = false;
                    self.copy_member_dialog.error = None;
                }
                "Backspace" => {
                    self.copy_member_dialog.cwd.pop();
                }
                "Enter" if !repeat => {
                    if !self.copy_member_dialog.cwd.trim().is_empty() {
                        self.handle_hit_action("member:copy_confirm", "", &mut intents);
                    }
                }
                _ if !mod_primary && !ctrl && !alt && key.chars().count() == 1 => {
                    self.copy_member_dialog.cwd.push_str(&key);
                }
                _ => {}
            }
            return (true, intents);
        }

        if !self.composer.focused
            && let Some(cid) = self.focused_node_id
            && self.state.execs.contains_key(&cid)
        {
            if key == "Tab" && !mod_primary && !ctrl && !alt {
                let items = self.card_focus_items(cid);
                if !items.is_empty() {
                    let cur = self
                        .card_focus_item
                        .and_then(|it| items.iter().position(|x| *x == it));
                    let next_idx = match cur {
                        Some(p) if shift => {
                            p.checked_sub(1).unwrap_or(items.len().saturating_sub(1))
                        }
                        Some(p) => (p + 1) % items.len(),
                        None if shift => items.len().saturating_sub(1),
                        None => 0,
                    };
                    self.card_focus_item = items.get(next_idx).copied();
                    return (true, intents);
                }
            }

            let is_enter = key == "Enter" && !mod_primary && !ctrl && !alt && !shift;
            if is_enter {
                if repeat {
                    return (true, intents);
                }
                match self.card_focus_item {
                    Some(CardFocusItem::Deny) => {
                        if let Some(approval) = &self.focused_approval
                            && let Some(intent) =
                                self.approval_intent(approval, ApprovalDecision::Deny)
                        {
                            intents.push(intent);
                            return (true, intents);
                        }
                    }
                    Some(CardFocusItem::AllowOnce) => {
                        if self.card_focused_for_500ms(cid)
                            && let Some(approval) = &self.focused_approval
                            && let Some(intent) =
                                self.approval_intent(approval, ApprovalDecision::Allow)
                        {
                            intents.push(intent);
                        }
                        return (true, intents);
                    }
                    Some(CardFocusItem::CopyFrozenArgs) => {
                        self.copy_frozen_args(cid, &mut intents);
                        return (true, intents);
                    }
                    Some(CardFocusItem::Raw) => {
                        self.toggle_raw_with_anchor(cid);
                        return (true, intents);
                    }
                    None => {}
                }
            }
        }

        let handled = match self.key_router.route(&chord, ctx, self.state.safe_mode) {
            KeyRouteResult::Reserved(ReservedAction::InterruptOrClose) => {
                if self.fold.split_menu_for.is_some() {
                    self.fold.split_menu_for = None;
                } else if self.mention_open {
                    self.mention_open = false;
                    self.mention_selected = 0;
                } else if self.command_palette_open {
                    self.command_palette_open = false;
                } else if self.shortcuts_open {
                    self.shortcuts_open = false;
                } else if self.composer.model_menu_open || self.composer.usage_popover_open {
                    self.composer.model_menu_open = false;
                    self.composer.usage_popover_open = false;
                } else if self.host_menu_open {
                    self.host_menu_open = false;
                    self.state.popover_overflow_plugin = None;
                } else if self.panels.drawer_left_open || self.panels.drawer_right_open {
                    self.panels.drawer_left_open = false;
                    self.panels.drawer_right_open = false;
                } else if let Some(intent) = self.stop_active_run(session_uid, branch_id) {
                    self.escape_stopped_ms = Some(self.now_ms);
                    self.last_escape_ms = Some(self.now_ms);
                    intents.push(intent);
                } else {
                    self.escape_twice(&mut intents);
                }
                true
            }
            KeyRouteResult::Reserved(ReservedAction::ToggleSafeMode) => true,
            KeyRouteResult::Reserved(ReservedAction::ToggleRawCard) => {
                if let Some(nid) = self.focused_node_id {
                    self.toggle_raw_with_anchor(nid);
                }
                true
            }
            KeyRouteResult::Reserved(ReservedAction::ApprovalAllowOnce) => {
                if repeat {
                    return (true, intents);
                }
                let Some(cid) = self.focused_node_id else {
                    return (true, intents);
                };
                let Some(ov) = self.state.execs.get(&cid) else {
                    return (true, intents);
                };
                let is_sandbox_fail = matches!(
                    ov.sandbox_details,
                    Some(SandboxUiDetails::SandboxFailure { .. })
                ) || ov.sandbox_failure.is_some();
                if is_sandbox_fail {
                    return (false, intents);
                }
                if !self.card_focused_for_500ms(cid) {
                    return (true, intents);
                }
                if let Some(approval) = &self.focused_approval
                    && let Some(intent) = self.approval_intent(approval, ApprovalDecision::Allow)
                {
                    intents.push(intent);
                }
                true
            }
            KeyRouteResult::Host(HostAction::FocusTree | HostAction::BranchMenu) => {
                self.focus_tree();
                true
            }
            KeyRouteResult::Host(HostAction::ToggleSidebarLeft) => {
                self.toggle_sidebar_left();
                true
            }
            KeyRouteResult::Host(HostAction::ToggleSidebarRight) => {
                self.toggle_sidebar_right();
                true
            }
            KeyRouteResult::Host(HostAction::TogglePanelBottom) => {
                self.panels.panel_bottom = !self.panels.panel_bottom;
                true
            }
            KeyRouteResult::Host(HostAction::UndoHeadMove) => {
                if let Some(t) = self
                    .undo_toast
                    .take_if(|t| t.action == "turn:undo_rewind")
                {
                    self.handle_hit_action(&t.action, &t.payload, &mut intents);
                } else if let Some(intent) = self.state.undo_last_head_move() {
                    intents.push(intent);
                }
                true
            }
            KeyRouteResult::Host(HostAction::JumpToLatest) => {
                self.transcript_scroll.follow_tail = true;
                true
            }
            KeyRouteResult::Host(HostAction::PrevUserTurn) => {
                self.step_user_turn(false);
                true
            }
            KeyRouteResult::Host(HostAction::NextUserTurn) => {
                self.step_user_turn(true);
                true
            }
            KeyRouteResult::Host(HostAction::CommandPalette) => {
                self.command_palette_open = !self.command_palette_open;
                self.command_palette_selected = 0;
                if self.command_palette_open {
                    self.shortcuts_open = false;
                    self.host_menu_open = false;
                    self.composer.model_menu_open = false;
                    self.composer.usage_popover_open = false;
                    if !self.state.skills_loaded && !session_uid.is_empty() {
                        intents.push(ClientIntent::FetchWorkspaceSkills {
                            session_uid: session_uid.to_owned(),
                        });
                    }
                }
                true
            }
            KeyRouteResult::Host(HostAction::SessionSwitcher) => {
                self.panels.sidebar_left = true;
                self.panels.drawer_left_open = true;
                true
            }
            KeyRouteResult::Host(HostAction::NewSession) => {
                let cwd = self.current_workspace().unwrap_or_default();
                intents.push(ClientIntent::NewSession { cwd });
                true
            }
            KeyRouteResult::Host(HostAction::NewTeam) => {
                self.open_create_team_dialog();
                true
            }
            KeyRouteResult::Host(HostAction::KeyboardShortcuts) => {
                self.shortcuts_open = !self.shortcuts_open;
                if self.shortcuts_open {
                    self.command_palette_open = false;
                    self.host_menu_open = false;
                    self.composer.model_menu_open = false;
                    self.composer.usage_popover_open = false;
                }
                true
            }
            KeyRouteResult::Plugin(command) => {
                if prefer_text
                    || repeat
                    || self.composer.is_composing
                    || (ctx.in_text_input && !(mod_primary || ctrl || alt))
                    || !self
                        .composer
                        .draft_for(session_uid, branch_id)
                        .text
                        .trim()
                        .is_empty()
                {
                    return (false, intents);
                }
                if let Some(intent) = self.expand_project_slash(&command, session_uid, branch_id) {
                    intents.push(intent);
                    true
                } else {
                    false
                }
            }
            KeyRouteResult::Unhandled => false,
        };
        (handled, intents)
    }

    fn card_focused_for_500ms(&self, cid: i64) -> bool {
        match self.focused_card_at_ms {
            Some((id, at_ms)) if id == cid => self.now_ms.saturating_sub(at_ms) >= 500,
            _ => false,
        }
    }

    fn card_focus_items(&self, cid: i64) -> Vec<CardFocusItem> {
        let mut out = vec![CardFocusItem::Raw];
        if let Some(ov) = self.state.execs.get(&cid) {
            let awaiting = self.state.visible_approval(cid).is_some();
            if self.state.raw_toggles.contains(&cid) && (awaiting || ov.had_approval) {
                out.push(CardFocusItem::CopyFrozenArgs);
            }
            if awaiting {
                out.push(CardFocusItem::AllowOnce);
                out.push(CardFocusItem::Deny);
            }
        }
        out
    }

    fn toggle_raw_with_anchor(&mut self, nid: i64) {
        if !self.transcript_scroll.follow_tail {
            self.transcript_scroll.anchor_id = Some(format!("tg-{nid}"));
            self.transcript_scroll.anchor_offset_in_item = 0.0;
        }
        self.set_focused_node(Some(nid));
        if !self.state.raw_toggles.insert(nid) {
            self.state.raw_toggles.remove(&nid);
        }
    }

    fn copy_frozen_args(&mut self, cid: i64, intents: &mut Vec<ClientIntent>) {
        if let Some(ov) = self.state.execs.get(&cid) {
            let text = ov
                .record
                .final_args
                .as_ref()
                .and_then(|v| serde_json::to_string_pretty(v).ok())
                .unwrap_or_else(|| "{}".to_owned());
            self.state.toast = Some(ToastMessage {
                text: "Copied frozen arguments".to_owned(),
                tone: Tone::Default,
            });
            intents.push(ClientIntent::CopyText { text });
        }
    }

    fn apply_dialog_outcome(
        &mut self,
        outcome: crate::dialogs::DialogActionOutcome,
        intents: &mut Vec<ClientIntent>,
    ) {
        if let Some(cid) = outcome.kept_denied_call_id
            && let Some(ov) = self.state.execs.get_mut(&cid)
        {
            ov.sandbox_decision = SandboxDecisionState::KeptDenied;
        }
        if let Some(cid) = outcome.allowed_once_call_id
            && let Some(ov) = self.state.execs.get_mut(&cid)
        {
            ov.sandbox_decision = SandboxDecisionState::AllowedOnce;
        }
        if let Some((op_id, pid, hash)) = outcome.trust_applying {
            self.state.pending_trust_op = Some((op_id, pid, hash));
        }
        if let Some(cancel_op) = outcome.cancelled_trust_op
            && let Some((pending_op, _, _)) = &self.state.pending_trust_op
            && pending_op == &cancel_op
        {
            self.state.pending_trust_op = None;
        }
        if let Some(ret) = outcome.restore_focus_node_id {
            self.set_focused_node(Some(ret));
        }
        intents.extend(outcome.intents);
    }

    fn step_user_turn(&mut self, forward: bool) {
        let user_ids: Vec<i64> = self
            .state
            .active_branch_path()
            .into_iter()
            .filter(|n| n.kind == NodeKind::User)
            .map(|n| n.id)
            .collect();
        if user_ids.is_empty() {
            return;
        }
        let next_id = match self
            .focused_node_id
            .and_then(|cur| user_ids.iter().position(|&id| id == cur))
        {
            Some(pos) if forward => user_ids.get((pos + 1).min(user_ids.len() - 1)).copied(),
            Some(pos) => user_ids.get(pos.saturating_sub(1)).copied(),
            None if forward => user_ids.first().copied(),
            None => user_ids.last().copied(),
        };
        if let Some(id) = next_id {
            self.set_focused_node(Some(id));
        }
    }

    /// Opening or closing a row grows the stream below it. Stop following the tail so the row
    /// the reader clicked stays where it is on screen.
    fn pin_stream_for_toggle(&mut self) {
        let scroll = &mut self.transcript_scroll;
        if scroll.follow_tail {
            scroll.follow_tail = false;
            scroll.anchor_id = Some("stream".to_owned());
            scroll.anchor_offset_in_item = scroll.scroll_y;
        }
    }

    fn handle_hit_action(&mut self, action: &str, payload: &str, intents: &mut Vec<ClientIntent>) -> bool {
        let session_uid = self
            .state
            .session
            .as_ref()
            .map(|s| s.uid.clone())
            .unwrap_or_default();
        let branch_id = self.state.active_branch_id().unwrap_or("main").to_owned();

        if action == "toast:dismiss" {
            self.state.toast = None;
            self.state.toast_action = None;
            return true;
        }
        if action == "topbar:sidebar" {
            let narrow = self.last_viewport.0 < crate::tokens::NARROW_BREAKPOINT;
            if narrow {
                self.panels.drawer_left_open = !self.panels.drawer_left_open;
            } else {
                let current = self.rail_open_override.unwrap_or_else(|| {
                    !crate::rail::should_auto_collapse_rail(
                        &self.sessions,
                        self.team.is_some() || self.is_demo_team(),
                        self.state.session.as_ref().map(|s| s.uid.as_str()),
                        self.last_viewport.0,
                    )
                });
                self.rail_open_override = Some(!current);
            }
            return true;
        }
        if action == "topbar:cmdk" {
            self.command_palette_open = !self.command_palette_open;
            self.command_palette_selected = 0;
            self.palette_query.clear();
            self.palette_anim.trigger(self.command_palette_open, self.now_ms, self.reduced_motion);
            if self.command_palette_open && !self.state.skills_loaded && !session_uid.is_empty() {
                intents.push(ClientIntent::FetchWorkspaceSkills { session_uid });
            }
            return true;
        }
        if action == "topbar:changes" {
            if !payload.is_empty() {
                let was_open = self.right_stage.is_drawer();
                self.right_stage = crate::inspector::RightStageMode::Changes;
                self.expanded_diffs.insert(payload.to_owned());
                self.collapsed_diffs.remove(payload);
                #[cfg(feature = "visual-fixture")]
                if self.demo.active {
                    self.demo.right_stage = crate::inspector::RightStageMode::Changes;
                }
                if !was_open {
                    self.drawer_anim.trigger(true, self.now_ms, self.reduced_motion);
                }
                // Scroll drawer to the selected file card
                let (_, files) = crate::bridge::build_changes(&self.state);
                let default_open = files.len() <= 3;
                let mut offset = 0.0_f32;
                for f in &files {
                    if f.path == payload {
                        break;
                    }
                    let exp = if default_open {
                        !self.collapsed_diffs.contains(&f.path)
                    } else {
                        self.expanded_diffs.contains(&f.path)
                    };
                    let rows = if exp { f.preview_lines.len().min(12) } else { 0 };
                    let bh = if rows == 0 { 0.0 } else { 8.0 + rows as f32 * 20.0 };
                    offset += 34.0 + bh + 10.0;
                }
                self.diff_scroll_y = offset;
                return true;
            }
            let next = if matches!(self.right_stage, crate::inspector::RightStageMode::Changes) {
                crate::inspector::RightStageMode::Closed
            } else {
                crate::inspector::RightStageMode::Changes
            };
            let opening = matches!(next, crate::inspector::RightStageMode::Changes);
            let was_open = self.right_stage.is_drawer();
            self.right_stage = next.clone();
            #[cfg(feature = "visual-fixture")]
            if self.demo.active {
                self.demo.right_stage = next;
            }
            // Switching tabs inside an open drawer does not slide it again.
            if opening != was_open {
                self.drawer_anim.trigger(opening, self.now_ms, self.reduced_motion);
            }
            return true;
        }
        if action == "topbar:branch" {
            let next = if matches!(self.right_stage, crate::inspector::RightStageMode::Map) {
                crate::inspector::RightStageMode::Closed
            } else {
                crate::inspector::RightStageMode::Map
            };
            let opening = matches!(next, crate::inspector::RightStageMode::Map);
            if !opening {
                self.map_pinned = false;
            }
            self.right_stage = next.clone();
            #[cfg(feature = "visual-fixture")]
            if self.demo.active {
                self.demo.right_stage = next;
            }
            self.map_anim.trigger(opening, self.now_ms, self.reduced_motion);
            return true;
        }
        if action == "palette:close" {
            self.command_palette_open = false;
            #[cfg(feature = "visual-fixture")]
            {
                self.demo.palette_open = false;
            }
            self.palette_query.clear();
            self.palette_anim.trigger(false, self.now_ms, self.reduced_motion);
            return true;
        }
        if action == "palette:slash" {
            self.command_palette_open = false;
            self.palette_query.clear();
            self.palette_anim.trigger(false, self.now_ms, self.reduced_motion);
            self.run_palette_command(payload, &session_uid, &branch_id, intents);
            return true;
        }
        if action == "inspector:close" {
            let was_map = matches!(self.right_stage, crate::inspector::RightStageMode::Map);
            self.right_stage = crate::inspector::RightStageMode::Closed;
            self.inspector_maximized = false;
            #[cfg(feature = "visual-fixture")]
            if self.demo.active {
                self.demo.right_stage = crate::inspector::RightStageMode::Closed;
            }
            if was_map {
                self.map_anim.trigger(false, self.now_ms, self.reduced_motion);
            } else {
                self.drawer_anim.trigger(false, self.now_ms, self.reduced_motion);
            }
            return true;
        }
        if action == "inspector:maximize" {
            self.inspector_maximized = !self.inspector_maximized;
            return true;
        }
        if action == "inspector:tab" {
            let Some(next) = crate::inspector::RightStageMode::from_tab(payload) else {
                return true;
            };
            let opening = !self.right_stage.is_drawer();
            self.right_stage = next.clone();
            #[cfg(feature = "visual-fixture")]
            if self.demo.active {
                self.demo.right_stage = next;
            }
            if opening {
                self.drawer_anim.trigger(true, self.now_ms, self.reduced_motion);
            }
            return true;
        }
        if action == "team:peek" {
            let next = crate::inspector::RightStageMode::MemberPeek {
                session_uid: payload.to_owned(),
            };
            self.right_stage = next.clone();
            self.diff_scroll_y = 0.0;
            #[cfg(feature = "visual-fixture")]
            if self.demo.active {
                self.demo.right_stage = next;
                return true;
            }
            if !payload.is_empty() {
                intents.push(ClientIntent::LoadMemberPeek {
                    session_uid: payload.to_owned(),
                });
            }
            return true;
        }
        if action == "diff:toggle_file" {
            let (_, files) = crate::bridge::build_changes(&self.state);
            let default_open = files.len() <= 3;
            if default_open {
                if !self.collapsed_diffs.insert(payload.to_owned()) {
                    self.collapsed_diffs.remove(payload);
                }
            } else if !self.expanded_diffs.insert(payload.to_owned()) {
                self.expanded_diffs.remove(payload);
            }
            return true;
        }
        if action == "diff:expand" {
            if !self.full_diffs.insert(payload.to_owned()) {
                self.full_diffs.remove(payload);
            }
            return true;
        }
        if action == "diff:mention_file" {
            self.insert_mention(payload, None, false, intents);
            return true;
        }
        if action == "diff:mention_line" {
            if let Some((path, line_s)) = payload.rsplit_once(':')
                && let Ok(line_no) = line_s.parse::<usize>()
            {
                self.insert_mention(path, Some(line_no), self.last_shift_down, intents);
            }
            return true;
        }
        if action == "composer:set_handoff" {
            // The preset goes to the kernel. An idle branch shows the new line at once, and a
            // running one shows it as pending until its next safe step.
            if let Ok(pct) = payload.parse::<u8>()
                && let Some(intent) = self.state.set_context_limits(crate::state::PathContextLimits {
                    ratio: Some(pct),
                    ..Default::default()
                })
            {
                let running = self.state.active_branch_id().is_some_and(|b| self.state.active_runs.contains_key(b));
                if !running && let Some(ctx) = self.state.context.as_mut() {
                    ctx.ratio = pct;
                    if let Some(win) = ctx.window {
                        ctx.effective = Some((win * u64::from(pct)) / 100);
                    }
                }
                intents.push(intent);
            }
            return true;
        }
        if action == "launchpad:slash" {
            self.composer.set_draft_text(&session_uid, &branch_id, payload.to_owned());
            return true;
        }
        if action == "launchpad:review_modified" {
            self.right_stage = crate::inspector::RightStageMode::Changes;
            return true;
        }
        if action == "pulse:jump_approval" {
            self.transcript_scroll.scroll_by(
                1e9,
                &self.last_transcript_metrics,
                self.last_transcript_viewport_h,
            );
            return true;
        }
        if action == "member:back_to_team" {
            let team_id = payload
                .parse::<i64>()
                .ok()
                .or_else(|| self.state.member_view.as_ref().and_then(|m| m.team_id))
                .or_else(|| self.team.as_ref().map(|t| t.snapshot.team));
            self.copy_member_dialog.open = false;
            self.copy_member_dialog.error = None;
            self.state.close_member_view();
            if let Some(team_id) = team_id {
                intents.push(ClientIntent::OpenTeam { team_id });
            }
            return true;
        }
        if action == "member:open_copy_dialog" {
            if let Some(meta) = self.state.member_view.as_ref()
                && let Some(node_id) = self
                    .focused_node_id
                    .or_else(|| self.state.active_branch().and_then(|b| b.head_node_id))
            {
                let cwd = self.current_workspace().unwrap_or_default();
                self.copy_member_dialog = member::CopyMemberPathDialogState {
                    open: true,
                    session_uid: meta.session_uid.clone(),
                    branch_id: self.state.active_branch_id().unwrap_or("main").to_owned(),
                    member_name: meta.name.clone(),
                    node_id,
                    cwd,
                    error: None,
                };
            }
            return true;
        }
        if action == "member:copy_cwd_focus" {
            return true;
        }
        if action == "member:copy_cancel" {
            self.copy_member_dialog.open = false;
            self.copy_member_dialog.error = None;
            return true;
        }
        if action == "member:copy_confirm" {
            if self.copy_member_dialog.open {
                let cwd = self.copy_member_dialog.cwd.trim().to_owned();
                if cwd.is_empty() {
                    self.copy_member_dialog.error = Some("Workspace path is required.".to_owned());
                    return true;
                }
                let op_id = self.state.next_op_id();
                let dlg = &self.copy_member_dialog;
                intents.push(ClientIntent::CopyPath {
                    session_uid: dlg.session_uid.clone(),
                    branch_id: dlg.branch_id.clone(),
                    op_id,
                    node: dlg.node_id,
                    cwd,
                });
                self.copy_member_dialog.error = None;
            }
            return true;
        }
        if action == "team:load_patch" {
            if let Some(team) = self.team.as_mut()
                && !payload.is_empty()
            {
                let team_id = team.snapshot.team;
                team.selected_patch_member = Some(payload.to_owned());
                team.selected_patch_text = None;
                team.selected_patch_error = None;
                intents.push(ClientIntent::LoadMemberPatch {
                    team_id,
                    session_uid: payload.to_owned(),
                });
            }
            return true;
        }
        if action == "team:toggle_recipient" {
            if let Some(team) = self.team.as_mut() {
                team.toggle_recipient(payload);
            }
            return true;
        }
        if action == "team:tab" {
            if let Some(team) = self.team.as_mut() {
                team.active_tab = match payload {
                    "activity" => team::TeamSidebarTab::Activity,
                    "changes" => team::TeamSidebarTab::Changes,
                    _ => team::TeamSidebarTab::Members,
                };
            }
            return true;
        }
        if action == "team:open_member" {
            if let Some(team) = self.team.as_ref()
                && let Some(m) = team.snapshot.members.iter().find(|m| m.session == payload)
            {
                let status = m
                    .run
                    .as_ref()
                    .map(|r| r.status.clone())
                    .unwrap_or_else(|| m.status.clone());
                self.state.open_member_view(crate::state::MemberDetailMeta {
                    team_id: Some(team.snapshot.team),
                    team_name: team.snapshot.name.clone(),
                    session_uid: m.session.clone(),
                    name: m.name.clone(),
                    lead: m.lead,
                    status,
                });
                intents.push(ClientIntent::OpenMember {
                    team_id: team.snapshot.team,
                    session_uid: m.session.clone(),
                });
            }
            return true;
        }
        if action == "ring0:open_create_team" || action == "team:open_create" {
            self.open_create_team_dialog();
            return true;
        }
        if action == "team:create_brief_focus" {
            return true;
        }
        if action == "team:create_preset" {
            if let Some(preset) = team::TeamPresetOption::from_str_opt(payload) {
                self.create_team_dialog.preset = preset;
            }
            return true;
        }
        if action == "team:create_cancel" {
            self.create_team_dialog.open = false;
            return true;
        }
        if action == "team:create_submit" {
            let workspace = self.create_team_dialog.workspace.trim().to_owned();
            let brief = self.create_team_dialog.brief.trim().to_owned();
            if workspace.is_empty() || brief.is_empty() {
                return true;
            }
            let op_id = self.state.next_op_id();
            let preset = self.create_team_dialog.preset.to_proto();
            self.create_team_dialog.open = false;
            intents.push(ClientIntent::CreateTeam {
                op_id,
                workspace,
                preset,
                brief,
            });
            return true;
        }
        if action == "team:reply_to" {
            if let Ok(msg_id) = payload.parse::<i64>()
                && let Some(team) = self.team.as_mut()
            {
                let sender = team
                    .snapshot
                    .main
                    .iter()
                    .find_map(|e| match e {
                        team::TeamMainEntry::Post(p) if p.message == msg_id => Some(
                            p.from
                                .as_deref()
                                .map(|sid| team.member_name(sid).to_owned())
                                .unwrap_or_else(|| "You".to_owned()),
                        ),
                        _ => None,
                    })
                    .unwrap_or_else(|| format!("#{msg_id}"));
                team.reply_to = Some((msg_id, sender));
                self.composer.focused = true;
                intents.push(ClientIntent::FocusComposer);
            }
            return true;
        }
        if action == "team:cancel_reply" {
            if let Some(team) = self.team.as_mut() {
                team.reply_to = None;
            }
            return true;
        }
        if action == "team:toggle_external_inbox" {
            if let Some(team) = self.team.as_mut() {
                let enabled = payload == "on";
                team.snapshot.receive_external = enabled;
                intents.push(ClientIntent::SetTeamExternalInbox {
                    team_id: team.snapshot.team,
                    enabled,
                });
            }
            return true;
        }
        if action == "team:stop_member" {
            if let Some(team) = self.team.as_ref()
                && let Some(target) = team.stop_target_for_member(payload)
            {
                intents.push(ClientIntent::StopTeamMembers {
                    team_id: team.snapshot.team,
                    targets: vec![target],
                });
            }
            return true;
        }
        if action == "team:stop_all" {
            if let Some(team) = self.team.as_ref() {
                let targets = team.active_local_stop_targets();
                if !targets.is_empty() {
                    intents.push(ClientIntent::StopTeamMembers {
                        team_id: team.snapshot.team,
                        targets,
                    });
                }
            }
            return true;
        }
        if self.state.is_read_only_member() && member::MemberView::is_blocked_action(action) {
            return true;
        }

        if self.rollback.is_some() {
            if action.starts_with("rollback:") {
                self.handle_phase_two_hit(action, payload, intents);
                return true;
            }
            if !action.starts_with("ring0:") {
                return true;
            }
        }
        if self.dialogs.is_open() && !action.starts_with("dialog:") && !action.starts_with("ring0:")
        {
            return true;
        }
        if self.handle_phase_two_hit(action, payload, intents) {
            return true;
        }

        match action {
            "dialog:scrim" | "dialog:noop" | "health_pop:noop" => {}
            "dialog:safe" => {
                let mut next_id = || self.state.next_op_id();
                let outcome = trigger_safe_action(
                    &mut self.dialogs,
                    self.now_ms,
                    &session_uid,
                    &branch_id,
                    &mut next_id,
                );
                self.apply_dialog_outcome(outcome, intents);
            }
            "dialog:approve" => {
                let mut next_id = || self.state.next_op_id();
                let outcome = trigger_approve_action(
                    &mut self.dialogs,
                    self.now_ms,
                    &session_uid,
                    &branch_id,
                    &mut next_id,
                );
                self.apply_dialog_outcome(outcome, intents);
            }
            "dialog:copy_hash" => {
                if let Some(active) = self.dialogs.active.as_mut()
                    && let QueuedSecurityDialog::Trust(t) = &active.payload
                {
                    intents.push(ClientIntent::CopyText {
                        text: t.req.content_hash.clone(),
                    });
                    active.copied_until_ms = Some(self.now_ms.saturating_add(1500));
                }
            }
            "dialog:toggle_perms" => {
                if let Some(active) = self.dialogs.active.as_mut()
                    && let QueuedSecurityDialog::Trust(t) = &mut active.payload
                {
                    t.show_all_permissions = !t.show_all_permissions;
                }
            }
            "dialog:toggle_checkbox" => {
                if let Some(active) = self.dialogs.active.as_mut()
                    && let QueuedSecurityDialog::Elevation(el) = &mut active.payload
                {
                    el.checkbox_checked = !el.checkbox_checked;
                }
            }
            "view:set_local" => {
                if let Ok(v) = serde_json::from_str::<Value>(payload)
                    && let (Some(inst), Some(key), Some(val)) = (
                        v.get("instance").and_then(Value::as_str),
                        v.get("key").and_then(Value::as_str),
                        v.get("value").cloned(),
                    )
                {
                    self.state.set_local_value(inst, key, val);
                }
            }
            "view:toggle_local" => {
                if let Ok(v) = serde_json::from_str::<Value>(payload)
                    && let (Some(inst), Some(key)) = (
                        v.get("instance").and_then(Value::as_str),
                        v.get("key").and_then(Value::as_str),
                    )
                {
                    let def = v.get("default").and_then(Value::as_bool).unwrap_or(false);
                    self.state.toggle_local_bool(inst, key, def);
                    if let Some(idx) = v.get("action_idx").and_then(Value::as_u64)
                        && let Some(act) = self.last_actions.get(idx as usize).cloned()
                    {
                        self.activate_view_action(act, intents);
                    }
                }
            }
            "view:cycle_select" => {
                if let Ok(v) = serde_json::from_str::<Value>(payload)
                    && let (Some(inst), Some(key), Some(next_val)) = (
                        v.get("instance").and_then(Value::as_str),
                        v.get("key").and_then(Value::as_str),
                        v.get("next_value").cloned(),
                    )
                {
                    self.state.set_local_value(inst, key, next_val);
                    if let Some(idx) = v.get("action_idx").and_then(Value::as_u64)
                        && let Some(act) = self.last_actions.get(idx as usize).cloned()
                    {
                        self.activate_view_action(act, intents);
                    }
                }
            }
            "view:focus_input" => {
                if let Ok(v) = serde_json::from_str::<Value>(payload)
                    && let Some(inst) = v.get("instance").and_then(Value::as_str)
                {
                    self.state.toast = Some(ToastMessage {
                        text: format!("Focused input {inst}"),
                        tone: Tone::Default,
                    });
                }
            }
            "view:button" => {
                if let Ok(idx) = payload.parse::<usize>()
                    && let Some(act) = self.last_actions.get(idx).cloned()
                {
                    self.activate_view_action(act, intents);
                }
            }
            "card:focus" => {
                if let Ok(cid) = payload.parse::<i64>() {
                    self.set_focused_node(Some(cid));
                }
            }
            "card:toggle_raw" => {
                if let Ok(nid) = payload.parse::<i64>() {
                    self.toggle_raw_with_anchor(nid);
                }
            }
            "card:copy_frozen_args" => {
                if let Ok(cid) = payload.parse::<i64>() {
                    self.set_focused_node(Some(cid));
                    self.copy_frozen_args(cid, intents);
                }
            }
            "card:toggle_sandbox_details" => {
                if let Ok(cid) = payload.parse::<i64>() {
                    self.set_focused_node(Some(cid));
                    if !self.state.sandbox_details_open.insert(cid) {
                        self.state.sandbox_details_open.remove(&cid);
                    }
                }
            }
            "card:toggle_all_denials" => {
                if let Ok(cid) = payload.parse::<i64>() {
                    self.set_focused_node(Some(cid));
                    if !self.state.sandbox_all_denials_open.insert(cid) {
                        self.state.sandbox_all_denials_open.remove(&cid);
                    }
                }
            }
            "sandbox:copy_details" => {
                if let Ok(cid) = payload.parse::<i64>()
                    && let Some(ov) = self.state.execs.get(&cid)
                    && let Some(SandboxUiDetails::PolicyDenied {
                        policy, denials, ..
                    }) = &ov.sandbox_details
                {
                    let mut lines = vec![format!("{} ({})", ov.tool_name, denials.len())];
                    for d in denials {
                        let op = d.access.as_deref().unwrap_or(d.denied_op.as_str());
                        let tgt = d
                            .target_hint
                            .as_deref()
                            .map(|t| abbreviate_home(t, Some(policy)))
                            .unwrap_or_else(|| "-".to_owned());
                        lines.push(format!("{op}: {tgt} ({})", d.stderr_excerpt));
                    }
                    self.state.toast = Some(ToastMessage {
                        text: "Copied sandbox details".to_owned(),
                        tone: Tone::Default,
                    });
                    intents.push(ClientIntent::CopyText {
                        text: lines.join("\n"),
                    });
                }
            }
            "sandbox:keep_denied" => {
                if let Ok(cid) = payload.parse::<i64>()
                    && let Some(ov) = self.state.execs.get_mut(&cid)
                {
                    ov.sandbox_decision = SandboxDecisionState::KeptDenied;
                    let op_id = self.state.next_op_id();
                    intents.push(ClientIntent::SandboxKeepDenied {
                        session_uid,
                        branch_id,
                        call_node_id: cid,
                        op_id,
                    });
                }
            }
            "sandbox:open_elevation" => {
                if let Ok(cid) = payload.parse::<i64>()
                    && let Some(ov) = self.state.execs.get(&cid)
                    && let Some(SandboxUiDetails::PolicyDenied {
                        policy,
                        denials,
                        grant: Some(grant),
                    }) = &ov.sandbox_details
                    && grant_allows_elevation(policy, denials, Some(grant))
                {
                    let cmd = ov
                        .ui_details
                        .get("command")
                        .or_else(|| ov.ui_details.get("path"))
                        .and_then(Value::as_str)
                        .unwrap_or(ov.tool_name.as_str())
                        .to_owned();
                    self.dialogs.enqueue_elevation(
                        ElevationRequest {
                            call_node_id: cid,
                            tool_name: ov.tool_name.clone(),
                            command_or_arg: cmd,
                            policy: policy.clone(),
                            denials: denials.clone(),
                            grant: grant.clone(),
                        },
                        self.now_ms,
                        self.focused_node_id,
                    );
                }
            }
            "transcript:fork_prev" | "transcript:fork_next" => {
                if let Ok(nid) = payload.parse::<i64>()
                    && let Some((pos, _, siblings)) = self.state.inline_fork_info(nid)
                {
                    let cur_idx = pos.saturating_sub(1);
                    let target_idx = if action == "transcript:fork_prev" {
                        cur_idx
                            .checked_sub(1)
                            .unwrap_or_else(|| siblings.len().saturating_sub(1))
                    } else {
                        (cur_idx + 1) % siblings.len()
                    };
                    if let Some(&target_nid) = siblings.get(target_idx)
                        && let Some(intent) = self.state.checkout_branch_containing_node(target_nid)
                    {
                        intents.push(intent);
                    }
                }
            }
            "tree:compare" | "compare:open" => {
                self.open_compare_branch(payload);
            }
            "tree:checkout" => {
                if let Some(intent) = self.state.checkout_branch(payload) {
                    intents.push(intent);
                }
            }
            "tree:fork" => {
                let target = payload
                    .parse::<i64>()
                    .ok()
                    .or_else(|| self.state.active_branch().and_then(|b| b.head_node_id));
                if let Some(nid) = target
                    && let Some(intent) = self.state.fork_at_node(nid)
                {
                    intents.push(intent);
                }
            }
            "parallel:adopt" => {
                if let Ok(v) = serde_json::from_str::<Value>(payload)
                    && let (Some(cid), Some(src)) = (
                        v.get("call_node_id").and_then(Value::as_i64),
                        v.get("source_branch").and_then(Value::as_str),
                    )
                    && let Some(intent) = self.state.adopt_receipt(cid, src)
                {
                    intents.push(intent);
                }
            }
            "parallel:run_here" => {
                if let Ok(cid) = payload.parse::<i64>()
                    && !self.state.is_read_only_unknown(cid)
                {
                    let op_id = self.state.next_op_id();
                    intents.push(ClientIntent::RunToolHere {
                        session_uid,
                        branch_id,
                        call_node_id: cid,
                        op_id,
                    });
                }
            }
            "parallel:skip" => {
                if let Ok(cid) = payload.parse::<i64>()
                    && !self.state.is_read_only_unknown(cid)
                {
                    let op_id = self.state.next_op_id();
                    intents.push(ClientIntent::MarkToolSkipped {
                        session_uid,
                        branch_id,
                        call_node_id: cid,
                        op_id,
                    });
                }
            }
            "exec:mark_done" | "exec:run_again" => {
                if let Ok(cid) = payload.parse::<i64>()
                    && !self.state.is_read_only_unknown(cid)
                {
                    let op_id = self.state.next_op_id();
                    intents.push(ClientIntent::ResolveUnknownExec {
                        session_uid,
                        branch_id,
                        call_node_id: cid,
                        mark_done: action == "exec:mark_done",
                        op_id,
                    });
                }
            }
            "exec:approve" | "exec:deny" => {
                let decision = if action == "exec:approve" {
                    ApprovalDecision::Allow
                } else {
                    ApprovalDecision::Deny
                };
                if let Some((call_id, fingerprint)) = payload.split_once(':')
                    && let Ok(call_node_id) = call_id.parse::<i64>()
                    && let Some(approval) = self.state.visible_approval(call_node_id)
                    && approval.fingerprint == fingerprint
                    && let Some(intent) = self.approval_intent(approval, decision)
                {
                    intents.push(intent);
                }
            }
            "composer:send" => {
                if self.active_team_draft_key().is_some() {
                    if let Some(intent) = self.submit_team_post() {
                        intents.push(intent);
                    }
                } else if self
                    .composer
                    .draft_for(&session_uid, &branch_id)
                    .editing_queue_id
                    .is_some()
                {
                    self.queue_composer_draft(&session_uid, &branch_id);
                } else if let Some(intent) = self.submit_or_expand_slash(&session_uid, &branch_id) {
                    intents.push(intent);
                }
            }
            "composer:deny_and_steer" => {
                self.trigger_deny_and_steer(intents);
            }
            "composer:cancel_fork_edit" => {
                self.composer.cancel_fork_edit(&session_uid, &branch_id);
            }
            "composer:toggle_model_menu" => {
                self.composer.model_menu_open = !self.composer.model_menu_open;
                if self.composer.model_menu_open {
                    self.composer.usage_popover_open = false;
                    self.composer.slash_completed();
                }
            }
            "composer:toggle_usage_popover" => {
                self.composer.usage_popover_open = !self.composer.usage_popover_open;
                if self.composer.usage_popover_open {
                    self.composer.model_menu_open = false;
                    if let Some(intent) = self.probe_context_cache_intent(false) {
                        intents.push(intent);
                    }
                }
            }
            "composer:set_context_ratio" => {
                if let Ok(ratio) = payload.parse::<u8>()
                    && let Some(intent) =
                        self.state
                            .set_context_limits(crate::state::PathContextLimits {
                                ratio: Some(ratio),
                                ..Default::default()
                            })
                {
                    intents.push(intent);
                }
            }
            "composer:handoff" => {
                if let Some(intent) = self.state.request_handoff() {
                    self.composer.usage_popover_open = false;
                    intents.push(intent);
                }
            }
            "composer:select_model" => {
                if let Some(intent) = self.state.select_model(payload.to_owned(), None) {
                    self.composer.model_menu_open = false;
                    intents.push(intent);
                }
            }
            "composer:select_effort" => {
                let model = self
                    .state
                    .model_selection
                    .as_ref()
                    .map(|s| s.model.clone())
                    .unwrap_or_else(|| self.composer.selected_model.clone());
                if let Some(intent) = self.state.select_model(model, Some(payload.to_owned())) {
                    self.composer.model_menu_open = false;
                    intents.push(intent);
                }
            }
            "palette:close" => {
                self.command_palette_open = false;
            }
            "palette:run" => {
                self.command_palette_open = false;
                self.run_palette_command(payload, &session_uid, &branch_id, intents);
            }
            "shortcuts:close" => {
                self.shortcuts_open = false;
            }
            "composer:queue" => {
                self.queue_composer_draft(&session_uid, &branch_id);
            }
            "composer:queue_steer" => {
                if let Some(intent) = self.steer_queued_now(&session_uid, &branch_id, payload) {
                    intents.push(intent);
                }
            }
            "composer:queue_send_now" => {
                if let Some(intent) = self.send_queued_now(&session_uid, &branch_id, payload) {
                    intents.push(intent);
                }
            }
            "composer:queue_edit" => {
                if self.composer.edit_queued(&session_uid, &branch_id, payload) {
                    self.composer.focused = true;
                    intents.push(ClientIntent::FocusComposer);
                }
            }
            "composer:queue_delete" => {
                if let Some((index, item)) =
                    self.composer
                        .delete_queued(&session_uid, &branch_id, payload)
                {
                    self.queue_tray.note_deleted(payload);
                    self.queue_undo = Some((session_uid.clone(), branch_id.clone(), index, item));
                    self.state.toast = None;
                    self.undo_toast = Some(UndoToast {
                        text: "Removed".to_owned(),
                        action_label: "Undo".to_owned(),
                        action: "composer:queue_restore".to_owned(),
                        payload: payload.to_owned(),
                        until_ms: self.now_ms.saturating_add(UNDO_TOAST_MS),
                        tone: Tone::Default,
                    });
                }
            }
            "composer:queue_restore" => {
                if let Some((sid, bid, index, item)) = self.queue_undo.take() {
                    self.composer.restore_queued(&sid, &bid, index, item);
                }
            }
            "composer:queue_expand" => {
                self.queue_tray.expanded = true;
            }
            "composer:queue_collapse" => {
                self.queue_tray.expanded = false;
                self.queue_tray.scroll_y = 0.0;
            }
            "queue:focus" => {
                self.queue_tray.focused = if self.queue_tray.focused.as_deref() == Some(payload) {
                    None
                } else {
                    Some(payload.to_owned())
                };
            }
            "composer:stop" => {
                if let Some(intent) = self.stop_active_run(&session_uid, &branch_id) {
                    intents.push(intent);
                }
            }
            "composer:inspect" => {
                if !session_uid.is_empty() && !payload.is_empty() {
                    intents.push(ClientIntent::CheckoutBranch {
                        session_uid,
                        branch_id: payload.to_owned(),
                    });
                }
            }
            "composer:pick_attachments" => {
                let offline = matches!(
                    self.state.connection,
                    crate::state::ConnectionStatus::Reconnecting { .. }
                        | crate::state::ConnectionStatus::LoadError { .. }
                );
                if !offline && !session_uid.is_empty() {
                    intents.push(ClientIntent::PickAttachments);
                }
            }
            "composer:perm_menu_noop" => {}
            "perm:revoke" => {
                if !session_uid.is_empty()
                    && !payload.is_empty()
                {
                    let label = self
                        .state
                        .session_rules
                        .iter()
                        .find(|r| r.id == payload)
                        .map(|r| r.label.clone())
                        .unwrap_or_else(|| payload.to_owned());
                    intents.push(ClientIntent::RevokeSessionRule {
                        session_uid,
                        rule_id: payload.to_owned(),
                        label,
                    });
                }
            }
            "perm:restore" => {
                if !session_uid.is_empty() && !payload.is_empty() {
                    intents.push(ClientIntent::RestoreSessionRule {
                        session_uid,
                        rule_id: payload.to_owned(),
                    });
                }
            }
            "mention:select" => {
                if !session_uid.is_empty() {
                    let (draft_sid, draft_bid) = self
                        .active_team_draft_key()
                        .map_or_else(|| (session_uid.clone(), branch_id.clone()), |k| (k, "main".to_owned()));
                    let draft = self.composer.draft_for(&draft_sid, &draft_bid);
                    let next_text = if let Some((at_idx, _)) =
                        crate::mention_menu::active_at_token(&draft.text)
                    {
                        let prefix = draft.text.get(..at_idx).unwrap_or("");
                        format!("{prefix}{payload}")
                    } else {
                        format!("{}{payload}", draft.text)
                    };
                    self.composer.set_draft_text(&draft_sid, &draft_bid, next_text);
                    self.mention_selected = 0;
                    if payload.ends_with('/') {
                        self.mention_open = true;
                        let dir_q = payload.trim_start_matches('@').to_owned();
                        self.last_files_query_sent = Some(dir_q.clone());
                        intents.push(ClientIntent::FetchWorkspaceFiles {
                            session_uid,
                            query: dir_q,
                        });
                    } else {
                        self.mention_open = false;
                    }
                    self.composer.focused = true;
                    intents.push(ClientIntent::FocusComposer);
                }
            }
            "mention:select_skill" => {
                if !session_uid.is_empty() {
                    let (draft_sid, draft_bid) = self
                        .active_team_draft_key()
                        .map_or_else(|| (session_uid.clone(), branch_id.clone()), |k| (k, "main".to_owned()));
                    let existing = self.composer.draft_for(&draft_sid, &draft_bid).text;
                    let trimmed = existing.trim_start();
                    let next_text = if !trimmed.is_empty() && !trimmed.starts_with('/') {
                        let prefix = if payload.ends_with(' ') {
                            payload.to_owned()
                        } else {
                            format!("{payload} ")
                        };
                        format!("{prefix}{trimmed}")
                    } else {
                        payload.to_owned()
                    };
                    self.composer.set_draft_text(&draft_sid, &draft_bid, next_text);
                    self.composer.slash_completed();
                    self.composer.focused = true;
                    intents.push(ClientIntent::FocusComposer);
                }
            }
            "composer:insert_mention" => {
                if !session_uid.is_empty() {
                    let (draft_sid, draft_bid) = self
                        .active_team_draft_key()
                        .map_or_else(|| (session_uid.clone(), branch_id.clone()), |k| (k, "main".to_owned()));
                    let draft = self.composer.draft_for(&draft_sid, &draft_bid);
                    let sep = if draft.text.is_empty() || draft.text.ends_with(char::is_whitespace) {
                        ""
                    } else {
                        " "
                    };
                    let suffix = if payload.ends_with(' ') || payload.ends_with('/') { "" } else { " " };
                    let next_text = format!("{}{sep}{payload}{suffix}", draft.text);
                    self.composer.set_draft_text(&draft_sid, &draft_bid, next_text);
                    self.composer.focused = true;
                    intents.push(ClientIntent::FocusComposer);
                }
            }
            "composer:run_slash" => {
                let draft = self.composer.draft_for(&session_uid, &branch_id);
                if self.composer.slash_menu_open
                    && self
                        .composer
                        .filtered_slash_commands(&draft.text)
                        .iter()
                        .any(|item| item.action == payload)
                {
                    self.execute_slash_command(payload, &session_uid, &branch_id, intents);
                }
            }
            "composer:remove_attachment" => {
                if !session_uid.is_empty() {
                    self.composer
                        .remove_attachment(&session_uid, &branch_id, payload);
                }
            }
            "ring0:branch_menu" => {
                self.focus_tree();
            }
            "ring0:toggle_host_menu" => {
                self.host_menu_open = !self.host_menu_open;
                self.popover_scroll_y = 0.0;
                if !self.host_menu_open {
                    self.state.popover_overflow_plugin = None;
                }
            }
            "ring0:toggle_sidebar" => self.toggle_sidebar_left(),
            "sessions:noop" => {}
            "sessions:new_menu" => {
                self.sessions_new_menu_open = !self.sessions_new_menu_open;
            }
            "sessions:new" => {
                self.sessions_new_menu_open = false;
                let cwd = self
                    .sessions
                    .row(&session_uid)
                    .map_or_else(|| ".".to_owned(), |row| row.workspace.clone());
                intents.push(ClientIntent::NewSession { cwd });
            }
            "sessions:open" => {
                self.sessions.menu = None;
                self.sessions_new_menu_open = false;
                if let Some(team_id) = self
                    .sessions
                    .row(payload)
                    .and_then(|row| row.team.as_ref())
                    .map(|t| t.id)
                {
                    if let Some(row) = self.sessions.row(payload) {
                        self.sessions.seen.insert(row.uid.clone(), row.updated_ms);
                    }
                    intents.push(ClientIntent::OpenTeam { team_id });
                } else if payload != session_uid || self.team.is_some() {
                    if !session_uid.is_empty() {
                        self.sessions
                            .branch_of
                            .insert(session_uid.clone(), branch_id.clone());
                    }
                    if let Some(row) = self.sessions.row(payload) {
                        self.sessions.seen.insert(row.uid.clone(), row.updated_ms);
                    }
                    let branch = self
                        .sessions
                        .branch_of
                        .get(payload)
                        .cloned()
                        .unwrap_or_else(|| "main".to_owned());
                    intents.push(ClientIntent::CheckoutBranch {
                        session_uid: payload.to_owned(),
                        branch_id: branch,
                    });
                }
            }
            "sessions:menu" => {
                self.sessions.menu = if self.sessions.menu.as_deref() == Some(payload) {
                    None
                } else {
                    Some(payload.to_owned())
                };
            }
            "sessions:rename" => {
                self.sessions.menu = None;
                let rect = self
                    .sessions
                    .row_rects
                    .iter()
                    .find(|(uid, _)| uid == payload)
                    .map(|(_, r)| Rect::new(r.x + 4.0, r.y + 4.0, r.w - 8.0, r.h - 8.0));
                if let (Some(row), Some(rect)) = (self.sessions.row(payload), rect) {
                    let (title, placeholder) = display_title(&row.title, &row.uid, None);
                    intents.push(ClientIntent::EditSessionTitle {
                        session_uid: payload.to_owned(),
                        rect,
                        title: if placeholder { String::new() } else { title },
                    });
                    self.sessions.editing = Some(payload.to_owned());
                }
            }
            "sessions:archive" => {
                self.sessions.menu = None;
                if let Some(row) = self.sessions.row(payload).cloned() {
                    if row.isolation == Some(vf_harness_proto::workspace::IsolationKind::Worktree) {
                        self.pending_archive_check = Some((payload.to_owned(), row.meta_rev));
                        intents.push(ClientIntent::CheckArchiveWorktree {
                            session_uid: payload.to_owned(),
                            expected_meta_rev: row.meta_rev,
                        });
                    } else {
                        intents.push(ClientIntent::UpdateSession {
                            session_uid: payload.to_owned(),
                            expected_meta_rev: row.meta_rev,
                            title: None,
                            archived: Some(true),
                        });
                    }
                }
            }
            "sessions:new_worktree" => {
                self.command_palette_open = false;
                self.palette_query.clear();
                let cwd = self.current_workspace().unwrap_or_else(|| ".".to_owned());
                intents.push(ClientIntent::NewWorktreeSession { cwd });
            }
            "launchpad:workspace_menu" => {
                self.composer.model_menu_open = false;
                self.permission_menu_open = false;
                self.workspace_menu_open = !self.workspace_menu_open;
            }
            "launchpad:set_workspace" => {
                self.workspace_menu_open = false;
                self.launchpad_worktree = payload == "worktree";
            }
            "worktree:copy_patch" => {
                if let Some(diff) = &self.state.workspace_diff {
                    intents.push(ClientIntent::CopyText {
                        text: crate::bridge::format_unified_patch(diff),
                    });
                }
            }
            "worktree:apply" => {
                if let Some(s) = &self.state.session {
                    intents.push(ClientIntent::ApplyWorktree {
                        session_uid: s.uid.clone(),
                        dry_run: true,
                    });
                }
            }
            "team:apply_patch" => {
                if let Some(team) = &self.team
                    && !payload.is_empty()
                {
                    intents.push(ClientIntent::ApplyTeamMemberPatch {
                        team_id: team.snapshot.team,
                        session_uid: payload.to_owned(),
                        dry_run: true,
                    });
                }
            }
            "worktree:apply_confirm" => {
                if let Some(dlg) = self.apply_dialog.as_mut()
                    && dlg.result.conflicts.is_empty()
                    && dlg.result.message.is_empty()
                    && !dlg.applying
                {
                    dlg.applying = true;
                    match &dlg.target {
                        crate::inspector::ApplyTargetKind::Worktree { session_uid } => {
                            intents.push(ClientIntent::ApplyWorktree {
                                session_uid: session_uid.clone(),
                                dry_run: false,
                            });
                        }
                        crate::inspector::ApplyTargetKind::TeamMember { team_id, session_uid } => {
                            intents.push(ClientIntent::ApplyTeamMemberPatch {
                                team_id: *team_id,
                                session_uid: session_uid.clone(),
                                dry_run: false,
                            });
                        }
                    }
                }
            }
            "worktree:apply_cancel" => {
                self.apply_dialog = None;
            }
            "worktree:archive_cancel" => {
                self.archive_worktree_dialog = None;
            }
            "worktree:archive_discard" => {
                if let Some(dlg) = self.archive_worktree_dialog.take() {
                    intents.push(ClientIntent::RemoveWorktreeAndArchive {
                        session_uid: dlg.session_uid,
                        expected_meta_rev: dlg.expected_meta_rev,
                    });
                }
            }
            "topbar:worktree_info" | "team:bento_scroll" => {}
            "ring0:toggle_inspector" => self.toggle_sidebar_right(),
            "health_pop:toggle_healthy" => {
                self.state.popover_healthy_expanded = !self.state.popover_healthy_expanded;
            }
            "health_pop:toggle_details" => {
                if !self
                    .state
                    .popover_expanded_details
                    .insert(payload.to_owned())
                {
                    self.state.popover_expanded_details.remove(payload);
                }
            }
            "health_pop:toggle_overflow" => {
                if self.state.popover_overflow_plugin.as_deref() == Some(payload) {
                    self.state.popover_overflow_plugin = None;
                } else {
                    self.state.popover_overflow_plugin = Some(payload.to_owned());
                }
            }
            "ring0:review_trust" => {
                self.host_menu_open = false;
                self.state.popover_overflow_plugin = None;
                if let Some(req) = self.state.pending_trust_requests.get(payload).cloned() {
                    self.dialogs
                        .enqueue_trust(req, self.now_ms, self.focused_node_id);
                }
            }
            "ring0:reload_plugin" => {
                if let Ok(v) = serde_json::from_str::<Value>(payload)
                    && let (Some(pid), Some(hash)) = (
                        v.get("plugin_id").and_then(Value::as_str),
                        v.get("content_hash").and_then(Value::as_str),
                    )
                {
                    let op_id = self.state.next_op_id();
                    self.state.reload_reloading.insert(pid.to_owned());
                    self.state
                        .pending_reload_ops
                        .insert(op_id.clone(), (pid.to_owned(), hash.to_owned()));
                    intents.push(ClientIntent::ReloadPlugin {
                        plugin_id: pid.to_owned(),
                        content_hash: hash.to_owned(),
                        op_id,
                    });
                }
            }
            "ring0:disable_plugin" | "ring0:enable_plugin" => {
                self.state.popover_overflow_plugin = None;
                intents.push(ClientIntent::TogglePluginDisabled {
                    plugin_id: payload.to_owned(),
                    disabled: action == "ring0:disable_plugin",
                });
            }
            "ring0:copy_plugin_diagnostics" => {
                self.state.popover_overflow_plugin = None;
                if let Some(rec) = self
                    .state
                    .boundary
                    .records()
                    .into_iter()
                    .find(|r| r.plugin_id == payload)
                {
                    let theme_diagnostics: Vec<_> = self
                        .theme
                        .diagnostics
                        .iter()
                        .filter(|diag| diag.plugin_id == rec.plugin_id)
                        .collect();
                    let text = if !theme_diagnostics.is_empty() {
                        serde_json::to_string_pretty(&json!({
                            "theme": theme_diagnostics,
                            "reload": rec.reload_report,
                            "slot": rec.last_diagnostic,
                        }))
                        .unwrap_or_default()
                    } else if let Some(rep) = &rec.reload_report {
                        serde_json::to_string_pretty(rep).unwrap_or_default()
                    } else if let Some(d) = &rec.last_diagnostic {
                        serde_json::to_string_pretty(d).unwrap_or_default()
                    } else {
                        format!("{} ({})", rec.plugin_id, rec.short_hash())
                    };
                    self.state.toast = Some(ToastMessage {
                        text: "Copied plugin diagnostics".to_owned(),
                        tone: Tone::Default,
                    });
                    intents.push(ClientIntent::CopyText { text });
                }
            }
            "ring0:copy_plugin_path" => {
                self.state.popover_overflow_plugin = None;
                if let Some(path) =
                    self.state
                        .boundary
                        .records()
                        .into_iter()
                        .find(|r| r.plugin_id == payload)
                        .and_then(|r| r.plugin_path.clone())
                        .or_else(|| {
                            self.state.plugin_registrations.get(payload).and_then(|r| {
                                r.plugin_path.clone().or_else(|| r.manifest_path.clone())
                            })
                        })
                {
                    self.state.toast = Some(ToastMessage {
                        text: "Copied plugin path".to_owned(),
                        tone: Tone::Default,
                    });
                    intents.push(ClientIntent::CopyText { text: path });
                }
            }
            "reload:toggle_details" => {
                self.state.reload_details_open = !self.state.reload_details_open;
            }
            "reload:dismiss" => {
                let to_dismiss: Vec<(String, String)> = self
                    .state
                    .boundary
                    .records()
                    .into_iter()
                    .filter_map(|r| {
                        r.reload_report
                            .as_ref()
                            .map(|rep| (r.plugin_id.clone(), rep.target_hash.clone()))
                    })
                    .collect();
                for pair in to_dismiss {
                    self.state.reload_dismissed_hashes.insert(pair);
                }
                self.state.reload_details_open = false;
            }
            "reload:rerun" => {
                let failed: Vec<(String, String)> = self
                    .state
                    .boundary
                    .records()
                    .into_iter()
                    .filter_map(|r| {
                        r.reload_report
                            .as_ref()
                            .map(|rep| (r.plugin_id.clone(), rep.target_hash.clone()))
                    })
                    .collect();
                for (pid, hash) in failed {
                    let op_id = self.state.next_op_id();
                    self.state.reload_reloading.insert(pid.clone());
                    self.state
                        .pending_reload_ops
                        .insert(op_id.clone(), (pid.clone(), hash.clone()));
                    intents.push(ClientIntent::ReloadPlugin {
                        plugin_id: pid,
                        content_hash: hash,
                        op_id,
                    });
                }
            }
            "ring0:toggle_safe_mode" => {
                let url = self.toggle_safe_mode_url();
                intents.push(ClientIntent::NavigateUrl { url });
            }
            "ring0:open_recovery" => {
                intents.push(ClientIntent::NavigateUrl {
                    url: "/recovery".to_owned(),
                });
            }
            "ring0:set_theme" => {
                let pref = match payload {
                    "light" => {
                        self.mode = ThemeMode::Light;
                        crate::state::ThemePreference::Light
                    }
                    "dark" => {
                        self.mode = ThemeMode::Dark;
                        crate::state::ThemePreference::Dark
                    }
                    _ => crate::state::ThemePreference::System,
                };
                self.state.theme_preference = pref;
                intents.push(ClientIntent::SetTheme { preference: pref });
            }
            "ring0:toggle_notify_away" => {
                let enabled = !self.state.notify_when_away;
                self.state.notify_when_away = enabled;
                intents.push(ClientIntent::SetNotifyAway { enabled });
            }
            "ring0:set_glass" => {
                let mode = match payload {
                    "solid" => crate::state::GlassPreference::Solid,
                    _ => crate::state::GlassPreference::Auto,
                };
                self.state.glass_preference = mode;
                intents.push(ClientIntent::SetGlass { mode });
            }
            "ring0:sign_out" => {
                if self.state.can_sign_out {
                    self.host_menu_open = false;
                    self.state.fence_stream_for_sign_in(
                        "Signed out. Sign in through Recovery; your draft is preserved.",
                    );
                    intents.push(ClientIntent::SignOut);
                }
            }
            "ring0:reconnect" => {
                self.host_menu_open = false;
                intents.push(ClientIntent::ReconnectStream);
            }
            "ring0:jump_running_branch" => {
                if let Some(intent) = self.state.checkout_branch(payload) {
                    intents.push(intent);
                }
            }
            "ring0:retry_plugin" => {
                if let Ok(v) = serde_json::from_str::<Value>(payload)
                    && let (Some(pid), Some(hash)) = (
                        v.get("plugin_id").and_then(Value::as_str),
                        v.get("content_hash").and_then(Value::as_str),
                    )
                {
                    self.state.boundary.retry(pid, hash);
                    if self
                        .stage_failed
                        .as_ref()
                        .is_some_and(|(p, h)| p == pid && h == hash)
                    {
                        self.stage_failed = None;
                    }
                    intents.push(ClientIntent::RetryPlugin {
                        plugin_id: pid.to_owned(),
                        content_hash: hash.to_owned(),
                    });
                }
            }
            // Regions that only swallow a click so it does not reach what lies below.
            "deck:bg" | "topbar:bg" | "rail:bg" | "inspector:bg" | "palette:scrim" | "palette:panel"
            | "map:popover" | "composer:usage_popover" | "composer:menu_bg" | "host_menu:bg"
            | "turn:hover" | "dialog:surface" | "member:copy_card" | "team:create_card" => {}
            "composer:attach" => {
                return self.handle_hit_action("composer:pick_attachments", payload, intents);
            }
            "composer:model_menu" | "error:switch_model" => {
                self.permission_menu_open = false;
                self.composer.model_menu_open =
                    action == "error:switch_model" || !self.composer.model_menu_open;
                // The menu shows what the server reports now, not what the snapshot read.
                if self.composer.model_menu_open && !self.state.models.is_empty() {
                    self.composer.usage_popover_open = false;
                    intents.push(ClientIntent::RefreshModels);
                }
            }
            "composer:usage_menu" => {
                self.composer.usage_popover_open = !self.composer.usage_popover_open;
                if self.composer.usage_popover_open {
                    self.composer.model_menu_open = false;
                    if let Some(intent) = self.probe_context_cache_intent(false) {
                        intents.push(intent);
                    }
                }
            }
            "composer:handoff_now" => {
                if let Some(intent) = self.state.request_handoff() {
                    self.composer.usage_popover_open = false;
                    intents.push(intent);
                }
            }
            "composer:evict_model" | "launchpad:evict_model" => {
                let blocked = self
                    .state
                    .models
                    .iter()
                    .any(|m| m.id == payload && crate::bridge::unload_blocked(&m.status).is_some());
                if !blocked && !payload.is_empty() {
                    intents.push(ClientIntent::EvictModel {
                        model: payload.to_owned(),
                    });
                }
            }
            "composer:warm_model" => {
                if !payload.is_empty() {
                    intents.push(ClientIntent::WarmModel {
                        model: payload.to_owned(),
                    });
                }
            }
            "composer:retry_attachment" => {
                if !session_uid.is_empty() {
                    self.composer.update_attachment_state(
                        &session_uid,
                        &branch_id,
                        payload,
                        AttachmentUploadState::Uploading { progress_pct: 0 },
                    );
                    intents.push(ClientIntent::RetryAttachment {
                        id: payload.to_owned(),
                    });
                }
            }
            "composer:send_blocked" | "composer:send_waiting" | "composer:send_empty" | "composer:evict_blocked"
            | "launchpad:evict_blocked" | "tray:attachments" | "viewer:closing"
            | "turn:attachment" => {}
            "turn:receipt" => {
                return self.handle_hit_action("turn:toggle_work", payload, intents);
            }
            "viewer:open" | "viewer:open_draft" => {
                self.open_viewer(action, payload);
            }
            "viewer:close" | "viewer:scrim" => {
                self.viewer.close(self.now_ms);
            }
            "viewer:image" => {}
            "composer:perm_menu" | "topbar:danger_badge" => {
                if action == "topbar:danger_badge" && self.state.safe_mode {
                    self.host_menu_open = true;
                } else {
                    self.composer.model_menu_open = false;
                    self.permission_menu_open = !self.permission_menu_open;
                }
            }
            "composer:permission_current" => {
                self.permission_menu_open = false;
            }
            "composer:set_permission" => {
                self.permission_menu_open = false;
                let mode = match payload {
                    "full-access" => crate::state::PermissionMode::FullAccess,
                    _ => crate::state::PermissionMode::Ask,
                };
                if let (Some(session), Some(perms)) =
                    (self.state.session.as_ref(), self.state.permissions.as_mut())
                    && perms.mode != mode
                {
                    // The switch shows now. The broadcast or a failed request corrects it.
                    perms.mode = mode;
                    intents.push(ClientIntent::SetPermissionMode {
                        session_uid: session.uid.clone(),
                        mode,
                    });
                }
            }
            "prose:link" => {
                intents.push(ClientIntent::OpenTarget {
                    target_kind: "url".to_owned(),
                    target: payload.to_owned(),
                });
            }
            "prose:copy_code" => {
                intents.push(ClientIntent::CopyText {
                    text: payload.to_owned(),
                });
            }
            "map:pin" => {
                self.map_pinned = !self.map_pinned;
            }
            "team:recipient_menu" => {
                self.recipient_menu_open = !self.recipient_menu_open;
            }
            "team:toggle_external" => {
                let next = !self.team.as_ref().is_some_and(|t| t.snapshot.receive_external);
                return self.handle_hit_action(
                    "team:toggle_external_inbox",
                    if next { "on" } else { "off" },
                    intents,
                );
            }
            "topbar:crumb" => {
                self.command_palette_open = true;
                self.command_palette_selected = 0;
                self.palette_query.clear();
                self.palette_anim.trigger(true, self.now_ms, self.reduced_motion);
            }
            "topbar:details" => {
                // The inspector button opens the drawer on Details and closes it from any tab.
                let opening = !self.right_stage.is_drawer();
                self.right_stage = if opening {
                    crate::inspector::RightStageMode::Details
                } else {
                    crate::inspector::RightStageMode::Closed
                };
                self.drawer_anim.trigger(opening, self.now_ms, self.reduced_motion);
            }
            "launchpad:warm_model" => {
                if let Some(intent) = self.state.select_model(payload.to_owned(), None) {
                    intents.push(intent);
                }
                intents.push(ClientIntent::WarmModel {
                    model: payload.to_owned(),
                });
            }
            "approval:allow_once" => {
                self.fold.split_menu_for = None;
                return self.handle_hit_action("exec:approve", payload, intents);
            }
            "approval:split_menu" => {
                self.fold.split_menu_for = if self.fold.split_menu_for.as_deref() == Some(payload) {
                    None
                } else {
                    Some(payload.to_owned())
                };
            }
            "approval:split_menu_bg" => {}
            "approval:allow_session" => {
                self.fold.split_menu_for = None;
                if let Some((call_id, fingerprint)) = payload.split_once(':')
                    && let Ok(call_node_id) = call_id.parse::<i64>()
                    && let Some(approval) = self.state.visible_approval(call_node_id)
                    && approval.fingerprint == fingerprint
                    && let Some(intent) =
                        self.approval_intent(approval, ApprovalDecision::AllowSession)
                {
                    intents.push(intent);
                }
            }
            "approval:deny" => {
                self.fold.split_menu_for = None;
                return self.handle_hit_action("exec:deny", payload, intents);
            }
            "approval:deny_and_steer" => {
                self.sync_deny_and_steer_binding();
                if self.deny_and_steer_binding.is_some() {
                    self.composer.deny_and_steer_focused = true;
                    self.composer.focused = true;
                    intents.push(ClientIntent::FocusComposer);
                }
            }
            "branch:next_sibling" => {
                return self.handle_hit_action("transcript:fork_next", payload, intents);
            }
            "branch:prev_sibling" => {
                return self.handle_hit_action("transcript:fork_prev", payload, intents);
            }
            "branch:checkout" => {
                return self.handle_hit_action("tree:checkout", payload, intents);
            }
            "diff:revert_file" => {
                let call = self
                    .state
                    .execs
                    .iter()
                    .rev()
                    .find(|(_, exec)| {
                        exec.ui_details
                            .get("path")
                            .or_else(|| exec.ui_details.get("file"))
                            .and_then(Value::as_str)
                            == Some(payload)
                    })
                    .map(|(id, _)| *id);
                if let Some(call) = call {
                    self.open_rollback_for_node(call, intents);
                }
            }
            "turn:copy" => {
                if let Ok(nid) = payload.parse::<i64>()
                    && let Some(turn) = self.stream_turns().into_iter().find(|t| t.node_id == nid)
                {
                    intents.push(ClientIntent::CopyText {
                        text: crate::stream::turn_markdown(&turn),
                    });
                    self.fold.copied = Some((nid, self.now_ms));
                }
            }
            "turn:rewind" => {
                if let Ok(nid) = payload.parse::<i64>() {
                    self.rewind_turn(nid, intents);
                }
            }
            "turn:undo_rewind" => {
                self.undo_toast = None;
                if let Some(intent) = self.state.undo_last_head_move() {
                    intents.push(intent);
                }
                self.state.toast = None;
                self.composer.clear_branch_draft(&session_uid, &branch_id);
                // The undo review reads the record on the path of the head, so it waits until the
                // head is back on it.
                let rev = self.state.active_branch().map_or(0, |b| b.rev);
                self.pending_undo_rewind = payload.parse::<i64>().ok().map(|record| (record, rev));
            }
            "sessions:copy_md" | "sessions:export_md" => {
                self.sessions.menu = None;
                self.export_markdown(payload, action == "sessions:copy_md", intents);
            }
            "turn:fork" => {
                return self.handle_hit_action("tree:fork", payload, intents);
            }
            "turn:edit" | "error:edit_prompt" => {
                if let Ok(nid) = payload.parse::<i64>() {
                    self.begin_fork_edit_for_node(nid, intents);
                }
            }
            "error:remove_image" | "error:remove_image_retry" => {
                let nid = payload.parse::<i64>().ok().or_else(|| {
                    self.state
                        .active_branch_path()
                        .into_iter()
                        .rev()
                        .find(|n| n.kind == NodeKind::User)
                        .map(|n| n.id)
                });
                if let Some(nid) = nid
                    && self.begin_fork_edit_for_node(nid, intents)
                {
                    self.composer.clear_attachments(&session_uid, &branch_id);
                    if action == "error:remove_image_retry"
                        && let Some(intent) = self.submit_composer(&session_uid, &branch_id)
                    {
                        intents.push(intent);
                    }
                }
            }
            "turn:more_menu" => {
                let nid = payload.parse::<i64>().ok();
                self.turn_menu = if self.turn_menu == nid { None } else { nid };
            }
            "turn:scroll_to" => {
                if let Ok(nid) = payload.parse::<i64>()
                    && let Some((_, top)) = self.turn_tops.iter().find(|(id, _)| *id == nid)
                {
                    let delta = *top - self.transcript_scroll.scroll_y;
                    self.transcript_scroll.follow_tail = false;
                    self.transcript_scroll.scroll_by(
                        delta,
                        &self.last_transcript_metrics,
                        self.last_transcript_viewport_h,
                    );
                }
            }
            "turn:toggle_step" => {
                if let Ok(nid) = payload.parse::<i64>() {
                    self.pin_stream_for_toggle();
                    if !self.fold.steps.insert(nid) {
                        self.fold.steps.remove(&nid);
                    }
                }
            }
            "turn:toggle_work" => {
                if let Some((turn, seg)) = payload.split_once(':')
                    && let (Ok(turn), Ok(seg)) = (turn.parse::<i64>(), seg.parse::<usize>())
                {
                    self.pin_stream_for_toggle();
                    if !self.fold.work.insert((turn, seg)) {
                        self.fold.work.remove(&(turn, seg));
                    }
                }
            }
            "inspector:resize" => {
                let x = self
                    .last_frame
                    .as_ref()
                    .and_then(|f| f.hit_regions.iter().find(|r| r.action == "inspector:resize"))
                    .map_or(0.0, |r| r.rect.x + r.rect.w * 0.5);
                self.inspector_drag = Some((x, self.inspector_w));
            }
            "team:branch_member" => {
                return self.handle_hit_action("team:open_member", payload, intents);
            }
            "team:copy_patch" => {
                let loaded = self.team.as_ref().and_then(|team| {
                    (team.selected_patch_member.as_deref() == Some(payload))
                        .then(|| team.selected_patch_text.clone())
                        .flatten()
                });
                match loaded {
                    Some(text) => intents.push(ClientIntent::CopyText { text }),
                    None => return self.handle_hit_action("team:load_patch", payload, intents),
                }
            }
            _ => return false,
        }
        true
    }

    fn activate_view_action(&mut self, act: ViewButtonAction, intents: &mut Vec<ClientIntent>) {
        let budget = EvalBudget::default();
        let ctx = EvalContext {
            doc: &act.doc,
            local: &act.local,
            item: act.item.as_ref(),
        };
        match act.action {
            ViewAction::SetLocal { key, value_expr } => {
                if let Ok(val) = eval_expr(&value_expr, &ctx, &budget) {
                    self.state.set_local_value(&act.instance_id, &key, val);
                }
            }
            ViewAction::ToggleLocal { key } => {
                self.state.toggle_local_bool(&act.instance_id, &key, false);
            }
            ViewAction::Dispatch {
                action_id,
                input_expr,
            } => {
                let input = input_expr
                    .as_deref()
                    .and_then(|e| eval_expr(e, &ctx, &budget).ok())
                    .unwrap_or(Value::Null);
                let op_id = self.state.next_op_id();
                intents.push(ClientIntent::DispatchAction(ActionRequest {
                    instance: act.instance_id,
                    view_revision: self.state.view_revision,
                    action_id,
                    op_id,
                    input,
                }));
            }
            ViewAction::Open {
                target_kind,
                target_expr,
            } => {
                if let Ok(val) = eval_expr(&target_expr, &ctx, &budget) {
                    let target = val
                        .as_str()
                        .map_or_else(|| val.to_string(), ToOwned::to_owned);
                    intents.push(ClientIntent::OpenTarget {
                        target_kind: format!("{target_kind:?}").to_lowercase(),
                        target,
                    });
                }
            }
            ViewAction::Copy { text_expr } => {
                if let Ok(val) = eval_expr(&text_expr, &ctx, &budget) {
                    let text = val
                        .as_str()
                        .map_or_else(|| val.to_string(), ToOwned::to_owned);
                    self.state.toast = Some(ToastMessage {
                        text: format!("Copied: {}", truncate_middle(&text, 36)),
                        tone: Tone::Default,
                    });
                    intents.push(ClientIntent::CopyText { text });
                }
            }
        }
    }

    fn submit_or_expand_slash(
        &mut self,
        session_uid: &str,
        branch_id: &str,
    ) -> Option<ClientIntent> {
        let draft = self.composer.draft_for(session_uid, branch_id);
        if !draft.expanded_slash
            && let Some((name, _)) = split_slash(&draft.text)
            && let Some(command) = self
                .composer
                .project_commands
                .iter()
                .find(|cmd| cmd.label.eq_ignore_ascii_case(name))
        {
            let action = command.action.clone();
            return self.expand_project_slash(&action, session_uid, branch_id);
        }
        self.submit_composer(session_uid, branch_id)
    }

    fn expand_project_slash(
        &mut self,
        action: &str,
        session_uid: &str,
        branch_id: &str,
    ) -> Option<ClientIntent> {
        if session_uid.is_empty()
            || self.state.safe_mode
            || self.dialogs.is_open()
            || self.rollback.is_some()
            || self.approval_dialog_open
            || self.composer.is_composing
        {
            return None;
        }
        let command = self
            .composer
            .project_commands
            .iter()
            .find(|cmd| cmd.action == action)?;
        let draft = self.composer.draft_for(session_uid, branch_id);
        if draft.expanded_slash {
            return None;
        }
        let args = split_slash(&draft.text)
            .filter(|(name, _)| command.label.eq_ignore_ascii_case(name))
            .map_or("", |(_, args)| args);
        let text = if let Some(template) = &command.template {
            let doc = json!({"args": args});
            let ctx = EvalContext {
                doc: &doc,
                local: &Value::Null,
                item: None,
            };
            match eval_template(template, &ctx, &EvalBudget::default()) {
                Ok(text) if !text.trim().is_empty() => text,
                Ok(_) | Err(_) => {
                    self.state.toast = Some(ToastMessage {
                        text: "This command could not fill the draft.".to_owned(),
                        tone: Tone::Danger,
                    });
                    return None;
                }
            }
        } else if args.is_empty() {
            command.label.clone()
        } else {
            draft.text
        };
        self.composer.stage_slash_text(session_uid, branch_id, text);
        self.composer.focused = true;
        Some(ClientIntent::FocusComposer)
    }

    fn is_offline(&self) -> bool {
        matches!(
            self.state.connection,
            crate::state::ConnectionStatus::Reconnecting { .. }
                | crate::state::ConnectionStatus::LoadError { .. }
        )
    }

    fn clear_stale_sent_steers(&mut self) {
        let Some(sid) = self.state.session.as_ref().map(|s| s.uid.clone()) else {
            return;
        };
        let Some(bid) = self.state.active_branch_id().map(ToOwned::to_owned) else {
            return;
        };
        let active = self
            .state
            .active_runs
            .get(&bid)
            .is_some_and(|r| matches!(r.phase, RunPhase::Running | RunPhase::Parked));
        if !active {
            self.composer.clear_sent_steers(&sid, &bid);
        }
    }

    fn build_submit_intent(
        session_uid: &str,
        branch_id: &str,
        target: SendTarget,
        text: String,
        attachments: &[DraftAttachment],
    ) -> ClientIntent {
        let blobs: Vec<AttachmentBlobRef> = attachments
            .iter()
            .filter_map(|a| match &a.state {
                AttachmentUploadState::Ready { recipe_hash } => Some(AttachmentBlobRef {
                    hash: recipe_hash.clone(),
                    mime: a.mime.clone(),
                }),
                _ => None,
            })
            .collect();
        ClientIntent::Submit {
            session_uid: session_uid.to_owned(),
            branch_id: branch_id.to_owned(),
            submit: target.kind,
            turn_key: target.turn_key,
            head_node_id: target.head_node_id,
            text,
            attachment_blobs: blobs,
            op_id: target.op_id,
        }
    }

    /// Opens the image viewer on a prompt thumbnail (`node:index`) or a draft attachment.
    fn open_viewer(&mut self, action: &str, payload: &str) {
        let origin = self.last_frame.as_ref().and_then(|f| {
            let id = format!("{action}:{payload}");
            f.hit_regions.iter().rev().find(|r| r.id == id).map(|r| r.rect)
        });
        let (items, index) = if action == "viewer:open_draft" {
            let draft = {
                #[cfg(feature = "visual-fixture")]
                if let Some(items) = &self.demo.draft_attachments {
                    items.clone()
                } else {
                    self.active_draft_attachments()
                }
                #[cfg(not(feature = "visual-fixture"))]
                self.active_draft_attachments()
            };
            let all = crate::tray_attachments::viewer_items(&draft);
            let index = all.iter().position(|(id, _)| id == payload);
            (all.into_iter().map(|(_, item)| item).collect::<Vec<_>>(), index)
        } else {
            let Some((node, idx)) = payload
                .split_once(':')
                .and_then(|(n, i)| Some((n.parse::<i64>().ok()?, i.parse::<usize>().ok()?)))
            else {
                return;
            };
            let turns = {
                #[cfg(feature = "visual-fixture")]
                if self.demo.active {
                    self.demo.turns.clone()
                } else {
                    crate::bridge::build_stream_turns(&self.state, self.now_ms)
                }
                #[cfg(not(feature = "visual-fixture"))]
                crate::bridge::build_stream_turns(&self.state, self.now_ms)
            };
            let Some(turn) = turns.iter().find(|t| t.node_id == node) else {
                return;
            };
            let images: Vec<(usize, crate::lightbox::ViewerItem)> = turn
                .attachments
                .iter()
                .enumerate()
                .filter(|(_, a)| a.is_image())
                .map(|(i, a)| (i, a.viewer_item()))
                .collect();
            let index = images.iter().position(|(i, _)| *i == idx);
            (images.into_iter().map(|(_, item)| item).collect(), index)
        };
        if let Some(index) = index {
            self.close_transient_menus("viewer:open");
            self.viewer.open(items, index, origin, self.now_ms);
        }
    }

    fn active_draft_attachments(&self) -> Vec<DraftAttachment> {
        let (Some(session), Some(branch)) = (self.state.session.as_ref(), self.state.active_branch_id()) else {
            return Vec::new();
        };
        self.composer.draft_for(&session.uid, branch).attachments
    }

    /// The send key shows a spinner while an attachment uploads.
    fn send_waits_for_upload(&self) -> bool {
        self.active_draft_attachments()
            .iter()
            .any(|a| matches!(a.state, AttachmentUploadState::Uploading { .. }))
    }

    /// Keys of the open viewer. Returns `true` when the viewer took the key.
    fn viewer_key(&mut self, key: &str) -> bool {
        if !self.viewer.is_open() {
            // Space on a hovered thumbnail opens it.
            if key == " "
                && !self.composer.focused
                && let Some(id) = self.hovered_hit_id.clone()
            {
                for action in ["viewer:open_draft", "viewer:open"] {
                    if let Some(payload) = id.strip_prefix(&format!("{action}:")) {
                        self.open_viewer(action, payload);
                        return true;
                    }
                }
            }
            return false;
        }
        match key {
            "Escape" | " " => self.viewer.close(self.now_ms),
            "ArrowLeft" => self.viewer.step(-1),
            "ArrowRight" => self.viewer.step(1),
            _ => return false,
        }
        true
    }

    /// Pointer input over the open viewer: a press on the image, its drag and the wheel.
    fn viewer_pointer(&mut self, event: &UiEvent) -> bool {
        if !self.viewer.is_open() {
            return false;
        }
        match *event {
            UiEvent::PointerDown { x, y, button: 0, .. } => {
                let on_image = self
                    .last_frame
                    .as_ref()
                    .and_then(|f| hit_test(&f.hit_regions, x, y))
                    .is_some_and(|r| r.action == "viewer:image");
                if on_image {
                    self.tooltip.dismiss(self.now_ms);
                    self.viewer.press(x, y);
                }
                on_image
            }
            UiEvent::PointerMove { x, y } if self.viewer.is_pressed() => {
                self.viewer.drag(x, y);
                true
            }
            UiEvent::PointerUp { .. } if self.viewer.is_pressed() => {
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

    /// Records a copy-path failure on the confirmation dialog without mutating the source member.
    pub fn report_copy_path_error(&mut self, message: impl Into<String>) {
        self.copy_member_dialog.open = true;
        self.copy_member_dialog.error = Some(message.into());
    }

    pub(crate) fn active_team_draft_key(&self) -> Option<String> {
        if self.state.is_read_only_member() {
            return None;
        }
        self.team
            .as_ref()
            .map(|t| format!("team:{}", t.snapshot.team))
    }

    fn submit_team_post(&mut self) -> Option<ClientIntent> {
        let tkey = self.active_team_draft_key()?;
        if self.composer.is_composing || self.is_offline() {
            return None;
        }
        let draft = self.composer.draft_for(&tkey, "main");
        let body = draft.text.trim().to_owned();
        if body.is_empty() {
            return None;
        }
        let (team_id, targets, reply_to) = {
            let team = self.team.as_mut()?;
            let r = team.reply_to.take().map(|(id, _)| id);
            let t = if team.selected_targets.is_empty() {
                vec!["lead".to_owned()]
            } else {
                team.selected_targets.clone()
            };
            (team.snapshot.team, t, r)
        };
        self.composer.clear_branch_draft(&tkey, "main");
        let op_id = self.state.next_op_id();
        Some(ClientIntent::TeamPost {
            op_id,
            team_id,
            targets,
            body,
            reply_to,
            needs_reply: false,
        })
    }

    fn queue_composer_draft(&mut self, session_uid: &str, branch_id: &str) -> bool {
        if self.active_team_draft_key().is_some() {
            return false;
        }
        if self.composer.is_composing || self.is_offline() {
            return false;
        }
        let draft = self.composer.draft_for(session_uid, branch_id);
        if draft.editing_queue_id.is_none() && !can_queue(&self.state, branch_id) {
            return false;
        }
        // A queued item keeps the send rules: no image the selected model cannot read.
        if crate::bridge::draft_blocked_by_modality(&self.state, &draft.attachments) {
            return false;
        }
        self.composer
            .enqueue_draft(session_uid, branch_id)
            .is_some()
    }

    fn dispatch_next_queued(&mut self, session_uid: &str, branch_id: &str) -> Option<ClientIntent> {
        if self.is_offline()
            || self.composer.has_pending_send_for(session_uid, branch_id)
            || composer_route(&self.state, branch_id) != ComposerRoute::Prompt
        {
            return None;
        }
        // An image the selected model cannot read holds the queue until the model or the item changes.
        let front = self.composer.front_queued(session_uid, branch_id)?;
        if crate::bridge::draft_blocked_by_modality(&self.state, &front.attachments) {
            self.composer.set_queue_paused(session_uid, branch_id, true);
            return None;
        }
        let item = self.composer.take_front_queued(session_uid, branch_id)?;
        let target = SendTarget {
            kind: SubmitKind::Prompt,
            turn_key: self.state.next_turn_key(),
            head_node_id: self
                .state
                .branches
                .get(branch_id)
                .and_then(|b| b.head_node_id),
            op_id: self.state.next_op_id(),
        };
        let intent = Self::build_submit_intent(
            session_uid,
            branch_id,
            target.clone(),
            item.text.clone(),
            &item.attachments,
        );
        self.composer
            .begin_pending_queued_send(session_uid, branch_id, target, item);
        Some(intent)
    }

    fn steer_queued_now(
        &mut self,
        session_uid: &str,
        branch_id: &str,
        id: &str,
    ) -> Option<ClientIntent> {
        if self.is_offline() || !can_queue(&self.state, branch_id) {
            return None;
        }
        if self.queued_blocked_by_modality(session_uid, branch_id, id) {
            return None;
        }
        let turn_key = self.state.run_turn_key(branch_id)?.to_owned();
        let item = self
            .composer
            .take_queued_by_id(session_uid, branch_id, id)?;
        let target = SendTarget {
            kind: SubmitKind::Steer,
            turn_key,
            head_node_id: None,
            op_id: self.state.next_op_id(),
        };
        self.composer.record_sent_steer(
            session_uid,
            branch_id,
            target.op_id.clone(),
            item.text.clone(),
        );
        let intent = Self::build_submit_intent(
            session_uid,
            branch_id,
            target.clone(),
            item.text.clone(),
            &item.attachments,
        );
        self.composer
            .begin_pending_queued_send(session_uid, branch_id, target, item);
        Some(intent)
    }

    fn send_queued_now(
        &mut self,
        session_uid: &str,
        branch_id: &str,
        id: &str,
    ) -> Option<ClientIntent> {
        if self.is_offline()
            || self.composer.has_pending_send_for(session_uid, branch_id)
            || composer_route(&self.state, branch_id) != ComposerRoute::Prompt
            || self.queued_blocked_by_modality(session_uid, branch_id, id)
        {
            return None;
        }
        let item = self
            .composer
            .take_queued_by_id(session_uid, branch_id, id)?;
        self.composer
            .set_queue_paused(session_uid, branch_id, false);
        let target = SendTarget {
            kind: SubmitKind::Prompt,
            turn_key: self.state.next_turn_key(),
            head_node_id: self
                .state
                .branches
                .get(branch_id)
                .and_then(|b| b.head_node_id),
            op_id: self.state.next_op_id(),
        };
        let intent = Self::build_submit_intent(
            session_uid,
            branch_id,
            target.clone(),
            item.text.clone(),
            &item.attachments,
        );
        self.composer
            .begin_pending_queued_send(session_uid, branch_id, target, item);
        Some(intent)
    }

    fn queued_blocked_by_modality(&self, session_uid: &str, branch_id: &str, id: &str) -> bool {
        self.composer
            .queued_by_id(session_uid, branch_id, id)
            .is_some_and(|q| crate::bridge::draft_blocked_by_modality(&self.state, &q.attachments))
    }

    fn submit_composer(&mut self, session_uid: &str, branch_id: &str) -> Option<ClientIntent> {
        let offline = self.is_offline();
        if self.composer.is_composing || !self.composer.can_send(session_uid, branch_id, offline) {
            return None;
        }
        let draft = self.composer.draft_for(session_uid, branch_id);
        // An image the selected model cannot read never leaves, whether by key or by button.
        if crate::bridge::draft_blocked_by_modality(&self.state, &draft.attachments) {
            return None;
        }
        if let Some(edit) = draft.editing_fork.clone()
            && composer_route(&self.state, branch_id) == ComposerRoute::Prompt
        {
            if self.pending_fork_edit.is_some() || !self.state.can_fork_edit() {
                return None;
            }
            if let Some(parent_node_id) = edit.parent_node_id {
                let intent = self.state.fork_at_node(parent_node_id)?;
                self.pending_fork_edit = Some(PendingForkEdit {
                    kind: PendingForkEditKind::ForkParent {
                        source_session: session_uid.to_owned(),
                        source_branch: branch_id.to_owned(),
                        parent_node_id,
                    },
                    text: draft.text,
                    attachments: draft.attachments,
                });
                return Some(intent);
            }
            let cwd = self
                .state
                .session
                .as_ref()
                .map(|s| s.workspace_root.clone())
                .unwrap_or_default();
            self.pending_fork_edit = Some(PendingForkEdit {
                kind: PendingForkEditKind::NewSession {
                    source_session: session_uid.to_owned(),
                    source_branch: branch_id.to_owned(),
                },
                text: draft.text,
                attachments: draft.attachments,
            });
            return Some(ClientIntent::NewSession { cwd });
        }
        if self.launchpad_worktree
            && self.state.branches.get(branch_id).and_then(|b| b.head_node_id).is_none()
            && composer_route(&self.state, branch_id) == ComposerRoute::Prompt
        {
            let cwd = self
                .state
                .session
                .as_ref()
                .map(|s| s.workspace_root.clone())
                .unwrap_or_default();
            self.pending_fork_edit = Some(PendingForkEdit {
                kind: PendingForkEditKind::NewSession {
                    source_session: session_uid.to_owned(),
                    source_branch: branch_id.to_owned(),
                },
                text: draft.text,
                attachments: draft.attachments,
            });
            self.launchpad_worktree = false;
            return Some(ClientIntent::NewWorktreeSession { cwd });
        }
        let target = if let Some(retry) = draft.retry.clone() {
            retry
        } else {
            match composer_route(&self.state, branch_id) {
                ComposerRoute::Prompt => SendTarget {
                    kind: SubmitKind::Prompt,
                    turn_key: self.state.next_turn_key(),
                    head_node_id: self
                        .state
                        .branches
                        .get(branch_id)
                        .and_then(|b| b.head_node_id),
                    op_id: self.state.next_op_id(),
                },
                ComposerRoute::Steer { turn_key } => SendTarget {
                    kind: SubmitKind::Steer,
                    turn_key,
                    head_node_id: None,
                    op_id: self.state.next_op_id(),
                },
                ComposerRoute::Reply { resume_turn_key } => SendTarget {
                    kind: SubmitKind::Steer,
                    turn_key: resume_turn_key,
                    head_node_id: None,
                    op_id: self.state.next_op_id(),
                },
                ComposerRoute::Inspect { .. } | ComposerRoute::StopOnly => return None,
            }
        };
        if target.kind == SubmitKind::Steer {
            self.composer.record_sent_steer(
                session_uid,
                branch_id,
                target.op_id.clone(),
                draft.text.clone(),
            );
        }
        let intent = Self::build_submit_intent(
            session_uid,
            branch_id,
            target.clone(),
            draft.text.clone(),
            &draft.attachments,
        );
        self.composer
            .begin_pending_send(session_uid, branch_id, target, draft);
        Some(intent)
    }

    fn stop_active_run(&mut self, session_uid: &str, branch_id: &str) -> Option<ClientIntent> {
        let run = self.state.active_runs.get(branch_id)?;
        if !matches!(run.phase, RunPhase::Running | RunPhase::Parked) {
            return None;
        }
        Some(ClientIntent::StopRun {
            session_uid: session_uid.to_owned(),
            branch_id: branch_id.to_owned(),
            run_id: run.run_id,
        })
    }

    fn execute_slash_command(
        &mut self,
        cmd: &str,
        session_uid: &str,
        branch_id: &str,
        intents: &mut Vec<ClientIntent>,
    ) {
        if !cmd.starts_with('/') {
            if let Some(intent) = self.expand_project_slash(cmd, session_uid, branch_id) {
                intents.push(intent);
            }
            return;
        }
        self.composer.clear_draft(session_uid, branch_id);
        match cmd {
            "/tree" => self.focus_tree(),
            "/fork" => {
                if let Some(hid) = self
                    .state
                    .branches
                    .get(branch_id)
                    .and_then(|b| b.head_node_id)
                    && let Some(intent) = self.state.fork_at_node(hid)
                {
                    intents.push(intent);
                }
            }
            "/safe" => {
                let url = self.toggle_safe_mode_url();
                intents.push(ClientIntent::NavigateUrl { url });
            }
            "/recovery" => {
                intents.push(ClientIntent::NavigateUrl {
                    url: "/recovery".to_owned(),
                });
            }
            "/new" => {
                let cwd = self
                    .state
                    .session
                    .as_ref()
                    .map(|s| s.workspace_root.clone())
                    .unwrap_or_default();
                intents.push(ClientIntent::NewSession { cwd });
            }
            "/model" => {
                self.composer.model_menu_open = true;
                self.composer.usage_popover_open = false;
            }
            "/rewind" => {
                if let Some(nid) = self.last_user_turn() {
                    self.rewind_turn(nid, intents);
                }
            }
            "/handoff" => {
                if let Some(intent) = self.state.request_handoff() {
                    self.composer.usage_popover_open = false;
                    intents.push(intent);
                }
            }
            _ => {}
        }
    }

    fn run_palette_command(
        &mut self,
        cmd: &str,
        session_uid: &str,
        branch_id: &str,
        intents: &mut Vec<ClientIntent>,
    ) {
        if cmd == "shortcuts" {
            self.shortcuts_open = true;
            return;
        }
        if cmd == "/team" {
            self.open_create_team_dialog();
            return;
        }
        self.execute_slash_command(cmd, session_uid, branch_id, intents);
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

    /// Shows or hides the session sidebar: docked on a wide viewport, as a drawer otherwise.
    fn toggle_sidebar_left(&mut self) {
        if self.last_viewport.0 >= crate::tokens::NARROW_BREAKPOINT {
            let current = self.rail_open_override.unwrap_or_else(|| {
                !crate::rail::should_auto_collapse_rail(
                    &self.sessions,
                    self.team.is_some() || self.is_demo_team(),
                    self.state.session.as_ref().map(|s| s.uid.as_str()),
                    self.last_viewport.0,
                )
            });
            self.rail_open_override = Some(!current);
            self.panels.sidebar_left = !current;
        } else {
            self.panels.drawer_left_open = !self.panels.drawer_left_open;
            self.panels.drawer_right_open = false;
        }
    }

    /// Shows or hides the on-demand Right Stage (`Changes` / `Closed`).
    fn toggle_sidebar_right(&mut self) {
        if matches!(self.right_stage, crate::inspector::RightStageMode::Closed) {
            self.right_stage = crate::inspector::RightStageMode::Changes;
        } else {
            self.right_stage = crate::inspector::RightStageMode::Closed;
        }
    }

    fn focus_tree(&mut self) {
        self.right_stage = crate::inspector::RightStageMode::Map;
        self.composer.slash_completed();
    }

    fn panel_host_tabs(&self, slot: &str) -> Vec<(&'static str, &'static str)> {
        match slot {
            "sidebar.left" => vec![("sessions", "Sessions")],
            "sidebar.right" if !self.frame_tree_in_stage => {
                if self.team.is_some() && !self.state.is_read_only_member() {
                    vec![("tree", "Team")]
                } else {
                    vec![("tree", "Tree")]
                }
            }
            _ => Vec::new(),
        }
    }

    fn panel_tabs_for(&self, slot: &str) -> Vec<PanelTab> {
        panel_tabs(
            slot,
            &self.state,
            &self.panel_host_tabs(slot),
            &self.panels_state.hidden,
        )
    }


    /// Strip model for a failing or isolated contribution. A failure noted in the open pass counts
    /// as the strike it will become when the pass closes.
    #[allow(clippy::too_many_arguments)]

    #[allow(clippy::too_many_arguments)]

    /// Closes the branch map popover.
    fn close_map(&mut self) {
        if !matches!(self.right_stage, crate::inspector::RightStageMode::Map) {
            return;
        }
        self.right_stage = crate::inspector::RightStageMode::Closed;
        self.map_pinned = false;
        #[cfg(feature = "visual-fixture")]
        if self.demo.active {
            self.demo.right_stage = crate::inspector::RightStageMode::Closed;
        }
        self.map_anim.trigger(false, self.now_ms, self.reduced_motion);
    }

    /// Escape closes the branch map even when it is pinned.
    fn escape_closes_map(&mut self, key: &str) -> bool {
        if key == "Escape" && matches!(self.right_stage, crate::inspector::RightStageMode::Map) {
            self.close_map();
            return true;
        }
        false
    }

    fn close_transient_menus(&mut self, action: &str) {
        // A click outside an unpinned branch map closes it. Picking a branch in it does too.
        if !self.map_pinned && !matches!(action, "topbar:branch" | "map:popover" | "map:pin" | "tree:fork") {
            self.close_map();
        }
        if !matches!(action, "sessions:menu" | "sessions:noop") {
            self.sessions.menu = None;
        }
        if !matches!(action, "sessions:new_menu" | "sessions:noop") {
            self.sessions_new_menu_open = false;
        }
        if !matches!(action, "card:menu" | "rollback:open") {
            self.state.card_menu_open = None;
        }
        if !matches!(
            action,
            "composer:toggle_model_menu"
                | "composer:model_menu"
                | "error:switch_model"
                | "composer:select_model"
                | "composer:select_effort"
                | "composer:evict_model"
                | "composer:warm_model"
                | "composer:noop"
                | "composer:menu_bg"
        ) {
            self.composer.model_menu_open = false;
        }
        if !matches!(
            action,
            "composer:toggle_usage_popover"
                | "composer:usage_menu"
                | "composer:usage_popover"
                | "composer:set_handoff"
                | "composer:set_context_ratio"
                | "composer:handoff"
                | "composer:noop"
        ) {
            self.composer.usage_popover_open = false;
        }
        if !matches!(action, "palette:run" | "composer:noop") {
            self.command_palette_open = false;
        }
        if !matches!(
            action,
            "composer:perm_menu"
                | "topbar:danger_badge"
                | "composer:permission_current"
                | "composer:set_permission"
                | "composer:menu_bg"
                | "perm:revoke"
                | "composer:perm_menu_noop"
        ) {
            self.permission_menu_open = false;
        }
        if !matches!(
            action,
            "approval:split_menu" | "approval:split_menu_bg" | "approval:allow_session"
        ) {
            self.fold.split_menu_for = None;
        }
        if !matches!(
            action,
            "mention:select" | "composer:slash_menu" | "composer:input" | "composer:focus"
        ) {
            self.mention_open = false;
        }
        if !matches!(action, "team:recipient_menu" | "team:toggle_recipient" | "composer:menu_bg") {
            self.recipient_menu_open = false;
        }
        if !matches!(action, "launchpad:workspace_menu" | "launchpad:set_workspace" | "composer:menu_bg") {
            self.workspace_menu_open = false;
        }
        if action != "shortcuts:close" {
            self.shortcuts_open = false;
        }
        if !action.starts_with("panel:") && action != "ring0:copy_plugin_path" {
            self.panels_state.menu = None;
            self.panels_state.focus = None;
        }
        if !action.starts_with("compare:") {
            self.compare.menu_open = false;
            self.compare.has_focus = false;
        }
        if !action.starts_with("preview:")
            && let Some(p) = self.preview.as_mut()
        {
            p.focus = StripFocus::None;
        }
        if action != "stage:tab" {
            self.stage_tab_focused = false;
        }
    }

    /// Local wall clock (UTC plus the browser offset) used for failure times.
    pub fn set_local_clock_ms(&mut self, local_ms: u64) {
        self.local_clock_ms = local_ms;
    }


    /// Opens the stage layout gallery (section 14.3).
    pub fn start_preview(&mut self, layout: StageLayoutRef) {
        if self.composer.is_composing {
            self.deferred_layout = Some(DeferredLayoutOp::Preview(layout));
            return;
        }
        let Some(template) = find_template(&self.state, &layout).filter(|t| t.eligible) else {
            return;
        };
        let return_focus = self
            .gallery
            .as_ref()
            .and_then(|g| g.return_focus)
            .or(self.focused_node_id);
        let panels_before = self
            .preview
            .as_ref()
            .and_then(|p| p.panels_before)
            .or(Some((
                self.panels.sidebar_left,
                self.panels.sidebar_right,
                self.panels.panel_bottom,
            )));
        if let Some((l, r, b)) = panels_before {
            self.panels.sidebar_left = l;
            self.panels.sidebar_right = r;
            self.panels.panel_bottom = b;
        }
        if template.builtin_id() == Some(BuiltinStageLayout::Focused) {
            self.panels.sidebar_left = false;
            self.panels.sidebar_right = false;
            self.panels.panel_bottom = false;
        }
        self.stage_failed = None;
        self.stage_tab = CHAT_TAB.to_owned();
        self.preview = Some(PreviewState {
            layout,
            title: template.title,
            saving_op: None,
            failed: false,
            focus: StripFocus::Apply,
            return_focus,
            panels_before,
        });
        self.gallery = None;
    }

    /// Ends the preview and returns to the saved layout.
    pub fn cancel_preview(&mut self) {
        if self.composer.is_composing {
            self.deferred_layout = Some(DeferredLayoutOp::Cancel);
            return;
        }
        if let Some(p) = self.preview.take() {
            if let Some((l, r, b)) = p.panels_before {
                self.panels.sidebar_left = l;
                self.panels.sidebar_right = r;
                self.panels.panel_bottom = b;
            }
            if let Some(ret) = p.return_focus {
                self.set_focused_node(Some(ret));
            }
        }
    }

    /// Sends `set_stage_layout`. The preview strip shows "Saving" until the harness answers.
    pub fn apply_layout(&mut self, layout: StageLayoutRef, intents: &mut Vec<ClientIntent>) {
        if self.composer.is_composing {
            self.deferred_layout = Some(DeferredLayoutOp::Apply(layout));
            return;
        }
        if self.preview.as_ref().is_none_or(|p| p.layout != layout) {
            self.start_preview(layout.clone());
        }
        let Some(session) = self.state.session.as_ref() else {
            return;
        };
        let session_uid = session.uid.clone();
        let branch_id = self.state.active_branch_id().unwrap_or("main").to_owned();
        let op_id = self.state.next_op_id();
        if let Some(p) = self.preview.as_mut() {
            p.saving_op = Some(op_id.clone());
            p.failed = false;
            p.focus = StripFocus::None;
        } else {
            return;
        }
        self.gallery = None;
        intents.push(ClientIntent::SetStageLayout {
            session_uid,
            branch_id,
            layout,
            op_id,
        });
    }

    /// `Mod+Alt+0`: resets to `default` with no dialog and offers `Undo` for 6 s.
    pub fn reset_layout(&mut self, intents: &mut Vec<ClientIntent>) {
        if self.composer.is_composing {
            self.deferred_layout = Some(DeferredLayoutOp::Reset);
            return;
        }
        let previous = self.state.stage_layout_saved.clone();
        self.gallery = None;
        if let Some(p) = self.preview.take()
            && let Some((l, r, b)) = p.panels_before
        {
            self.panels.sidebar_left = l;
            self.panels.sidebar_right = r;
            self.panels.panel_bottom = b;
        }
        self.stage_failed = None;
        self.stage_tab = CHAT_TAB.to_owned();
        let default = StageLayoutRef::default();
        self.state.stage_layout_saved = default.clone();
        let Some(session) = self.state.session.as_ref() else {
            return;
        };
        let session_uid = session.uid.clone();
        let branch_id = self.state.active_branch_id().unwrap_or("main").to_owned();
        let op_id = self.state.next_op_id();
        self.reset_op = Some((op_id.clone(), previous.clone()));
        if previous != default {
            self.undo_toast = Some(UndoToast {
                text: "Stage layout reset to Default.".to_owned(),
                action_label: "Undo".to_owned(),
                action: "layout:undo_reset".to_owned(),
                payload: serde_json::to_string(&previous).unwrap_or_default(),
                until_ms: self.now_ms.saturating_add(6000),
                tone: Tone::Default,
            });
        }
        intents.push(ClientIntent::SetStageLayout {
            session_uid,
            branch_id,
            layout: default,
            op_id,
        });
    }

    fn run_deferred_layout(&mut self, intents: &mut Vec<ClientIntent>) {
        match self.deferred_layout.take() {
            Some(DeferredLayoutOp::Preview(l)) => self.start_preview(l),
            Some(DeferredLayoutOp::Apply(l)) => self.apply_layout(l, intents),
            Some(DeferredLayoutOp::Cancel) => self.cancel_preview(),
            Some(DeferredLayoutOp::Reset) => self.reset_layout(intents),
            None => {}
        }
    }

    /// Settles a `set_stage_layout` answer. `raw` is the stored choice or the error body.
    pub fn handle_stage_layout_response(&mut self, op_id: &str, ok: bool, raw: &str) {
        let stored = if ok {
            serde_json::from_str::<StageLayoutRef>(raw).ok()
        } else {
            None
        };
        if self
            .preview
            .as_ref()
            .is_some_and(|p| p.saving_op.as_deref() == Some(op_id))
        {
            match stored {
                Some(layout) => {
                    self.state.stage_layout_saved = layout;
                    if let Some(p) = self.preview.take()
                        && let Some(ret) = p.return_focus
                    {
                        self.set_focused_node(Some(ret));
                    }
                }
                None => {
                    if let Some(p) = self.preview.as_mut() {
                        p.saving_op = None;
                        p.failed = true;
                        p.focus = StripFocus::Apply;
                    }
                }
            }
            return;
        }
        if let Some((reset_op, previous)) = self.reset_op.take() {
            if reset_op != op_id {
                self.reset_op = Some((reset_op, previous));
                return;
            }
            match stored {
                Some(layout) => self.state.stage_layout_saved = layout,
                None => {
                    self.state.stage_layout_saved = previous;
                    self.undo_toast = None;
                    self.state.toast = Some(ToastMessage {
                        text: "Could not reset the stage layout.".to_owned(),
                        tone: Tone::Danger,
                    });
                }
            }
        }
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
    fn stream_turns(&self) -> Vec<crate::stream::StreamTurn> {
        #[cfg(feature = "visual-fixture")]
        if self.demo.active {
            return self.demo.turns.clone();
        }
        crate::bridge::build_stream_turns(&self.state, self.now_ms)
    }

    /// Whether a run of the active branch is running or parked.
    fn run_busy(&self) -> bool {
        self.state
            .active_branch_id()
            .and_then(|b| self.state.active_runs.get(b))
            .is_some_and(|r| matches!(r.phase, RunPhase::Running | RunPhase::Parked))
    }

    /// Records an `Escape` that nothing else used. The second one within `ESCAPE_TWICE_MS`, with
    /// no run, an empty draft and no run stopped by `Escape` in the last `ESCAPE_AFTER_STOP_MS`,
    /// rewinds the last turn. Returns whether it did.
    fn escape_twice(&mut self, intents: &mut Vec<ClientIntent>) -> bool {
        if self.state.is_read_only_member() {
            return false;
        }
        let now = self.now_ms;
        let twice = self
            .last_escape_ms
            .is_some_and(|t| now.saturating_sub(t) <= ESCAPE_TWICE_MS);
        let after_stop = self
            .escape_stopped_ms
            .is_some_and(|t| now.saturating_sub(t) < ESCAPE_AFTER_STOP_MS);
        self.last_escape_ms = Some(now);
        let sid = self.state.session.as_ref().map_or("", |s| s.uid.as_str());
        let bid = self.state.active_branch_id().unwrap_or("main");
        let draft = self.composer.draft_for(sid, bid);
        let empty = draft.text.trim().is_empty() && draft.attachments.is_empty();
        if !twice || after_stop || !empty || self.run_busy() {
            return false;
        }
        let Some(nid) = self.last_user_turn() else {
            return false;
        };
        self.last_escape_ms = None;
        self.rewind_turn(nid, intents);
        true
    }

    /// Rewinds to before the turn `node_id`: the head moves to before it and its prompt returns
    /// to the composer. When the turn changed files, the rollback dialog opens first.
    fn rewind_turn(&mut self, node_id: i64, intents: &mut Vec<ClientIntent>) {
        self.open_rollback_preflight(node_id, true, intents);
    }

    /// Moves the head to before `node_id` and loads its prompt into the composer. A first turn
    /// has no parent, so its prompt opens as the edit that starts a new session.
    fn rewind_conversation(&mut self, node_id: i64, files: usize, record: Option<i64>, intents: &mut Vec<ClientIntent>) {
        let Some(node) = self.state.nodes.get(&node_id).cloned() else {
            return;
        };
        let Some(parent) = node.parent_id else {
            self.begin_fork_edit_for_node(node_id, intents);
            return;
        };
        let (Some(sid), Some(bid)) = (
            self.state.session.as_ref().map(|s| s.uid.clone()),
            self.state.active_branch_id().map(ToOwned::to_owned),
        ) else {
            return;
        };
        let Some(intent) = self.state.move_active_head(parent) else {
            return;
        };
        intents.push(intent);
        self.state.toast = None;
        let attachments = node
            .blobs
            .iter()
            .map(|b| DraftAttachment {
                id: format!("rewind-{}", b.recipe_hash),
                name: b.slot.clone(),
                mime: b.mime.clone(),
                byte_len: b.byte_len,
                state: AttachmentUploadState::Ready {
                    recipe_hash: b.recipe_hash.clone(),
                },
                size: b.image_size,
                preview: None,
            })
            .collect();
        self.composer.seed_branch_draft(&sid, &bid, node.body.clone(), attachments);
        self.composer.focused = true;
        intents.push(ClientIntent::FocusComposer);
        self.undo_toast = Some(UndoToast {
            text: match files {
                0 => "Rewound".to_owned(),
                1 => "Rewound 1 file".to_owned(),
                n => format!("Rewound {n} files"),
            },
            action_label: "Undo".to_owned(),
            action: "turn:undo_rewind".to_owned(),
            payload: record.map(|r| r.to_string()).unwrap_or_default(),
            until_ms: self.now_ms.saturating_add(UNDO_TOAST_MS),
            tone: Tone::Success,
        });
    }

    /// Moves the head back once the file rollback of a rewind is the branch head.
    fn finish_pending_rewind(&mut self) {
        let Some(p) = self.pending_rewind.as_ref() else {
            return;
        };
        if self.state.active_branch().and_then(|b| b.head_node_id) != Some(p.record) {
            return;
        }
        let PendingRewind { record, node_id, files } = self.pending_rewind.take().unwrap_or(PendingRewind {
            record: 0,
            node_id: 0,
            files: 0,
        });
        let mut intents = Vec::new();
        self.rewind_conversation(node_id, files, Some(record), &mut intents);
        self.frame_intents.extend(intents);
    }

    /// Opens the undo review of a rewind's file rollback once the head is back on its record.
    fn finish_pending_undo_rewind(&mut self, intents: &mut Vec<ClientIntent>) {
        let Some((record, asked_rev)) = self.pending_undo_rewind else {
            return;
        };
        // The head moves on the client at once. Only a newer revision says the server moved it.
        let moved = self
            .state
            .active_branch()
            .is_some_and(|b| b.head_node_id == Some(record) && b.rev > asked_rev);
        if !moved {
            return;
        }
        self.pending_undo_rewind = None;
        self.handle_hit_action("rollback:undo", &record.to_string(), intents);
    }

    /// Tracks what a hidden page should flag: a run that waits for the reader, or one that ended.
    fn sync_away(&mut self) {
        if !self.page_hidden {
            self.away = None;
            return;
        }
        let branch = self.state.active_branch_id().unwrap_or("main").to_owned();
        let waiting = self.state.has_pending_approval()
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

    /// Opens a rollback preflight for the range that ends at the head and starts after the parent
    /// of `node_id` (section 15.2).
    fn open_rollback_for_node(&mut self, node_id: i64, intents: &mut Vec<ClientIntent>) {
        self.open_rollback_preflight(node_id, false, intents);
    }

    fn open_rollback_preflight(&mut self, node_id: i64, rewind: bool, intents: &mut Vec<ClientIntent>) {
        if self.state.is_read_only_member() {
            return;
        }
        self.state.card_menu_open = None;
        if self.state.run_blocks_rollback() {
            self.state.toast = Some(ToastMessage {
                text: "Stop the run first. A running tool can write the same files.".to_owned(),
                tone: Tone::Warning,
            });
            return;
        }
        let Some(node) = self.state.nodes.get(&node_id) else {
            return;
        };
        let anchor = node.parent_id;
        let Some(tip) = self.state.active_branch().and_then(|b| b.head_node_id) else {
            return;
        };
        self.request_rollback_preflight(
            RollbackRequest::Range { anchor, tip },
            Some(node_id),
            intents,
        );
        if let Some(p) = self.rollback_pending.as_mut() {
            p.rewind = rewind;
        }
    }

    fn request_rollback_preflight(
        &mut self,
        request: RollbackRequest,
        node_id: Option<i64>,
        intents: &mut Vec<ClientIntent>,
    ) {
        let Some(session) = self.state.session.as_ref() else {
            return;
        };
        let session_uid = session.uid.clone();
        let branch_id = self.state.active_branch_id().unwrap_or("main").to_owned();
        intents.push(match &request {
            RollbackRequest::Range { anchor, tip } => ClientIntent::RollbackPreflight {
                session_uid,
                branch_id,
                anchor: *anchor,
                tip: *tip,
            },
            RollbackRequest::Undo { record } => ClientIntent::RollbackUndoPreflight {
                session_uid,
                branch_id,
                record: *record,
            },
        });
        self.rollback_pending = Some(PendingPreflight {
            session_uid: self
                .state
                .session
                .as_ref()
                .map_or_else(String::new, |s| s.uid.clone()),
            branch_id: self.state.active_branch_id().unwrap_or("main").to_owned(),
            request,
            node_id,
            started_ms: self.now_ms,
            return_focus: self.focused_node_id.or(node_id),
            rewind: false,
        });
    }

    /// Settles a preflight. `NoTrackedFiles` shows a toast; `RunActive` opens the read-only blocker
    /// review in `RollbackDialog` so the user can inspect blocking runs without applying.
    pub fn handle_rollback_plan(&mut self, plan: FileRollbackPlan) {
        let Some(pending) = self.rollback_pending.take() else {
            return;
        };
        if !self.pending_matches_path(&pending) {
            self.state.rollback_checking = None;
            return;
        }
        self.state.rollback_checking = None;
        let rewind_node = pending.node_id.filter(|_| pending.rewind);
        if plan.blocked == Some(FileRollbackBlocked::NoTrackedFiles) {
            // A rewind with no file changes needs no dialog: it is undone with one key.
            if let Some(nid) = rewind_node {
                let mut intents = Vec::new();
                self.rewind_conversation(nid, 0, None, &mut intents);
                self.frame_intents.extend(intents);
                return;
            }
            self.state.toast = Some(ToastMessage {
                text: "No file changes to roll back in these steps.".to_owned(),
                tone: Tone::Default,
            });
            return;
        }
        self.rollback_queued = Some((plan, pending.request, pending.return_focus, rewind_node));
        self.activate_queued_rollback();
    }

    fn activate_queued_rollback(&mut self) {
        if self.rollback.is_some() || self.dialogs.is_open() {
            return;
        }
        let Some((plan, request, return_focus, rewind_node)) = self.rollback_queued.take() else {
            return;
        };
        self.host_menu_open = false;
        self.gallery = None;
        self.panels_state.menu = None;
        let mut dialog = RollbackDialog::open(plan, request, &self.state, self.now_ms, return_focus);
        dialog.set_rewind(rewind_node);
        self.rollback = Some(dialog);
    }

    /// Whether a preflight still belongs to the session and branch on screen.
    fn pending_matches_path(&self, pending: &PendingPreflight) -> bool {
        self.state
            .session
            .as_ref()
            .is_some_and(|s| s.uid == pending.session_uid)
            && self.state.active_branch_id() == Some(pending.branch_id.as_str())
    }

    /// A preflight that failed shows an error toast with `Retry`.
    pub fn handle_rollback_preflight_error(&mut self, message: &str) {
        let Some(pending) = self.rollback_pending.take() else {
            return;
        };
        if !self.pending_matches_path(&pending) {
            self.state.rollback_checking = None;
            return;
        }
        self.state.rollback_checking = None;
        let text = format!(
            "Could not check the files: {}.",
            message.trim_end_matches('.')
        );
        self.rollback_retry = Some(pending);
        self.undo_toast = Some(UndoToast {
            text,
            action_label: "Retry".to_owned(),
            action: "rollback:retry".to_owned(),
            payload: String::new(),
            until_ms: self.now_ms.saturating_add(10_000),
            tone: Tone::Danger,
        });
    }

    /// Stores a compare for the open dialog.
    pub fn handle_rollback_diff(
        &mut self,
        path: &str,
        from: FileRollbackVersion,
        to: FileRollbackVersion,
        result: Result<FileRollbackDiff, String>,
    ) {
        let Some(tab) = DiffTab::from_versions(from, to) else {
            return;
        };
        if let Some(d) = self.rollback.as_mut() {
            let load = match result {
                Ok(diff) => DiffLoad::Ready(diff),
                Err(e) => DiffLoad::Failed(e),
            };
            d.diffs.insert((path.to_owned(), tab), load);
        }
    }

    fn sync_rollback_diffs(&mut self) {
        let Some(d) = self.rollback.as_mut() else {
            return;
        };
        let Some((path, tab)) = d.wanted_diff() else {
            return;
        };
        let Some(session) = self.state.session.as_ref() else {
            return;
        };
        d.diffs.insert((path.clone(), tab), DiffLoad::Loading);
        let (from, to) = tab.versions();
        self.frame_intents.push(ClientIntent::RollbackDiff {
            session_uid: session.uid.clone(),
            branch_id: self.state.active_branch_id().unwrap_or("main").to_owned(),
            plan_id: d.plan.plan_id.clone(),
            path,
            from,
            to,
        });
    }

    fn apply_rollback(&mut self, intents: &mut Vec<ClientIntent>) {
        let now = self.now_ms;
        let Some(session_uid) = self.state.session.as_ref().map(|s| s.uid.clone()) else {
            return;
        };
        let branch_id = self.state.active_branch_id().unwrap_or("main").to_owned();
        let op_id = self.state.next_op_id();
        let Some(d) = self.rollback.as_mut() else {
            return;
        };
        if !d.can_apply(now) {
            return;
        }
        d.phase = RollbackPhase::Applying {
            op_id: op_id.clone(),
        };
        intents.push(ClientIntent::FileRollback {
            session_uid,
            branch_id,
            plan_id: d.plan.plan_id.clone(),
            plan_fp: d.plan.plan_fp.clone(),
            choices: d.selections(),
            op_id,
        });
    }

    fn close_rollback(&mut self) {
        if let Some(d) = self.rollback.take() {
            if let Some(ret) = d.return_focus {
                self.set_focused_node(Some(ret));
            }
            if let Some(active) = self.dialogs.active.as_mut() {
                active.opened_at_ms = self.now_ms;
            }
        }
    }

    /// Settles `file_rollback`. Success closes the dialog and focuses the record card. A refusal
    /// keeps the dialog with the reason and "Check again".
    pub fn handle_rollback_apply_response(&mut self, op_id: &str, ok: bool, raw: &str) {
        let matches = self.rollback.as_ref().is_some_and(|d| {
            d.phase
                == RollbackPhase::Applying {
                    op_id: op_id.to_owned(),
                }
        });
        if !matches {
            return;
        }
        let parsed: Value = serde_json::from_str(raw).unwrap_or(Value::Null);
        if ok && let Ok(result) = serde_json::from_value::<FileRollbackResult>(parsed.clone()) {
            self.state
                .apply_rollback_outcomes(result.record_node_id, &result.outcomes);
            let rewind = self.rollback.as_ref().and_then(RollbackDialog::rewinds_conversation);
            if let Some(d) = self.rollback.as_mut() {
                d.return_focus = Some(result.record_node_id);
            }
            self.close_rollback();
            self.transcript_scroll.follow_tail = true;
            if let Some(node_id) = rewind {
                use FileRollbackOutcome::*;
                let files = result
                    .outcomes
                    .iter()
                    .filter(|o| matches!(o.outcome, Restored | Deleted | Recreated | Pending))
                    .count();
                self.pending_rewind = Some(PendingRewind {
                    record: result.record_node_id,
                    node_id,
                    files,
                });
                self.finish_pending_rewind();
                return;
            }
            self.show_rollback_receipt(result.record_node_id);
            return;
        }
        let code = parsed
            .get("code")
            .and_then(Value::as_str)
            .unwrap_or("rejected")
            .to_owned();
        let message = parsed
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("Request failed")
            .to_owned();
        if let Some(d) = self.rollback.as_mut() {
            d.phase = RollbackPhase::Refused { code, message };
            d.focus = RollbackFocus::Approve;
        }
    }

    fn rollback_view_is(&self, session_uid: &str, branch_id: &str) -> bool {
        self.state
            .session
            .as_ref()
            .is_some_and(|s| s.uid == session_uid)
            && self.state.active_branch_id() == Some(branch_id)
    }

    fn show_rollback_receipt(&mut self, node_id: i64) {
        let Some(rows) = self.state.rollback_rows.get(&node_id) else {
            return;
        };
        use FileRollbackOutcome::*;
        let pending = rows.iter().any(|row| row.outcome == Some(Pending));
        self.pending_rollback_toast = pending
            .then(|| {
                let session = self.state.session.as_ref()?.uid.clone();
                let branch = self.state.active_branch_id()?.to_owned();
                Some((session, branch, node_id))
            })
            .flatten();
        let (text, label, action, tone) = if pending {
            (
                "Rolling back files".to_owned(),
                "View",
                "rollback:focus_record",
                Tone::Default,
            )
        } else if rows
            .iter()
            .any(|row| matches!(row.outcome, Some(Stale | Failed)))
        {
            (
                "Review rollback results".to_owned(),
                "View",
                "rollback:focus_record",
                Tone::Warning,
            )
        } else {
            let restored = rows
                .iter()
                .filter(|row| matches!(row.outcome, Some(Restored | Deleted | Recreated)))
                .count();
            if restored == 0 {
                self.undo_toast = None;
                return;
            }
            let files = if restored == 1 { "file" } else { "files" };
            (
                format!("{restored} {files} rolled back"),
                "Undo",
                "rollback:undo",
                Tone::Success,
            )
        };
        self.undo_toast = Some(UndoToast {
            text,
            action_label: label.to_owned(),
            action: action.to_owned(),
            payload: node_id.to_string(),
            until_ms: self.now_ms.saturating_add(6000),
            tone,
        });
    }

    /// Opens side-by-side read-only compare for `branch_id` without moving active head or starting
    /// a run.
    fn open_compare_branch(&mut self, branch_id: &str) {
        let active = self.state.active_branch_id().unwrap_or("main");
        let target = if !branch_id.is_empty() && branch_id != active {
            Some(branch_id.to_owned())
        } else {
            self.state
                .branches
                .keys()
                .find(|id| id.as_str() != active)
                .cloned()
        };
        let Some(target) = target else {
            return;
        };
        let split = StageLayoutRef::Builtin {
            template_id: BuiltinStageLayout::SplitCompare,
        };
        if self.state.stage_layout_saved != split {
            self.compare.previous_layout = Some(self.state.stage_layout_saved.clone());
            self.state.stage_layout_saved = split;
        }
        if self.compare.branch_id.as_deref() != Some(target.as_str()) {
            self.compare.branch_id = Some(target);
            self.compare.state = None;
            self.compare.loading = None;
            self.compare.error = None;
        }
        self.compare.menu_open = false;
    }

    /// Loads the read only snapshot of the compared branch and folds the shared prefix.
    pub fn load_compare_snapshot(&mut self, mut snap: PathSnapshot) {
        if self.compare.branch_id.as_deref() != Some(snap.addr.branch.as_str()) {
            return;
        }
        snap.approvals.clear();
        snap.plugins.clear();
        snap.run = None;
        let mut cs = ClientState::new(self.state.safe_mode);
        cs.load_path_snapshot(snap);
        let active: Vec<i64> = self
            .state
            .active_branch_path()
            .iter()
            .filter(|n| n.kind != NodeKind::System)
            .map(|n| n.id)
            .collect();
        let other: Vec<i64> = cs
            .active_branch_path()
            .iter()
            .filter(|n| n.kind != NodeKind::System)
            .map(|n| n.id)
            .collect();
        let shared = active
            .iter()
            .zip(other.iter())
            .take_while(|(a, b)| a == b)
            .count();
        cs.compare_shared = shared
            .checked_sub(1)
            .and_then(|i| other.get(i))
            .map(|id| (*id, shared));
        self.compare.ahead = other.len() - shared;
        self.compare.behind = active.len() - shared;
        self.compare.state = Some(cs);
        self.compare.loading = None;
        self.compare.error = None;
        self.compare.scroll = VirtualListState::new();
    }

    /// A compare snapshot that failed to load shows its error with `Retry`.
    pub fn handle_compare_snapshot_error(&mut self, branch_id: &str, message: &str) {
        if self.compare.branch_id.as_deref() != Some(branch_id) {
            return;
        }
        self.compare.loading = None;
        self.compare.error = Some(message.trim().trim_end_matches('.').to_owned());
    }

    /// Handles the hit actions of layouts, panels, compare and rollback. Returns whether it did.
    fn handle_phase_two_hit(
        &mut self,
        action: &str,
        payload: &str,
        intents: &mut Vec<ClientIntent>,
    ) -> bool {
        match action {
            "layout:open_gallery" => {}
            "layout:undo_reset" => {
                self.undo_toast = None;
                if let Ok(previous) = serde_json::from_str::<StageLayoutRef>(payload) {
                    self.reset_op = None;
                    self.apply_layout(previous, intents);
                }
            }
            "gallery:close" => self.gallery = None,
            "gallery:noop" | "rollback:noop" | "panel:menu_noop" | "compare:menu_noop"
            | "card:menu_noop" | "tree:menu_noop" => {}
            "gallery:select" => {
                if let (Ok(idx), Some(g)) = (payload.parse::<usize>(), self.gallery.as_mut()) {
                    g.selected = idx;
                    g.focus = GalleryFocus::Grid;
                }
            }
            "gallery:preview" | "gallery:apply" => {
                let templates = gallery_templates(&self.state);
                let chosen = self.gallery.as_ref().and_then(|g| {
                    can_preview(&templates, g.selected, &self.state.stage_layout_saved)
                        .then(|| templates.get(g.selected).map(|t| t.layout.clone()))
                        .flatten()
                });
                if let Some(layout) = chosen {
                    if action == "gallery:preview" {
                        self.start_preview(layout);
                    } else {
                        self.apply_layout(layout, intents);
                    }
                }
            }
            "preview:back" => {}
            "preview:cancel" => self.cancel_preview(),
            "preview:apply" => {
                if let Some(layout) = self.preview.as_ref().map(|p| p.layout.clone()) {
                    self.apply_layout(layout, intents);
                }
            }
            "stage:tab" => {
                self.stage_tab = payload.to_owned();
                self.stage_tab_focused = true;
            }
            "stage:divider" => {
                if let Ok(idx) = payload.parse::<usize>() {
                    self.drag = self
                        .last_stage_solve
                        .as_ref()
                        .and_then(|s| s.dividers.get(idx).cloned());
                }
            }
            "fallback:reset_layout" => self.reset_layout(intents),
            "fallback:health" => {
                self.host_menu_open = true;
                self.state
                    .popover_expanded_details
                    .insert(payload.to_owned());
                let healthy = self
                    .state
                    .boundary
                    .records()
                    .into_iter()
                    .filter(|r| r.plugin_id == payload)
                    .all(|r| r.state == PluginHealthState::Healthy);
                if healthy {
                    self.state.toast = Some(ToastMessage {
                        text: format!("{payload} is healthy again."),
                        tone: Tone::Success,
                    });
                }
            }
            "fallback:details" => {
                if let Some((slot, tab)) = payload.split_once('|') {
                    let key = (slot.to_owned(), tab.to_owned());
                    if !self.panels_state.details_open.remove(&key) {
                        self.panels_state.details_open.insert(key);
                    }
                }
            }
            "panel:select_tab" => {
                if let Some((slot, tab)) = payload.split_once('|') {
                    self.panels_state
                        .active
                        .insert(slot.to_owned(), tab.to_owned());
                    self.panels_state.focus = Some(slot.to_owned());
                    self.panels_state.menu = None;
                }
            }
            "panel:overflow" | "panel:actions" => {
                let menu = if action == "panel:overflow" {
                    PanelMenu::Overflow
                } else {
                    PanelMenu::Actions
                };
                let open = Some((payload.to_owned(), menu));
                self.panels_state.menu = if self.panels_state.menu == open {
                    None
                } else {
                    open
                };
                self.panels_state.menu_scroll = 0.0;
            }
            "panel:toggle" => {
                self.panels_state.menu = None;
                match payload {
                    "sidebar.left" => {
                        self.panels.sidebar_left = false;
                        self.panels.drawer_left_open = false;
                    }
                    "sidebar.right" => {
                        self.panels.sidebar_right = false;
                        self.panels.drawer_right_open = false;
                        self.panels_state.opened_empty.remove("sidebar.right");
                    }
                    _ => {
                        self.panels.panel_bottom = false;
                        self.panels_state.opened_empty.remove("panel.bottom");
                    }
                }
            }
            "panel:hide" => {
                if let Some((slot, tab)) = payload.split_once('|') {
                    self.panels_state
                        .hidden
                        .insert((slot.to_owned(), tab.to_owned()));
                    self.panels_state.active.remove(slot);
                }
                self.panels_state.menu = None;
            }
            "panel:show_hidden" => {
                self.panels_state.hidden.retain(|(s, _)| s != payload);
                self.panels_state.menu = None;
            }
            "panel:owner" => {
                self.panels_state.menu = None;
                self.host_menu_open = true;
                self.state
                    .popover_expanded_details
                    .insert(payload.to_owned());
            }
            "toast:action" => {
                if let Some(t) = self.undo_toast.take() {
                    self.handle_hit_action(&t.action, &t.payload, intents);
                }
            }
            "compare:menu" => self.compare.menu_open = !self.compare.menu_open,
            "compare:exit" => {
                self.compare.menu_open = false;
                self.state.stage_layout_saved =
                    self.compare.previous_layout.take().unwrap_or_default();
            }
            "compare:pick" => {
                self.compare.menu_open = false;
                if self.compare.branch_id.as_deref() != Some(payload) {
                    self.compare.branch_id = Some(payload.to_owned());
                    self.compare.state = None;
                    self.compare.loading = None;
                    self.compare.error = None;
                }
            }
            "compare:retry" => {
                self.compare.error = None;
                self.compare.loading = None;
            }
            "compare:toggle_raw" => {
                if let (Ok(nid), Some(cs)) = (payload.parse::<i64>(), self.compare.state.as_mut())
                    && !cs.raw_toggles.insert(nid)
                {
                    cs.raw_toggles.remove(&nid);
                }
            }
            "compare:focus" => {
                self.compare.focused_node = payload.parse::<i64>().ok();
                self.compare.has_focus = true;
            }
            "compare:toggle_reasoning" => {
                if let Some(cs) = self.compare.state.as_mut()
                    && let Some(nid) = payload
                        .strip_prefix("reason-")
                        .and_then(|s| s.parse::<i64>().ok())
                {
                    let next = !cs
                        .reasoning_expand_overrides
                        .get(&nid)
                        .copied()
                        .unwrap_or(false);
                    cs.reasoning_expand_overrides.insert(nid, next);
                }
            }
            "compare:jump_latest" => self.compare.scroll.follow_tail = true,
            "card:menu" => {
                if let Ok(cid) = payload.parse::<i64>() {
                    self.state.card_menu_open = if self.state.card_menu_open == Some(cid) {
                        None
                    } else {
                        Some(cid)
                    };
                    self.set_focused_node(Some(cid));
                }
            }
            "rollback:open" => {
                if let Ok(nid) = payload.parse::<i64>() {
                    self.open_rollback_for_node(nid, intents);
                }
            }
            "rollback:open_range" => {
                if let Some((a, t)) = payload.split_once(':')
                    && let (Ok(anchor), Ok(tip)) = (a.parse::<i64>(), t.parse::<i64>())
                {
                    if self.state.run_blocks_rollback() {
                        self.state.toast = Some(ToastMessage {
                            text: "Stop the run first. A running tool can write the same files."
                                .to_owned(),
                            tone: Tone::Warning,
                        });
                    } else {
                        self.request_rollback_preflight(
                            RollbackRequest::Range {
                                anchor: Some(anchor),
                                tip,
                            },
                            None,
                            intents,
                        );
                    }
                }
            }
            "rollback:retry" => {
                if let Some(p) = self.rollback_retry.take() {
                    self.request_rollback_preflight(p.request, p.node_id, intents);
                }
            }
            "rollback:undo" => {
                if let Ok(record) = payload.parse::<i64>()
                    && !self.state.is_archived_rollback(record)
                {
                    if self.state.run_blocks_rollback() {
                        self.state.toast = Some(ToastMessage {
                            text: "Stop the run first. A running tool can write the same files."
                                .to_owned(),
                            tone: Tone::Warning,
                        });
                    } else {
                        self.request_rollback_preflight(
                            RollbackRequest::Undo { record },
                            Some(record),
                            intents,
                        );
                    }
                }
            }
            "rollback:focus_record" => {
                if let Ok(record) = payload.parse::<i64>() {
                    self.set_focused_node(Some(record));
                    self.transcript_scroll.follow_tail = false;
                    self.transcript_scroll.anchor_id = Some(format!("rb-{record}"));
                    self.transcript_scroll.anchor_offset_in_item = 0.0;
                }
            }
            "rollback:save_menu" => {
                if let Ok(record) = payload.parse::<i64>()
                    && !self.state.rollback_save_open.remove(&record)
                {
                    self.state.rollback_save_open.insert(record);
                }
            }
            "rollback:save_blob" => {
                if let Some((hash, path)) = payload.split_once('|') {
                    let file_name = path.rsplit('/').next().unwrap_or(path).to_owned();
                    intents.push(ClientIntent::DownloadBlob {
                        hash: hash.to_owned(),
                        file_name,
                    });
                }
            }
            "rollback:cancel" => {
                if self.rollback.as_ref().is_some_and(|d| !d.is_applying()) {
                    self.close_rollback();
                }
            }
            "rollback:apply" => self.apply_rollback(intents),
            "rollback:mode" => {
                if let Some(d) = self.rollback.as_mut() {
                    d.files_only = payload == "files";
                }
            }
            "rollback:check_again" => {
                if let Some(d) = self.rollback.take() {
                    self.request_rollback_preflight(d.request, None, intents);
                    if let Some(p) = self.rollback_pending.as_mut() {
                        p.return_focus = d.return_focus;
                    }
                }
            }
            "rollback:toggle" => {
                if let Some(d) = self.rollback.as_mut() {
                    d.toggle_ready(payload);
                }
            }
            "rollback:open_file" => {
                let vw = self.last_viewport.0;
                if let Some(d) = self.rollback.as_mut() {
                    d.focus = RollbackFocus::FileList;
                    d.open_file(payload, vw);
                }
            }
            "rollback:toggle_already" => {
                if let Some(d) = self.rollback.as_mut() {
                    d.already_open = !d.already_open;
                }
            }
            "rollback:toggle_details" => {
                if let Some(d) = self.rollback.as_mut() {
                    d.details_open = !d.details_open;
                    d.focus = RollbackFocus::Details;
                }
            }
            "rollback:back" => {
                if let Some(d) = self.rollback.as_mut() {
                    d.narrow_compare = false;
                }
            }
            "rollback:tab" => {
                if let Some(d) = self.rollback.as_mut() {
                    d.tab = match payload {
                        "since_agent" => DiffTab::SinceAgent,
                        "agents_change" => DiffTab::AgentsChange,
                        _ => DiffTab::IfRestored,
                    };
                    d.diff_scroll = 0.0;
                    d.focus = RollbackFocus::DiffTabs;
                }
            }
            "rollback:choose" => {
                if let Some(d) = self.rollback.as_mut()
                    && let Some((choice, path)) = payload.split_once('|')
                {
                    let c = if choice == "restore_before" {
                        FileRollbackChoice::RestoreBefore
                    } else {
                        FileRollbackChoice::KeepCurrent
                    };
                    d.set_choice(path, c);
                    d.focus = RollbackFocus::Choice;
                }
            }
            "rollback:copy_hash" => {
                intents.push(ClientIntent::CopyText {
                    text: payload.to_owned(),
                });
            }
            "rollback:diff_area" => {}
            _ => return false,
        }
        true
    }

    /// Keys for the rollback dialog, the gallery, the preview strip and the stage shortcuts.
    /// Returns `None` when the key is not theirs.
    #[allow(clippy::too_many_arguments)]
    fn route_phase_two_key(
        &mut self,
        mod_primary: bool,
        ctrl: bool,
        alt: bool,
        shift: bool,
        key: &str,
        repeat: bool,
    ) -> Option<Vec<ClientIntent>> {
        let mut intents = Vec::new();
        let plain = !mod_primary && !ctrl && !alt && !shift;
        let lower = key.to_ascii_lowercase();
        let is_esc = key == "Escape" || key == "Esc";
        if let Some(d) = self.rollback.as_mut() {
            let vw = self.last_viewport.0;
            match d.handle_key(key, mod_primary, shift, repeat, self.now_ms, vw) {
                RollbackKeyOutcome::Nothing => {}
                RollbackKeyOutcome::Cancel => self.close_rollback(),
                RollbackKeyOutcome::Apply => self.apply_rollback(&mut intents),
                RollbackKeyOutcome::CheckAgain => {
                    self.handle_phase_two_hit("rollback:check_again", "", &mut intents);
                }
            }
            return Some(intents);
        }
        if self.dialogs.is_open() {
            return None;
        }
        if let Some(dlg) = self.apply_dialog.as_ref() {
            if is_esc {
                self.apply_dialog = None;
                return Some(intents);
            }
            if mod_primary
                && key == "Enter"
                && !repeat
                && self.now_ms.saturating_sub(dlg.opened_at_ms) >= 500
                && dlg.result.conflicts.is_empty()
                && dlg.result.message.is_empty()
            {
                self.handle_hit_action("worktree:apply_confirm", "", &mut intents);
                return Some(intents);
            }
            return Some(intents);
        }
        if self.archive_worktree_dialog.is_some() {
            if is_esc || (key == "Enter" && !repeat) {
                self.archive_worktree_dialog = None;
            }
            return Some(intents);
        }
        if !self.composer.focused
            && matches!(self.right_stage, crate::inspector::RightStageMode::Changes)
            && (plain || key == "@")
            && !repeat
        {
            let (_, files) = crate::bridge::build_changes(&self.state);
            if !files.is_empty() {
                let default_open = files.len() <= 3;
                let mut rows: Vec<(String, Option<usize>, Option<usize>)> = Vec::new();
                for f in &files {
                    rows.push((f.path.clone(), None, None));
                    let expanded = if default_open {
                        !self.collapsed_diffs.contains(&f.path)
                    } else {
                        self.expanded_diffs.contains(&f.path)
                    };
                    if expanded {
                        let limit = if self.full_diffs.contains(&f.path) {
                            usize::MAX
                        } else {
                            12
                        };
                        for (idx, l) in f.preview_lines.iter().take(limit).enumerate() {
                            if !l.is_hunk_sep {
                                rows.push((f.path.clone(), Some(idx), l.line_no));
                            }
                        }
                    }
                }
                let cur_pos = self.focused_diff_line.as_ref().and_then(|(fp, fidx)| {
                    rows.iter().position(|(p, idx, _)| {
                        p == fp && (*idx == Some(*fidx) || (*fidx == usize::MAX && idx.is_none()))
                    })
                });
                match lower.as_str() {
                    "j" | "arrowdown" => {
                        let next = cur_pos.map_or(0, |p| (p + 1).min(rows.len() - 1));
                        let (p, idx, _) = &rows[next];
                        self.focused_diff_line = Some((p.clone(), idx.unwrap_or(usize::MAX)));
                        return Some(intents);
                    }
                    "k" | "arrowup" => {
                        let prev = cur_pos.map_or(0, |p| p.saturating_sub(1));
                        let (p, idx, _) = &rows[prev];
                        self.focused_diff_line = Some((p.clone(), idx.unwrap_or(usize::MAX)));
                        return Some(intents);
                    }
                    "enter" => {
                        if let Some(pos) = cur_pos {
                            let path = rows[pos].0.clone();
                            self.handle_hit_action("diff:toggle_file", &path, &mut intents);
                            return Some(intents);
                        }
                    }
                    "@" => {
                        if let Some(pos) = cur_pos {
                            let (p, _, line_no) = rows[pos].clone();
                            self.insert_mention(&p, line_no, shift, &mut intents);
                            return Some(intents);
                        }
                    }
                    "z" => {
                        if let Some(pos) = cur_pos {
                            let path = rows[pos].0.clone();
                            self.handle_hit_action("diff:revert_file", &path, &mut intents);
                            return Some(intents);
                        }
                    }
                    "c" => {
                        if let Some(pos) = cur_pos {
                            let (p, idx, _) = &rows[pos];
                            let text = if let Some(line_idx) = idx {
                                files
                                    .iter()
                                    .find(|f| &f.path == p)
                                    .and_then(|f| f.preview_lines.get(*line_idx))
                                    .map_or_else(|| p.clone(), |l| l.text.clone())
                            } else {
                                p.clone()
                            };
                            intents.push(ClientIntent::CopyText { text });
                            return Some(intents);
                        }
                    }
                    _ => {}
                }
            }
        }
        if mod_primary && alt && !shift && key == "0" {
            if !repeat {
                self.reset_layout(&mut intents);
            }
            return Some(intents);
        }
        if self.gallery.is_some() {
            let count = gallery_templates(&self.state).len();
            let Some(g) = self.gallery.as_mut() else {
                return Some(intents);
            };
            if repeat && key == "Enter" {
                return Some(intents);
            }
            if is_esc {
                self.gallery = None;
            } else if key == "Tab" {
                let order = [
                    GalleryFocus::Grid,
                    GalleryFocus::Close,
                    GalleryFocus::Preview,
                    GalleryFocus::Apply,
                ];
                let pos = order.iter().position(|f| *f == g.focus).unwrap_or(0);
                let next = if shift { (pos + 3) % 4 } else { (pos + 1) % 4 };
                g.focus = order.get(next).copied().unwrap_or(GalleryFocus::Grid);
            } else if mod_primary && key == "Enter" {
                self.handle_phase_two_hit("gallery:apply", "", &mut intents);
            } else if key == "Enter" || (key == " " && g.focus != GalleryFocus::Grid) {
                match g.focus {
                    GalleryFocus::Grid | GalleryFocus::Preview => {
                        self.handle_phase_two_hit("gallery:preview", "", &mut intents);
                    }
                    GalleryFocus::Close => self.gallery = None,
                    GalleryFocus::Apply => {
                        self.handle_phase_two_hit("gallery:apply", "", &mut intents);
                    }
                }
            } else if g.focus == GalleryFocus::Grid && key.starts_with("Arrow") {
                g.move_selection(key, count);
            }
            return Some(intents);
        }
        if mod_primary && alt && !shift && lower == "g" {
            return Some(intents);
        }
        if let Some(p) = self.preview.as_mut()
            && p.focus != StripFocus::None
            && !p.is_saving()
        {
            if is_esc {
                self.cancel_preview();
                return Some(intents);
            }
            if mod_primary && key == "Enter" {
                self.handle_phase_two_hit("preview:apply", "", &mut intents);
                return Some(intents);
            }
            if key == "Tab" {
                p.focus = match (p.focus, shift) {
                    (StripFocus::Back, false) | (StripFocus::Apply, true) => StripFocus::Cancel,
                    (StripFocus::Cancel, false) => StripFocus::Apply,
                    (StripFocus::Cancel, true) => StripFocus::Back,
                    _ => StripFocus::Back,
                };
                return Some(intents);
            }
            if (key == "Enter" || key == " ") && plain && !repeat {
                let act = match p.focus {
                    StripFocus::Back => "preview:back",
                    StripFocus::Cancel => "preview:cancel",
                    _ => "preview:apply",
                };
                self.handle_phase_two_hit(act, "", &mut intents);
                return Some(intents);
            }
        }
        if is_esc {
            if self.compare.menu_open
                || self.panels_state.menu.is_some()
                || self.state.card_menu_open.is_some()
            {
                self.compare.menu_open = false;
                self.panels_state.menu = None;
                self.state.card_menu_open = None;
                return Some(intents);
            }
            return None;
        }
        if self.composer.focused {
            return None;
        }
        if plain && lower == "z" && !repeat {
            let target = self
                .focused_node_id
                .filter(|id| self.state.nodes.contains_key(id));
            // `z` on a focused turn rewinds to before it. On a step it rolls back the files.
            if let Some(nid) = target
                && self.state.nodes.get(&nid).is_some_and(|n| n.kind == NodeKind::User)
            {
                self.rewind_turn(nid, &mut intents);
                return Some(intents);
            }
            if let Some(nid) = target
                && self.state.range_has_fs_write(nid)
            {
                self.open_rollback_for_node(nid, &mut intents);
                return Some(intents);
            }
            return None;
        }
        if plain && key == "Enter" && self.compare.has_focus {
            if let Some(bid) = self.compare.branch_id.clone()
                && let Some(intent) = self.state.checkout_branch(&bid)
            {
                self.compare.has_focus = false;
                intents.push(intent);
            }
            return Some(intents);
        }
        if plain
            && matches!(key, "ArrowLeft" | "ArrowRight" | "Home" | "End")
            && let Some(slot) = self.panels_state.focus.clone()
        {
            let tabs = self.panel_tabs_for(&slot);
            if self.panels_state.step_tab(&slot, &tabs, key) {
                return Some(intents);
            }
        }
        None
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokens::TypeRole;

    /// A session with every kind of turn the work stream draws: forked prompts, reasoning,
    /// reads, a command, a file write, a denied call, a pending approval and a failed run.
    fn rich_app(narrow: bool) -> VfWebApp {
        let mut app = VfWebApp::new(ThemeMode::Light, false);
        let snap = serde_json::from_value(json!({
            "addr": {"session": "rich", "branch": "main"}, "head": 9, "rev": 3,
            "workspace": "/work/demo",
            "models": [{"id": "model-a", "efforts": ["low", "high"], "state": "loaded",
                    "resident_wired_bytes": 21400000000u64, "active_lanes": 0, "input_modalities": ["text"]},
                {"id": "model-b", "state": "cold", "input_modalities": ["text", "image"]}],
            "wired_limit_bytes": 192000000000u64,
            "selection": {"model": "model-a", "effort": "high"},
            "context": {"model": "model-a", "used": 40000, "window": 131072, "effective": 78000},
            "permissions": {"mode": "full-access", "sandbox": "workspace-write", "allow_network": false},
            "branches": [{"session_uid": "rich", "id": "main", "name": "main", "head_node_id": 9, "rev": 3, "updated_ms": 0},
                {"session_uid": "rich", "id": "alt", "name": "alt", "head_node_id": 10, "rev": 1, "updated_ms": 0}],
            "nodes": [
                {"id": 1, "session_uid": "rich", "kind": "user", "body": "first prompt", "created_ms": 0},
                {"id": 2, "session_uid": "rich", "parent_id": 1, "kind": "reasoning", "body": "thinking", "created_ms": 1,
                    "meta": {"duration_ms": 1200}},
                {"id": 3, "session_uid": "rich", "parent_id": 2, "kind": "tool_call", "gen_id": 1, "created_ms": 2,
                    "meta": {"tool": "bash", "args": {"command": "cargo test"}}},
                {"id": 4, "session_uid": "rich", "parent_id": 3, "kind": "tool_call", "gen_id": 1, "created_ms": 3,
                    "meta": {"tool": "write", "args": {"path": "src/lib.rs", "content": "x"}}},
                {"id": 5, "session_uid": "rich", "parent_id": 4, "kind": "assistant", "body": "Done `x` here.\n```rust\nfn a() {}\n```", "created_ms": 4,
                    "meta": {"ttft_ms": 800, "tok_s": 41.2}},
                {"id": 6, "session_uid": "rich", "parent_id": 5, "kind": "user", "body": "second prompt", "created_ms": 5},
                {"id": 7, "session_uid": "rich", "parent_id": 6, "kind": "tool_call", "gen_id": 2, "created_ms": 6,
                    "meta": {"tool": "write", "args": {"path": "denied.txt", "content": "y"}}},
                {"id": 8, "session_uid": "rich", "parent_id": 7, "call_node_id": 7, "kind": "tool_result", "body": "Denied", "created_ms": 7,
                    "meta": {"tool": "write", "status": "denied", "is_error": true}},
                {"id": 9, "session_uid": "rich", "parent_id": 8, "kind": "user", "body": "third prompt", "created_ms": 8,
                    "blobs": [{"slot": "shot.png", "recipe_hash": "00", "content_hash": "ab".repeat(32), "mime": "image/png", "byte_len": 4, "image_size": [10, 10]}]},
                {"id": 10, "session_uid": "rich", "parent_id": 8, "kind": "user", "body": "third prompt, other try", "created_ms": 9}
            ],
            "run": {"id": 3, "epoch": 1, "status": "failed"},
        }))
        .unwrap_or_else(|err| panic!("fixture snapshot: {err}"));
        app.load_path_snapshot(snap);
        app.state.run_failures.insert(
            "main".to_owned(),
            (3, "model: HTTP 501: The checkpoint adapter has no multimodal execution binding".to_owned()),
        );
        let page = serde_json::from_value(json!({"sessions": [
            {"uid": "rich", "workspace": "/work/demo", "title": "Rich", "archived": false, "meta_rev": 1,
                "branch_count": 2, "preview": "", "updated_ms": 1, "status": "failed"},
            {"uid": "other", "workspace": "/work/demo", "title": "Other", "archived": false, "meta_rev": 1,
                "branch_count": 1, "preview": "", "updated_ms": 1, "status": "idle"}
        ]}))
        .unwrap_or_else(|err| panic!("fixture page: {err}"));
        app.dispatch_ui_event(UiEvent::SessionsLoaded { page, now_ms: 10 });
        if narrow {
            app.turn_menu = Some(1);
        }
        app
    }


    fn seed_queue(app: &mut VfWebApp, n: usize) {
        let draft = app.composer.drafts.entry(("rich".to_owned(), "main".to_owned())).or_default();
        draft.queued = (0..n)
            .map(|i| crate::composer::QueuedMessage {
                id: format!("q-{i}"),
                text: format!("follow up {i}"),
                attachments: Vec::new(),
            })
            .collect();
    }

    fn esc(app: &mut VfWebApp) -> Vec<ClientIntent> {
        app.route_key_down(false, false, false, false, "Escape".to_owned(), "rich", "main").1
    }

    fn rewind_preflight(intents: &[ClientIntent]) -> bool {
        intents.iter().any(|i| {
            matches!(i, ClientIntent::RollbackPreflight { anchor: Some(8), tip: 9, .. })
        })
    }

    #[test]
    fn escape_twice_rewinds_the_last_turn_but_not_right_after_an_escape_stopped_a_run() {
        let mut app = rich_app(false);
        let _ = app.render_frame(1440.0, 900.0, 1.0);
        app.now_ms = 10_000;
        assert!(esc(&mut app).is_empty());
        app.now_ms += 500;
        assert!(!rewind_preflight(&esc(&mut app)), "presses 500 ms apart are not a double press");
        app.now_ms += ESCAPE_TWICE_MS;
        assert!(rewind_preflight(&esc(&mut app)), "two presses within 400 ms rewind the last turn");
        assert!(app.rollback_pending.as_ref().is_some_and(|p| p.rewind && p.node_id == Some(9)));

        // An Escape that stopped a run blocks the double press for 1000 ms.
        let mut app = rich_app(false);
        let _ = app.render_frame(1440.0, 900.0, 1.0);
        app.now_ms = 20_000;
        app.escape_stopped_ms = Some(app.now_ms);
        app.last_escape_ms = Some(app.now_ms);
        app.now_ms += 200;
        assert!(!rewind_preflight(&esc(&mut app)));
        app.now_ms += 200;
        assert!(!rewind_preflight(&esc(&mut app)));
        app.now_ms += ESCAPE_AFTER_STOP_MS;
        let _ = esc(&mut app);
        app.now_ms += 100;
        assert!(rewind_preflight(&esc(&mut app)), "after 1000 ms the double press works again");

        // A draft in the composer keeps Escape from rewinding.
        let mut app = rich_app(false);
        app.composer.set_draft_text("rich", "main", "draft".to_owned());
        app.now_ms = 30_000;
        let _ = esc(&mut app);
        app.now_ms += 100;
        assert!(!rewind_preflight(&esc(&mut app)));
    }

    fn no_files_plan() -> FileRollbackPlan {
        serde_json::from_value(json!({
            "kind": "file_rollback_plan", "plan_id": "p1", "plan_fp": "f1",
            "range": {"anchor_node_id": 8, "tip_node_id": 9, "steps": 1, "first_step": 9},
            "files": [], "untracked": [], "blocked": "no_tracked_files"
        }))
        .unwrap_or_else(|err| panic!("plan: {err}"))
    }

    fn files_plan(untracked: usize) -> FileRollbackPlan {
        serde_json::from_value(json!({
            "kind": "file_rollback_plan", "plan_id": "p2", "plan_fp": "f2",
            "range": {"anchor_node_id": 8, "tip_node_id": 9, "steps": 1, "first_step": 9},
            "files": [{"path": "src/lib.rs", "change": "modified", "status": "clean",
                "default_choice": "restore_before", "call_node_ids": [4], "binary": false,
                "before": {"hash": "a1", "bytes": 10, "lines": 1},
                "after": {"hash": "b2", "bytes": 12, "lines": 1},
                "current": {"hash": "b2", "bytes": 12, "lines": 1}}],
            "untracked": (0..untracked).map(|i| json!({"call_node_id": 3, "tool": "bash", "summary": format!("cmd {i}")})).collect::<Vec<_>>(),
            "blocked": null
        }))
        .unwrap_or_else(|err| panic!("plan: {err}"))
    }

    #[test]
    fn a_rewind_without_file_changes_moves_the_head_loads_the_prompt_and_undoes() {
        let mut app = rich_app(false);
        let mut intents = Vec::new();
        assert!(app.handle_hit_action("turn:rewind", "9", &mut intents));
        assert!(rewind_preflight(&intents));
        app.handle_rollback_plan(no_files_plan());
        assert!(app.rollback.is_none(), "no dialog without file changes");
        assert!(app.frame_intents.iter().any(|i| matches!(i, ClientIntent::MoveHead { target_node_id: 8, .. })));
        assert_eq!(app.composer.draft_for("rich", "main").text, "third prompt");
        let toast = app.undo_toast.clone().unwrap_or_else(|| panic!("undo toast"));
        assert_eq!((toast.text.as_str(), toast.action_label.as_str()), ("Rewound", "Undo"));
        app.frame_intents.clear();
        let mut intents = Vec::new();
        assert!(app.handle_hit_action("toast:action", "", &mut intents));
        assert!(intents.iter().any(|i| matches!(i, ClientIntent::MoveHead { target_node_id: 9, .. })), "Undo moves the head back");
        assert!(app.composer.draft_for("rich", "main").text.is_empty());
    }

    #[test]
    fn a_rewind_with_file_changes_offers_conversation_or_files_and_moves_back_after_the_rollback() {
        let mut app = rich_app(false);
        let mut intents = Vec::new();
        app.handle_hit_action("turn:rewind", "9", &mut intents);
        app.handle_rollback_plan(files_plan(2));
        let dialog = app.rollback.as_ref().unwrap_or_else(|| panic!("dialog"));
        assert_eq!(dialog.rewinds_conversation(), Some(9));
        assert_eq!(dialog.approve_label(), "Rewind");
        assert_eq!(
            crate::rollback::untracked_warning(&dialog.plan).as_deref(),
            Some("2 files changed by commands are not restored.")
        );
        let frame = app.render_frame(1440.0, 900.0, 1.0);
        let texts: Vec<String> = frame.scene.commands.iter().filter_map(|c| match c {
            vf_gpui::scene::DrawCommand::Text { text, .. } => Some(text.clone()),
            _ => None,
        }).collect();
        for want in ["Rewind?", "Conversation and files", "Files only", "Rewind",
            "Moves the conversation back to before this message and restores 1 file."] {
            assert!(texts.iter().any(|t| t == want), "{want} is drawn");
        }
        assert_eq!(texts.iter().filter(|t| t.contains("changed by commands")).count(), 1, "one warning line");
        for gone in ["Range", "What happens", "Conflicts", "not undone", "The conversation stays."] {
            assert!(!texts.iter().any(|t| t.contains(gone)), "{gone} is not drawn in a rewind");
        }
        // The rewind review keeps its words to the switch, one sentence, the warning and the buttons.
        let dialog_only = {
            let theme = app.theme.clone();
            let mode = app.mode;
            let measurer = crate::browser_measure::LiveMeasurer::new(&app.measurer);
            let mut scene = vf_gpui::scene::SceneBuilder::new(1440.0, 900.0, 1.0);
            let Some(dialog) = app.rollback.as_mut() else { panic!("dialog") };
            crate::rollback::render_rollback(dialog, 1, 1440.0, 900.0, 0, false, &theme, mode, &measurer, &mut scene);
            scene.finish()
        };
        crate::ui::assert_chrome_copy_whitelist(
            &dialog_only,
            None,
            &["src/lib.rs"],
            &["Rewind?", "Conversation and files", "Files only", "Cancel", "Rewind", "Mod+Enter",
                "Restore before", "Moves the conversation back to before this message and restores 1 file.",
                "2 files changed by commands are not restored."],
        );
        assert!(frame.scene.hit_regions.iter().any(|h| h.action == "rollback:mode" && h.payload == "files"));
        app.handle_hit_action("rollback:mode", "files", &mut intents);
        let dialog = app.rollback.as_ref().unwrap_or_else(|| panic!("dialog"));
        assert_eq!((dialog.approve_label().as_str(), dialog.rewinds_conversation()), ("Roll back files", None));
        assert_eq!(crate::rollback::rewind_fact(dialog), "Restores 1 file. The conversation stays.");
        app.handle_hit_action("rollback:mode", "conversation", &mut intents);

        // The rollback lands as the new head, then the conversation moves back with one undo.
        app.rollback = None;
        app.pending_rewind = Some(PendingRewind { record: 11, node_id: 9, files: 1 });
        app.finish_pending_rewind();
        assert!(app.pending_rewind.is_some(), "waits until the record is the head");
        if let Some(b) = app.state.branches.get_mut("main") {
            b.head_node_id = Some(11);
        }
        app.finish_pending_rewind();
        assert!(app.frame_intents.iter().any(|i| matches!(i, ClientIntent::MoveHead { target_node_id: 8, .. })));
        let toast = app.undo_toast.clone().unwrap_or_else(|| panic!("toast"));
        assert_eq!((toast.text.as_str(), toast.payload.as_str()), ("Rewound 1 file", "11"));

        // Undo moves the head back first. The undo review waits for the server to confirm it,
        // because the review reads the record on the path of the head.
        let mut intents = Vec::new();
        app.handle_hit_action("toast:action", "", &mut intents);
        assert!(intents.iter().any(|i| matches!(i, ClientIntent::MoveHead { target_node_id: 11, .. })));
        assert!(!intents.iter().any(|i| matches!(i, ClientIntent::RollbackUndoPreflight { .. })), "no review in the same frame");
        let mut later = Vec::new();
        app.finish_pending_undo_rewind(&mut later);
        assert!(later.is_empty(), "the client's own head move is not the server's");
        if let Some(b) = app.state.branches.get_mut("main") {
            b.head_node_id = Some(11);
            b.rev += 1;
        }
        app.finish_pending_undo_rewind(&mut later);
        assert!(later.iter().any(|i| matches!(i, ClientIntent::RollbackUndoPreflight { record: 11, .. })));
    }

    #[test]
    fn a_wrapping_draft_grows_the_text_area_without_moving_the_deck_bottom() {
        let mut app = rich_app(false);
        let anchor = |app: &mut VfWebApp| {
            let frame = app.render_frame(1440.0, 900.0, 1.0);
            frame.scene.dom_anchors.iter().find(|a| a.id == "vf-composer").map(|a| a.rect)
        };
        let Some(one) = anchor(&mut app) else { panic!("composer anchor") };
        app.composer.set_draft_text("rich", "main", "line one\nline two\nline three".to_owned());
        let Some(three) = anchor(&mut app) else { panic!("composer anchor") };
        assert!((three.h - one.h - 2.0 * TypeRole::Prompt.metrics().line_height).abs() < 0.5, "{one:?} {three:?}");
        assert!((three.y + three.h - (one.y + one.h)).abs() < 0.5, "the text area grows upward");
        app.composer.set_draft_text("rich", "main", "line\n".repeat(200));
        let Some(capped) = anchor(&mut app) else { panic!("composer anchor") };
        assert!(capped.h <= 900.0 * 0.4 + 1.0, "growth stops at 40 percent of the stage ({})", capped.h);
    }

    #[test]
    fn a_short_queued_run_that_ends_before_its_ack_still_sends_the_next_item() {
        let mut app = rich_app(false);
        seed_queue(&mut app, 1);
        let target = SendTarget {
            kind: SubmitKind::Prompt,
            turn_key: "t-1".to_owned(),
            head_node_id: Some(9),
            op_id: "op-q".to_owned(),
        };
        let item = crate::composer::QueuedMessage { id: "q-x".to_owned(), text: "earlier".to_owned(), attachments: Vec::new() };
        app.composer.begin_pending_queued_send("rich", "main", target, item);
        app.state.mark_run_terminal(77);
        app.handle_prompt_response("op-q", true, false, None, Some(77));
        assert!(
            app.frame_intents.iter().any(|i| matches!(i, ClientIntent::Submit { text, .. } if text == "follow up 0")),
            "{:?}",
            app.frame_intents
        );
    }

    #[test]
    fn a_rewound_prompt_keeps_its_images() {
        let mut app = rich_app(false);
        let mut intents = Vec::new();
        app.rewind_conversation(9, 0, None, &mut intents);
        let draft = app.composer.draft_for("rich", "main");
        assert_eq!(draft.text, "third prompt");
        assert_eq!(draft.attachments.len(), 1);
        assert_eq!(draft.attachments[0].state, AttachmentUploadState::Ready { recipe_hash: "00".to_owned() });
    }

    #[test]
    fn a_read_only_member_view_offers_no_rewind() {
        let mut app = rich_app(false);
        app.state.member_view = Some(
            serde_json::from_value(json!({"session_uid": "rich", "name": "worker-1"}))
                .unwrap_or_else(|err| panic!("member meta: {err}")),
        );
        assert!(app.state.is_read_only_member());
        let mut intents = Vec::new();
        for action in ["turn:rewind", "turn:edit", "turn:fork", "turn:undo_rewind"] {
            app.handle_hit_action(action, "9", &mut intents);
        }
        assert!(intents.is_empty() && app.rollback_pending.is_none());
        app.now_ms = 5_000;
        let _ = esc(&mut app);
        app.now_ms += 100;
        assert!(!rewind_preflight(&esc(&mut app)));
        app.hovered_turn = Some(9);
        let frame = app.render_frame(1440.0, 900.0, 1.0);
        assert!(frame.scene.hit_regions.iter().any(|h| h.action == "turn:copy"));
        assert!(!frame.scene.hit_regions.iter().any(|h| matches!(h.action.as_str(), "turn:rewind" | "turn:edit" | "turn:fork")));
    }

    #[test]
    fn rewind_replaces_rollback_in_the_slash_menu() {
        let names: Vec<&str> = BUILTIN_SLASH_COMMANDS.iter().map(|c| c.command).collect();
        assert!(names.contains(&"/rewind") && !names.contains(&"/rollback"));
        let mut app = rich_app(false);
        let mut intents = Vec::new();
        app.execute_slash_command("/rewind", "rich", "main", &mut intents);
        assert!(rewind_preflight(&intents));
    }

    #[test]
    fn queue_keys_steer_queue_edit_in_place_and_undo_a_delete() {
        let mut app = rich_app(false);
        seed_queue(&mut app, 2);
        app.composer.focused = true;
        let key = |app: &mut VfWebApp, key: &str| {
            app.dispatch_ui_event(UiEvent::ComposerKeyDown { key: key.to_owned(), shift: false, key_code: 0, is_composing: false })
        };
        // Up in an empty draft opens the last queued item, Enter puts it back in place.
        key(&mut app, "ArrowUp");
        let draft = app.composer.draft_for("rich", "main");
        assert_eq!((draft.text.as_str(), draft.editing_queue_id.as_deref()), ("follow up 1", Some("q-1")));
        app.composer.set_draft_text("rich", "main", "follow up 1, edited".to_owned());
        let intents = key(&mut app, "Enter");
        assert!(intents.is_empty(), "saving an edit sends nothing");
        let draft = app.composer.draft_for("rich", "main");
        assert_eq!(draft.queued.iter().map(|q| q.text.as_str()).collect::<Vec<_>>(), ["follow up 0", "follow up 1, edited"]);
        assert!(draft.editing_queue_id.is_none() && draft.text.is_empty());
        // Escape drops an edit and keeps the item.
        key(&mut app, "ArrowUp");
        app.composer.set_draft_text("rich", "main", "scratch".to_owned());
        key(&mut app, "Escape");
        let draft = app.composer.draft_for("rich", "main");
        assert!(draft.text.is_empty() && draft.editing_queue_id.is_none());
        assert_eq!(draft.queued.len(), 2);
        // A delete can be undone from the toast.
        let mut intents = Vec::new();
        app.handle_hit_action("composer:queue_delete", "q-0", &mut intents);
        assert_eq!(app.composer.draft_for("rich", "main").queued.len(), 1);
        assert_eq!(app.undo_toast.as_ref().map(|t| t.until_ms - app.now_ms), Some(UNDO_TOAST_MS));
        app.handle_hit_action("toast:action", "", &mut intents);
        let queued: Vec<String> = app.composer.draft_for("rich", "main").queued.iter().map(|q| q.id.clone()).collect();
        assert_eq!(queued, ["q-0", "q-1"]);
    }

    #[test]
    fn queue_tray_draws_rows_without_chrome_text() {
        let mut app = rich_app(false);
        seed_queue(&mut app, 3);
        if let Some(d) = app.composer.drafts.get_mut(&("rich".to_owned(), "main".to_owned())) {
            d.queue_paused = true;
            d.sent_steers.push(crate::composer::SentSteerItem { op_id: "op".to_owned(), text: "steer now".to_owned(), confirmed: true });
        }
        app.hovered_hit_id = Some("queue:row:queued:q-0".to_owned());
        let _ = app.render_frame(1440.0, 900.0, 1.0);
        // The tray grows in over `M_ENTER`.
        app.now_ms += crate::tokens::M_ENTER;
        let frame = app.render_frame(1440.0, 900.0, 1.0);
        let Some(rect) = app.queue_tray.rect else { panic!("queue tray drawn") };
        crate::ui::assert_chrome_copy_whitelist(
            &frame.scene,
            Some(rect),
            &["follow up 0", "follow up 1", "follow up 2", "steer now"],
            &[],
        );
        // 4 rows fold to 2 rows and a `+2` row on a wide screen.
        assert!(frame.scene.hit_regions.iter().any(|h| h.action == "composer:queue_expand"));
        assert!(frame.scene.hit_regions.iter().any(|h| h.action == "composer:queue_send_now" && h.payload == "q-0"), "a paused queue sends now");
        assert!(frame.scene.tooltips.contains_key("composer:queue_delete:q-0"));
        // A click focuses a row and shows its keys without a pointer over it.
        app.hovered_hit_id = None;
        let mut intents = Vec::new();
        app.handle_hit_action("queue:focus", "queued:q-0", &mut intents);
        let frame = app.render_frame(1440.0, 900.0, 1.0);
        assert!(frame.scene.hit_regions.iter().any(|h| h.action == "composer:queue_edit" && h.payload == "q-0"));
    }

    #[test]
    fn copy_puts_the_whole_turn_as_markdown_and_shows_a_check_that_settles() {
        let mut app = rich_app(false);
        app.now_ms = 1_000;
        let mut intents = Vec::new();
        app.handle_hit_action("turn:copy", "1", &mut intents);
        let Some(ClientIntent::CopyText { text }) = intents.first() else { panic!("copy intent") };
        assert!(text.starts_with("> first prompt\n"), "{text}");
        assert!(text.contains("Done `x` here."), "{text}");
        assert!(app.state.toast.is_none() && app.undo_toast.is_none(), "a copy shows no toast");
        assert!(app.fold.is_animating(1_000 + crate::stream::COPIED_MS - 1));
        assert!(!app.fold.is_animating(1_000 + crate::stream::COPIED_MS));
    }

    #[test]
    fn export_saves_the_active_conversation_and_fetches_another_one() {
        let mut app = rich_app(false);
        let mut intents = Vec::new();
        app.handle_hit_action("sessions:export_md", "rich", &mut intents);
        let Some(ClientIntent::DownloadText { file_name, text }) = intents.first() else { panic!("{intents:?}") };
        assert_eq!(file_name, "rich.md");
        assert!(text.starts_with("# Rich\n") && text.contains("> third prompt"), "{text}");
        let mut intents = Vec::new();
        app.handle_hit_action("sessions:copy_md", "other", &mut intents);
        assert!(matches!(intents.first(), Some(ClientIntent::FetchExportSnapshot { session_uid, copy: true, file_name, .. })
            if session_uid == "other" && file_name == "other.md"));
        let intents = app.dispatch_ui_event(UiEvent::ExportSnapshotLoaded {
            snapshot: json!({"addr": {"session": "other", "branch": "main"}, "head": 1, "rev": 1, "plugins": [],
                "nodes": [{"id": 1, "session_uid": "other", "kind": "user", "body": "hello", "created_ms": 0}]}).to_string(),
            title: "Other".to_owned(),
            copy: true,
            file_name: "other.md".to_owned(),
        });
        assert!(matches!(intents.first(), Some(ClientIntent::CopyText { text }) if text == "# Other\n\n> hello\n"));
    }

    #[test]
    fn a_hidden_page_marks_its_title_until_the_reader_returns() {
        let mut app = rich_app(false);
        app.state.notify_when_away = true;
        app.dispatch_ui_event(UiEvent::Visibility { hidden: true });
        app.away_busy = true;
        app.sync_away();
        assert_eq!(app.away_mark(), Some(AwayMark::Done), "a run that ended while hidden");
        let frame = app.render_frame(1440.0, 900.0, 1.0);
        assert!(frame.title.starts_with("✓ "), "{}", frame.title);
        assert_eq!(frame.away, Some(AwayMark::Done));
        assert!(frame.intents.iter().any(|i| matches!(i, ClientIntent::NotifyAway { title } if title.starts_with("✓ "))));
        app.dispatch_ui_event(UiEvent::Visibility { hidden: false });
        let frame = app.render_frame(1440.0, 900.0, 1.0);
        assert!(!frame.title.starts_with("✓ ") && frame.away.is_none());
        // A visible page never marks itself.
        app.away_busy = true;
        app.sync_away();
        assert_eq!(app.away_mark(), None);
        let mut intents = Vec::new();
        app.state.notify_when_away = false;
        app.handle_hit_action("ring0:toggle_notify_away", "", &mut intents);
        assert_eq!(intents, [ClientIntent::SetNotifyAway { enabled: true }]);
    }

    fn tool_session() -> VfWebApp {
        let mut app = VfWebApp::new(ThemeMode::Light, false);
        let snap = serde_json::from_value(json!({
            "addr": {"session": "tools", "branch": "main"}, "head": 10, "rev": 2,
            "permissions": {"mode": "ask", "sandbox": "workspace-write", "allow_network": false},
            "branches": [{"session_uid": "tools", "id": "main", "name": "main", "head_node_id": 10, "rev": 2, "updated_ms": 50},
                {"session_uid": "tools", "id": "b2", "name": "branch-1", "head_node_id": 1, "rev": 1, "updated_ms": 40}],
            "branch_map": [
                {"id": "main", "name": "main", "fork_node_id": 10, "turns": 1, "ahead": 0, "latest_prompt": "try the tools", "updated_ms": 50},
                {"id": "b2", "name": "branch-1", "fork_node_id": 1, "turns": 1, "ahead": 0, "latest_prompt": "try the tools", "updated_ms": 40}
            ],
            "nodes": [
                {"id": 1, "session_uid": "tools", "kind": "user", "body": "try the tools", "created_ms": 0},
                {"id": 2, "session_uid": "tools", "parent_id": 1, "kind": "reasoning", "body": "look first", "created_ms": 1,
                    "meta": {"duration_ms": 1500}},
                {"id": 3, "session_uid": "tools", "parent_id": 2, "kind": "assistant", "body": "text one", "created_ms": 1},
                {"id": 4, "session_uid": "tools", "parent_id": 3, "kind": "tool_call", "gen_id": 1, "created_ms": 1,
                    "meta": {"tool": "bash", "args": {"command": "ls"}}},
                {"id": 5, "session_uid": "tools", "parent_id": 4, "call_node_id": 4, "kind": "tool_result", "body": "a.txt", "created_ms": 2,
                    "meta": {"tool": "bash", "status": "done", "is_error": false}},
                {"id": 6, "session_uid": "tools", "parent_id": 5, "kind": "reasoning", "body": "read it", "created_ms": 3},
                {"id": 7, "session_uid": "tools", "parent_id": 6, "kind": "reasoning", "body": "then answer", "created_ms": 3},
                {"id": 8, "session_uid": "tools", "parent_id": 7, "kind": "tool_call", "gen_id": 2, "created_ms": 3,
                    "meta": {"tool": "read", "args": {"path": "a.txt"}}},
                {"id": 9, "session_uid": "tools", "parent_id": 8, "call_node_id": 8, "kind": "tool_result", "body": "hello", "created_ms": 4,
                    "meta": {"tool": "read", "status": "done", "is_error": false}},
                {"id": 10, "session_uid": "tools", "parent_id": 9, "kind": "assistant", "body": "| a | b |\n|---|---|\n| **x** | y |", "created_ms": 5}
            ]
        }))
        .unwrap_or_else(|err| panic!("fixture snapshot: {err}"));
        app.load_path_snapshot(snap);
        app
    }

    #[test]
    fn a_turn_keeps_reasoning_text_and_tool_calls_in_path_order() {
        use crate::stream::{ToolStatus, TurnBlock};
        let app = tool_session();
        let turns = crate::bridge::build_stream_turns(&app.state, 0);
        let blocks = &turns[0].blocks;
        let kinds: Vec<String> = blocks
            .iter()
            .map(|b| match b {
                TurnBlock::Thought { duration_ms, detail, .. } => format!("thought {duration_ms:?} {detail}"),
                TurnBlock::Prose(text) => format!("prose {text}"),
                TurnBlock::Tool(step) => format!("tool {} {} {:?}", step.tool, step.summary, step.status),
                other => format!("{other:?}"),
            })
            .collect();
        assert_eq!(
            kinds,
            vec![
                "thought Some(1500) look first".to_owned(),
                "prose text one".to_owned(),
                format!("tool bash ls {:?}", ToolStatus::Done),
                "thought None read it\n\nthen answer".to_owned(),
                format!("tool read a.txt {:?}", ToolStatus::Done),
                "prose | a | b |\n|---|---|\n| **x** | y |".to_owned(),
            ],
            "adjacent reasoning joins, a read is a tool row and never a diff"
        );
        let mut app = tool_session();
        let draw = |app: &mut VfWebApp| -> Vec<(String, f32)> {
            let frame = app.render_frame(1440.0, 900.0, 1.0);
            frame
                .scene
                .commands
                .iter()
                .filter_map(|c| match c {
                    vf_gpui::scene::DrawCommand::Text { text, y, .. } => Some((text.clone(), *y)),
                    _ => None,
                })
                .collect()
        };
        let closed = draw(&mut app);
        let y_in = |texts: &[(String, f32)], needle: &str| texts.iter().find(|(t, _)| t == needle).map(|(_, y)| *y);
        let steps_y = y_in(&closed, "steps").unwrap_or_else(|| panic!("no work row: {closed:?}"));
        assert!(y_in(&closed, "4").is_some_and(|y| (y - steps_y).abs() <= 1.0), "the row counts four steps");
        assert!(steps_y < y_in(&closed, "x").unwrap_or(0.0), "the row sits above the answer");
        for hidden in ["Thought 1.5s", "text one", "ls", "read"] {
            assert!(y_in(&closed, hidden).is_none(), "{hidden} folds into the row");
        }
        let mut intents = Vec::new();
        assert!(app.handle_hit_action("turn:toggle_work", "1:0", &mut intents));
        let texts = draw(&mut app);
        let y_of = |needle: &str| y_in(&texts, needle).unwrap_or_else(|| panic!("{needle} not drawn: {texts:?}"));
        let order = [y_of("steps"), y_of("Thought 1.5s"), y_of("text one"), y_of("ls"), y_of("Thought"), y_of("read"), y_of("x")];
        assert!(order.windows(2).all(|w| w[0] < w[1]), "steps open in path order: {order:?}");
        assert!(!texts.iter().any(|(t, _)| t.contains("**") || t.contains("|---") || *t == "Thought 1s"));
        let frame = app.render_frame(1440.0, 900.0, 1.0);
        assert!(!frame.scene.hit_regions.iter().any(|h| h.action == "diff:revert_file" || h.action == "topbar:changes" && h.payload == "a.txt"),
            "no tool here edits a file");
        app.handle_hit_action("turn:toggle_work", "1:0", &mut intents);
        assert!(y_in(&draw(&mut app), "ls").is_none(), "a second click folds the steps again");
    }

    #[test]
    fn the_branch_map_shows_the_session_branches_and_its_pin_stays_local() {
        use crate::inspector::BranchMapRow;
        let mut app = tool_session();
        let rows = crate::bridge::build_branch_map(&app.state, 1000);
        assert!(matches!(&rows[0], BranchMapRow::Fork { text, branches: 2 } if text == "try the tools"), "{rows:?}");
        assert!(matches!(&rows[1], BranchMapRow::Branch { name, head: false, .. } if name == "branch-1"), "{rows:?}");
        assert!(matches!(&rows[2], BranchMapRow::Branch { name, head: true, turns, .. } if name == "main" && turns == "1 turn"), "{rows:?}");

        let mut intents = Vec::new();
        assert!(app.handle_hit_action("topbar:branch", "", &mut intents));
        let frame = app.render_frame(1440.0, 900.0, 1.0);
        let texts: Vec<String> = frame
            .scene
            .commands
            .iter()
            .chain(&frame.scene.overlay)
            .filter_map(|c| match c {
                vf_gpui::scene::DrawCommand::Text { text, .. } => Some(text.clone()),
                _ => None,
            })
            .collect();
        assert!(
            texts.iter().any(|t| t == "branch-1") && !texts.iter().any(|t| t.contains("fetch") || t.contains("backoff")),
            "{texts:?}"
        );
        assert!(app.handle_hit_action("map:pin", "", &mut intents));
        assert!(app.map_pinned && intents.is_empty(), "the pin sends nothing: {intents:?}");
        // A click outside a pinned map leaves it open. Escape closes it.
        let _ = app.dispatch_ui_event(UiEvent::PointerDown { x: 700.0, y: 600.0, clicks: 1, shift: false, button: 0 });
        assert!(matches!(app.right_stage, crate::inspector::RightStageMode::Map));
        let _ = app.dispatch_ui_event(UiEvent::KeyDown {
            mod_primary: false, ctrl: false, alt: false, shift: false, key: "Escape".to_owned(), repeat: false,
        });
        assert!(matches!(app.right_stage, crate::inspector::RightStageMode::Closed) && !app.map_pinned);
        // Unpinned, a click outside closes it.
        assert!(app.handle_hit_action("topbar:branch", "", &mut intents));
        let _ = app.render_frame(1440.0, 900.0, 1.0);
        let _ = app.dispatch_ui_event(UiEvent::PointerDown { x: 700.0, y: 600.0, clicks: 1, shift: false, button: 0 });
        assert!(matches!(app.right_stage, crate::inspector::RightStageMode::Closed));
    }

    #[test]
    fn closing_branch_map_registers_no_hit_regions() {
        let mut app = tool_session();
        let mut intents = Vec::new();
        app.now_ms = 1_000;
        assert!(app.handle_hit_action("topbar:branch", "", &mut intents));
        let open_frame = app.render_frame(1440.0, 900.0, 1.0);
        assert!(open_frame.scene.hit_regions.iter().any(|h| h.action == "map:pin"));
        let Some(checkout_rect) = open_frame
            .scene
            .hit_regions
            .iter()
            .find(|h| h.action == "tree:checkout")
            .map(|h| h.rect)
        else {
            panic!("branch map renders a checkout hit region");
        };

        let _ = app.dispatch_ui_event(UiEvent::PointerDown {
            x: checkout_rect.x + checkout_rect.w * 0.5,
            y: checkout_rect.y + checkout_rect.h * 0.5,
            clicks: 1,
            shift: false,
            button: 0,
        });
        assert!(matches!(app.right_stage, crate::inspector::RightStageMode::Closed));

        app.now_ms += 40;
        let closing_frame = app.render_frame(1440.0, 900.0, 1.0);
        assert!(
            !closing_frame
                .scene
                .hit_regions
                .iter()
                .any(|h| matches!(h.action.as_str(), "map:pin" | "tree:checkout" | "map:popover")),
            "closing animation must not leave map hits: {:?}",
            closing_frame.scene.hit_regions
        );
    }

    #[test]
    fn the_permission_menu_switches_the_session_mode_and_follows_the_broadcast() {
        let mut app = tool_session();
        let mut intents = Vec::new();
        app.handle_hit_action("composer:perm_menu", "", &mut intents);
        let frame = app.render_frame(1440.0, 900.0, 1.0);
        assert!(frame.scene.hit_regions.iter().any(|h| h.action == "composer:set_permission" && h.payload == "full-access"));
        assert!(app.handle_hit_action("composer:set_permission", "full-access", &mut intents));
        assert_eq!(
            intents,
            vec![ClientIntent::SetPermissionMode {
                session_uid: "tools".to_owned(),
                mode: crate::state::PermissionMode::FullAccess,
            }]
        );
        assert_eq!(app.state.permissions.as_ref().map(|p| p.mode), Some(crate::state::PermissionMode::FullAccess));
        assert!(!app.permission_menu_open);
        app.ingest_server_event(ServerEventEnvelope {
            seq: 3,
            event: vf_harness_proto::events::ServerEvent::DocPatch {
                session_uid: "tools".to_owned(),
                scope: "session_meta".to_owned(),
                plugin_id: "session".to_owned(),
                branch_id: Some("main".to_owned()),
                key: Some("permissions".to_owned()),
                value: json!({"mode": "ask"}),
            },
        });
        assert_eq!(app.state.permissions.as_ref().map(|p| p.mode), Some(crate::state::PermissionMode::Ask));
    }

    #[test]
    fn the_drawer_tabs_switch_without_closing_and_the_changes_chip_opens_changes() {
        use crate::inspector::RightStageMode;
        let mut app = tool_session();
        let mut intents = Vec::new();
        app.handle_hit_action("topbar:details", "", &mut intents);
        assert_eq!(app.right_stage, RightStageMode::Details);
        for (tab, mode) in [("trail", RightStageMode::Trail), ("changes", RightStageMode::Changes), ("details", RightStageMode::Details)] {
            let frame = app.render_frame(1440.0, 900.0, 1.0);
            assert!(frame.scene.hit_regions.iter().any(|h| h.action == "inspector:tab" && h.payload == tab), "tab {tab} is drawn");
            assert!(app.handle_hit_action("inspector:tab", tab, &mut intents));
            assert_eq!(app.right_stage, mode);
        }
        app.handle_hit_action("inspector:tab", "trail", &mut intents);
        let frame = app.render_frame(1440.0, 900.0, 1.0);
        assert!(frame.scene.hit_regions.iter().any(|h| h.action == "turn:scroll_to" && h.payload == "1"), "trail rows scroll to their turn");
        app.handle_hit_action("topbar:changes", "", &mut intents);
        assert_eq!(app.right_stage, RightStageMode::Changes);
        app.handle_hit_action("topbar:details", "", &mut intents);
        assert_eq!(app.right_stage, RightStageMode::Closed, "the inspector button closes the drawer from any tab");
    }

    #[test]
    fn every_rendered_hit_action_has_a_handler() {
        type Setup = fn(&mut VfWebApp);
        let scenes: &[(&str, bool, Setup)] = &[
            ("stream", false, |_| {}),
            ("narrow", true, |_| {}),
            ("hovered prompt", false, |a| a.hovered_turn = Some(6)),
            ("model menu", false, |a| a.composer.model_menu_open = true),
            ("permission menu", false, |a| a.permission_menu_open = true),
            ("context popover", false, |a| a.composer.usage_popover_open = true),
            ("details", false, |a| a.right_stage = crate::inspector::RightStageMode::Details),
            ("changes", false, |a| a.right_stage = crate::inspector::RightStageMode::Changes),
            ("branch map", false, |a| a.right_stage = crate::inspector::RightStageMode::Map),
            ("palette", false, |a| a.command_palette_open = true),
            ("row menu", false, |a| a.sessions.menu = Some("rich".to_owned())),
            ("open steps", false, |a| {
                a.fold.work.insert((1, 0));
                a.fold.steps.insert(2);
            }),
            ("queue tray", false, |a| {
                a.set_reduced_motion(true);
                seed_queue(a, 4);
                a.hovered_hit_id = Some("queue:row:queued:q-0".to_owned());
            }),
            ("undo toast", false, |a| {
                a.undo_toast = Some(UndoToast {
                    text: "Removed".to_owned(),
                    action_label: "Undo".to_owned(),
                    action: "composer:queue_restore".to_owned(),
                    payload: "q-0".to_owned(),
                    until_ms: u64::MAX,
                    tone: Tone::Default,
                });
            }),
            ("toast", false, |a| a.state.toast = Some(ToastMessage { text: "note".to_owned(), tone: Tone::Default })),
            ("host menu", false, |a| a.host_menu_open = true),
            ("trail tab", false, |a| a.right_stage = crate::inspector::RightStageMode::Trail),
            ("team tab", false, |a| a.right_stage = crate::inspector::RightStageMode::Team),
            ("pinned branch map", false, |a| {
                a.right_stage = crate::inspector::RightStageMode::Map;
                a.map_pinned = true;
            }),
            ("viewer", false, |a| a.open_viewer("viewer:open", "9:0")),
            ("drafted", false, |a| a.composer.set_draft_text("rich", "main", "next".to_owned())),
            ("attachment tray", false, |a| {
                a.set_reduced_motion(true);
                for (id, state) in [
                    ("up", AttachmentUploadState::Uploading { progress_pct: 30 }),
                    ("bad", AttachmentUploadState::Failed { message: "HTTP 500".to_owned() }),
                    ("ok", AttachmentUploadState::Ready { recipe_hash: "cd".repeat(32) }),
                ] {
                    a.composer.add_attachment("rich", "main", DraftAttachment {
                        id: id.to_owned(),
                        name: format!("{id}.png"),
                        mime: "image/png".to_owned(),
                        byte_len: 10,
                        state,
                        size: Some([20, 10]),
                        preview: None,
                    });
                }
            }),
            ("markdown", false, |a| {
                if let Some(node) = a.state.nodes.get_mut(&5) {
                    node.body = "## Done\n\n| a | b |\n|---|---|\n| **x** | [docs](https://example.com) |\n\n```sh\nls\n```".to_owned();
                }
            }),
        ];
        let mut seen = BTreeSet::new();
        for (name, narrow, setup) in scenes {
            let (w, h) = if *narrow { (390.0, 844.0) } else { (1440.0, 900.0) };
            let mut app = rich_app(*narrow);
            setup(&mut app);
            let _ = app.render_frame(w, h, 1.0);
            let frame = app.render_frame(w, h, 1.0);
            for region in &frame.scene.hit_regions {
                if !seen.insert((region.action.clone(), region.payload.clone())) {
                    continue;
                }
                let mut probe = rich_app(*narrow);
                setup(&mut probe);
                let _ = probe.render_frame(w, h, 1.0);
                let mut intents = Vec::new();
                assert!(
                    probe.handle_hit_action(&region.action, &region.payload, &mut intents),
                    "{name}: no handler for hit action {:?} (payload {:?}, id {:?})",
                    region.action,
                    region.payload,
                    region.id
                );
            }
        }
        for action in ["composer:send", "composer:model_menu", "composer:perm_menu", "composer:usage_menu",
            "composer:attach", "topbar:details", "topbar:cmdk", "topbar:sidebar", "error:switch_model",
            "error:edit_prompt", "error:remove_image_retry", "turn:copy", "sessions:menu", "composer:select_model",
            "composer:set_permission", "inspector:tab", "map:pin", "tree:checkout", "prose:link", "prose:copy_code",
            "team:open_create", "turn:scroll_to", "turn:toggle_work", "turn:toggle_step",
            "composer:queue_send_now", "composer:queue_edit", "composer:queue_delete", "composer:queue_expand",
            "turn:rewind", "sessions:copy_md", "sessions:export_md", "toast:action", "turn:receipt",
            "viewer:open", "viewer:close", "viewer:scrim", "viewer:image", "viewer:open_draft",
            "composer:retry_attachment", "tray:attachments", "composer:set_handoff", "composer:handoff_now",
            "composer:send_waiting", "composer:send_empty"] {
            assert!(seen.iter().any(|(a, _)| a == action), "no scene renders {action}");
        }
    }

    #[test]
    fn the_model_menu_shows_server_residency_and_its_slot_keys_send_lifecycle_intents() {
        let mut app = rich_app(false);
        let mut intents = Vec::new();
        app.handle_hit_action("composer:model_menu", "", &mut intents);
        assert_eq!(intents, vec![ClientIntent::RefreshModels], "opening the menu reads fresh status");
        let frame = app.render_frame(1440.0, 900.0, 1.0);
        // The menu floats on the overlay layer, above the tray.
        let texts: Vec<&str> = frame.scene.overlay.iter().filter_map(|c| match c {
            vf_gpui::scene::DrawCommand::Text { text, .. } => Some(text.as_str()),
            _ => None,
        }).collect();
        assert!(texts.contains(&"21.4 GB"), "a resident row shows its wired memory: {texts:?}");
        assert!(texts.contains(&"21.4 / 192 GB"), "the fact line shows used over the limit: {texts:?}");
        intents.clear();
        assert!(app.handle_hit_action("composer:evict_model", "model-a", &mut intents));
        assert!(app.handle_hit_action("composer:warm_model", "model-b", &mut intents));
        assert_eq!(intents, vec![
            ClientIntent::EvictModel { model: "model-a".to_owned() },
            ClientIntent::WarmModel { model: "model-b".to_owned() },
        ]);
        assert!(app.composer.model_menu_open, "lifecycle keys keep the menu open");
        // A model serving a request cannot be unloaded.
        if let Some(m) = app.state.models.first_mut() {
            m.status.active_lanes = Some(1);
        }
        intents.clear();
        app.handle_hit_action("composer:evict_model", "model-a", &mut intents);
        assert!(intents.is_empty());
        // Fresh status replaces the snapshot's.
        app.dispatch_ui_event(UiEvent::ModelsLoaded {
            error: None,
            page: serde_json::from_value(json!({"models": [
                {"id": "model-a", "efforts": ["low", "high"], "state": "cold"},
                {"id": "model-b", "state": "loading", "load_progress_pct": 37.0}
            ]})).unwrap_or_default(),
        });
        assert_eq!(app.state.wired_limit_bytes, None);
        app.dispatch_ui_event(UiEvent::ModelsLoaded {
            page: Default::default(),
            error: Some("Could not unload model-a".to_owned()),
        });
        assert_eq!(app.state.models.len(), 2, "a failed read keeps the list");
        assert_eq!(app.state.toast.as_ref().map(|t| t.text.as_str()), Some("Could not unload model-a"));
        let menu = crate::bridge::build_model_menu(&app.state, false);
        assert_eq!(menu.rows[1].value.as_deref(), Some("37%"));
        assert!(menu.wired.is_none(), "no limit, no fact line");
    }

    #[test]
    fn deck_popovers_sit_above_the_tray_and_give_back_the_layer() {
        const MODEL_KEYS: &[&str] = &[
            "composer:select_model", "composer:select_effort", "composer:warm_model",
            "composer:evict_model", "composer:evict_blocked",
        ];
        const USAGE_KEYS: &[&str] = &["composer:set_handoff", "composer:handoff_now"];
        let mut app = rich_app(true);
        app.set_reduced_motion(true);
        for i in 0..6 {
            app.composer.add_attachment("rich", "main", DraftAttachment {
                id: format!("img-{i}"),
                name: format!("img-{i}.png"),
                mime: "image/png".to_owned(),
                byte_len: 10,
                state: AttachmentUploadState::Ready { recipe_hash: "cd".repeat(32) },
                size: Some([20, 10]),
                preview: None,
            });
        }
        let mut intents = Vec::new();
        for opener in ["composer:model_menu", "composer:usage_menu"] {
            app.composer.model_menu_open = false;
            app.composer.usage_popover_open = false;
            app.handle_hit_action(opener, "", &mut intents);
            let frame = app.render_frame(390.0, 844.0, 1.0);
            let (surface, keys) = if opener == "composer:model_menu" {
                ("composer:menu_bg", MODEL_KEYS)
            } else {
                ("composer:usage_popover", USAGE_KEYS)
            };
            crate::ui::assert_overlay_wins_hit_and_restores_layer(&frame.scene, surface, keys, None);
            let pop = frame.scene.hit_regions.iter().find(|r| r.action == surface).map(|r| r.rect);
            let Some(pop) = pop else { panic!("{opener} opens its surface") };
            // Every thumbnail point the popover covers answers to the popover.
            for thumb in frame.scene.hit_regions.iter().filter(|r| r.action == "viewer:open_draft") {
                let (x, y) = (thumb.rect.x + thumb.rect.w * 0.5, thumb.rect.y + 2.0);
                if pop.contains(x, y) {
                    let top = vf_gpui::input::hit_test(&frame.scene.hit_regions, x, y).map(|r| r.action.as_str());
                    assert_ne!(top, Some("viewer:open_draft"), "{opener}: a thumbnail takes a click meant for the popover");
                }
            }
        }
        let pal = crate::tokens::Palette2026::light();
        let mut scene = vf_gpui::scene::SceneBuilder::new(800.0, 600.0, 1.0);
        crate::ui::hit(&mut scene, vf_gpui::layout::Rect::new(0.0, 0.0, 800.0, 600.0), "page:bg", "");
        crate::deck_popovers::render_context_popover(
            &mut scene,
            &pal,
            &crate::browser_measure::LiveMeasurer::new(&app.measurer),
            vf_gpui::layout::Rect::new(300.0, 500.0, 50.0, 28.0),
            &crate::deck_popovers::ContextPopover { window: Some(1000), ..Default::default() },
        );
        let layer = scene.layer();
        crate::ui::assert_overlay_wins_hit_and_restores_layer(&scene.finish(), "composer:usage_popover", USAGE_KEYS, Some(layer));
    }

    #[test]
    fn an_enter_never_sends_an_image_the_model_cannot_read_or_a_failed_upload() {
        let mut app = rich_app(false);
        app.composer.set_draft_text("rich", "main", "look".to_owned());
        app.composer.add_attachment("rich", "main", DraftAttachment {
            id: "img".to_owned(),
            name: "img.png".to_owned(),
            mime: "image/png".to_owned(),
            byte_len: 10,
            state: AttachmentUploadState::Ready { recipe_hash: "ef".repeat(32) },
            size: Some([10, 10]),
            preview: None,
        });
        assert!(app.submit_composer("rich", "main").is_none(), "model-a reads text only");
        app.composer.update_attachment_state("rich", "main", "img", AttachmentUploadState::Failed { message: "HTTP 500".to_owned() });
        if let Some(m) = app.state.models.first_mut() {
            m.status.input_modalities = Some(vec!["text".to_owned(), "image".to_owned()]);
        }
        assert!(app.submit_composer("rich", "main").is_none(), "a failed upload holds the send");
        let frame = app.render_frame(1440.0, 900.0, 1.0);
        assert!(frame.scene.hit_regions.iter().any(|r| r.action == "composer:send_blocked"));
        app.composer.update_attachment_state("rich", "main", "img", AttachmentUploadState::Ready { recipe_hash: "ef".repeat(32) });
        assert!(app.submit_composer("rich", "main").is_some(), "a model that reads images takes it");
        // An empty draft shows a dim key that sends nothing.
        app.composer.clear_attachments("rich", "main");
        app.composer.set_draft_text("rich", "main", String::new());
        let frame = app.render_frame(1440.0, 900.0, 1.0);
        assert!(frame.scene.hit_regions.iter().any(|r| r.action == "composer:send_empty"));
    }

    fn start_running(app: &mut VfWebApp) {
        app.state.active_runs.insert("main".to_owned(), crate::state::ActiveRunState {
            run_id: 4,
            epoch: 1,
            phase: RunPhase::Running,
            turn_key: Some("t-run".to_owned()),
            resume_turn_key: None,
            started_ms: 0,
            elapsed_s: 0,
            streaming_text: String::new(),
            streaming_reasoning: String::new(),
            reasoning_collapsed: false,
            active_tool_count: 0,
            progress: None,
        });
    }

    fn set_reads_images(app: &mut VfWebApp, reads: bool) {
        let modalities = if reads { vec!["text", "image"] } else { vec!["text"] };
        if let Some(m) = app.state.models.first_mut() {
            m.status.input_modalities = Some(modalities.into_iter().map(str::to_owned).collect());
        }
    }

    fn image_draft(app: &mut VfWebApp, state: AttachmentUploadState) {
        app.composer.set_draft_text("rich", "main", "look".to_owned());
        app.composer.add_attachment("rich", "main", DraftAttachment {
            id: "img".to_owned(),
            name: "img.png".to_owned(),
            mime: "image/png".to_owned(),
            byte_len: 10,
            state,
            size: Some([10, 10]),
            preview: None,
        });
    }

    fn ready() -> AttachmentUploadState {
        AttachmentUploadState::Ready { recipe_hash: "ef".repeat(32) }
    }

    fn alt_enter(app: &mut VfWebApp) -> bool {
        app.route_key_down(false, false, true, false, "Enter".to_owned(), "rich", "main").0
    }

    fn queued_ids(app: &VfWebApp) -> Vec<String> {
        app.composer.draft_for("rich", "main").queued.iter().map(|q| q.id.clone()).collect()
    }

    #[test]
    fn alt_enter_never_queues_an_image_a_text_only_model_cannot_read() {
        let mut app = rich_app(false);
        start_running(&mut app);
        app.composer.focused = true;
        image_draft(&mut app, ready());
        alt_enter(&mut app);
        let mut intents = Vec::new();
        app.handle_hit_action("composer:queue", "", &mut intents);
        let draft = app.composer.draft_for("rich", "main");
        assert!(draft.queued.is_empty(), "model-a reads text only");
        assert_eq!((draft.text.as_str(), draft.attachments.len()), ("look", 1), "the draft stays in the composer");
        set_reads_images(&mut app, true);
        assert!(alt_enter(&mut app), "a model that reads images queues it");
        assert_eq!(queued_ids(&app).len(), 1);
    }

    #[test]
    fn alt_enter_never_queues_a_failed_upload() {
        let mut app = rich_app(false);
        start_running(&mut app);
        set_reads_images(&mut app, true);
        app.composer.focused = true;
        image_draft(&mut app, AttachmentUploadState::Failed { message: "HTTP 500".to_owned() });
        alt_enter(&mut app);
        assert!(app.composer.enqueue_draft("rich", "main").is_none());
        let draft = app.composer.draft_for("rich", "main");
        assert!(draft.queued.is_empty(), "a failed upload holds the queue like the send");
        assert_eq!(draft.attachments.len(), 1, "the failed file stays to retry or remove");
        app.composer.update_attachment_state("rich", "main", "img", ready());
        assert!(alt_enter(&mut app));
        assert_eq!(queued_ids(&app).len(), 1);
    }

    #[test]
    fn a_queued_image_pauses_the_queue_after_a_switch_to_a_text_only_model() {
        let mut app = rich_app(false);
        start_running(&mut app);
        set_reads_images(&mut app, true);
        app.composer.focused = true;
        image_draft(&mut app, ready());
        assert!(alt_enter(&mut app));
        // The run ends after the switch to a model that reads text only.
        set_reads_images(&mut app, false);
        app.state.active_runs.remove("main");
        assert!(app.dispatch_next_queued("rich", "main").is_none());
        let draft = app.composer.draft_for("rich", "main");
        assert!(draft.queue_paused, "the queue waits for the user");
        assert_eq!(queued_ids(&app), ["q-1"], "the item stays queued");
        assert!(!app.composer.has_pending_send_for("rich", "main"), "nothing goes out");
        // Back on a model that reads images, the item sends with its image.
        set_reads_images(&mut app, true);
        let intent = app.send_queued_now("rich", "main", "q-1");
        assert!(
            matches!(intent, Some(ClientIntent::Submit { ref attachment_blobs, .. }) if attachment_blobs.len() == 1),
            "{intent:?}"
        );
        assert!(queued_ids(&app).is_empty());
    }

    #[test]
    fn steer_and_send_now_keep_a_queued_image_a_text_only_model_cannot_read() {
        let mut app = rich_app(false);
        start_running(&mut app);
        set_reads_images(&mut app, true);
        app.composer.focused = true;
        image_draft(&mut app, ready());
        assert!(alt_enter(&mut app));
        set_reads_images(&mut app, false);
        let mut intents = Vec::new();
        app.handle_hit_action("composer:queue_steer", "q-1", &mut intents);
        assert!(intents.is_empty(), "steer holds an image the model cannot read");
        assert_eq!(queued_ids(&app), ["q-1"]);
        app.state.active_runs.remove("main");
        app.handle_hit_action("composer:queue_send_now", "q-1", &mut intents);
        assert!(intents.is_empty(), "send now holds an image the model cannot read");
        assert_eq!(queued_ids(&app), ["q-1"]);
        assert!(!app.composer.has_pending_send_for("rich", "main"));
    }

    #[test]
    fn a_pinned_or_busy_model_names_why_it_cannot_unload() {
        let mut app = rich_app(false);
        if let Some(m) = app.state.models.first_mut() {
            m.status.pinned = Some(true);
        }
        let menu = crate::bridge::build_model_menu(&app.state, false);
        assert_eq!(menu.rows[0].slot, Some(crate::deck_popovers::ModelSlot::Unload { blocked: Some("Pinned") }));
        let mut intents = Vec::new();
        app.handle_hit_action("composer:evict_model", "model-a", &mut intents);
        assert!(intents.is_empty(), "a pinned model is not unloaded");
        // The selected model's efforts start with auto, checked like the chip.
        app.state.model_selection = Some(crate::state::PathModelSelection { model: "model-a".to_owned(), effort: String::new() });
        let menu = crate::bridge::build_model_menu(&app.state, false);
        assert_eq!(menu.efforts.first(), Some(&("auto".to_owned(), true)));
    }

    #[test]
    fn an_endpoint_without_a_lifecycle_draws_no_residency_dots() {
        let mut app = rich_app(false);
        for m in &mut app.state.models {
            m.status = Default::default();
        }
        let menu = crate::bridge::build_model_menu(&app.state, true);
        assert!(menu.rows.iter().all(|r| r.residency.is_none() && r.slot.is_none() && r.value.is_none() && !r.reads_images));
        assert!(crate::bridge::model_residency(&app.state.models[0], String::new).is_none());
    }

    #[test]
    fn a_preset_goes_to_the_kernel_and_waits_while_a_run_works() {
        let mut app = rich_app(false);
        let mut intents = Vec::new();
        assert!(app.handle_hit_action("composer:set_handoff", "40", &mut intents));
        assert!(matches!(intents.as_slice(), [ClientIntent::SetContextConfig { limits, .. }] if limits.ratio == Some(40)));
        assert_eq!(app.state.context.as_ref().map(|c| c.ratio), Some(40));
        assert_eq!(app.state.context.as_ref().and_then(|c| c.effective), Some(131072 * 40 / 100));
        // The popover opens with a probe and stays open across a preset.
        intents.clear();
        app.composer.usage_popover_open = false;
        app.handle_hit_action("composer:usage_menu", "", &mut intents);
        assert!(app.composer.usage_popover_open);
        assert!(intents.iter().any(|i| matches!(i, ClientIntent::ProbeContextCache { .. })));
        app.state.active_runs.insert("main".to_owned(), crate::state::ActiveRunState {
            run_id: 4,
            epoch: 1,
            phase: RunPhase::Running,
            turn_key: None,
            resume_turn_key: None,
            started_ms: 0,
            elapsed_s: 0,
            streaming_text: String::new(),
            streaming_reasoning: String::new(),
            reasoning_collapsed: false,
            active_tool_count: 0,
            progress: None,
        });
        intents.clear();
        app.handle_hit_action("composer:set_handoff", "80", &mut intents);
        assert_eq!(app.state.context.as_ref().and_then(|c| c.pending.as_ref()).and_then(|p| p.ratio), Some(80));
        assert!(app.state.toast.is_none(), "a pending preset shows as a dashed segment, not a toast");
    }

    #[test]
    fn the_viewer_opens_from_a_prompt_thumbnail_steps_and_closes_with_escape() {
        let mut app = rich_app(false);
        app.now_ms = 1_000;
        let frame = app.render_frame(1440.0, 900.0, 1.0);
        let thumb = frame.scene.hit_regions.iter().find(|r| r.action == "viewer:open").map(|r| r.rect);
        let Some(thumb) = thumb else { panic!("the prompt shows its image as a thumbnail") };
        assert!((thumb.h - 64.0).abs() < 0.01 && thumb.w >= 48.0 && thumb.w <= 112.0);
        app.dispatch_ui_event(UiEvent::PointerDown { x: thumb.x + 4.0, y: thumb.y + 4.0, clicks: 1, shift: false, button: 0 });
        assert!(app.viewer.is_open());
        app.now_ms += crate::tokens::M_MOVE;
        let frame = app.render_frame(1440.0, 900.0, 1.0);
        assert!(frame.scene.overlay.iter().any(|c| matches!(c, vf_gpui::scene::DrawCommand::Image { cover: true, .. })));
        assert!(!app.viewer.is_animating(app.now_ms));
        let _ = app.dispatch_ui_event(UiEvent::KeyDown {
            mod_primary: false, ctrl: false, alt: false, shift: false, key: "Escape".to_owned(), repeat: false,
        });
        assert!(!app.viewer.is_open());
        app.now_ms += crate::lightbox::VIEWER_CLOSE_MS;
        let _ = app.render_frame(1440.0, 900.0, 1.0);
        assert!(!app.viewer.is_animating(app.now_ms), "a closed viewer requests no frames");
        assert_eq!(app.compute_next_timer_ms(), None);
    }

    #[test]
    fn uploads_hold_the_send_key_and_unreadable_images_block_it_with_a_reason() {
        let mut app = rich_app(false);
        app.composer.add_attachment("rich", "main", DraftAttachment {
            id: "img".to_owned(),
            name: "img.png".to_owned(),
            mime: "image/png".to_owned(),
            byte_len: 10,
            state: AttachmentUploadState::Uploading { progress_pct: 10 },
            size: Some([10, 10]),
            preview: None,
        });
        let frame = app.render_frame(1440.0, 900.0, 1.0);
        assert!(!frame.scene.hit_regions.iter().any(|r| r.action == "composer:send"));
        assert!(app.compute_next_timer_ms().is_some(), "the send spinner turns while it uploads");
        app.composer.update_attachment_state("rich", "main", "img", AttachmentUploadState::Ready { recipe_hash: "ef".repeat(32) });
        let frame = app.render_frame(1440.0, 900.0, 1.0);
        assert!(frame.scene.hit_regions.iter().any(|r| r.action == "composer:send_blocked"), "model-a reads text only");
        assert!(frame.scene.tooltips.get("composer:send_blocked").is_some_and(|t| t.label.contains("model-a")));
        // The model menu marks the models that read images.
        let menu = crate::bridge::build_model_menu(&app.state, true);
        assert!(menu.rows.iter().any(|r| r.id == "model-b" && r.reads_images));
        // A failed upload is sent again from its thumbnail.
        app.composer.update_attachment_state("rich", "main", "img", AttachmentUploadState::Failed { message: "HTTP 500".to_owned() });
        let mut intents = Vec::new();
        app.handle_hit_action("composer:retry_attachment", "img", &mut intents);
        assert_eq!(intents, vec![ClientIntent::RetryAttachment { id: "img".to_owned() }]);
    }

    #[test]
    fn a_work_row_time_carries_the_run_receipt() {
        let turns = crate::bridge::build_stream_turns(&rich_app(false).state, 0);
        assert_eq!(turns.first().and_then(|t| t.receipt.as_deref()), Some("TTFT 0.8 s · 41 tok/s"));
    }

    #[test]
    fn deck_menus_and_details_open_from_their_controls() {
        let mut app = rich_app(false);
        let _ = app.render_frame(1440.0, 900.0, 1.0);
        let mut intents = Vec::new();
        app.handle_hit_action("composer:model_menu", "", &mut intents);
        let frame = app.render_frame(1440.0, 900.0, 1.0);
        assert!(frame.scene.hit_regions.iter().any(|r| r.action == "composer:select_model" && r.payload == "model-b"));
        app.handle_hit_action("composer:perm_menu", "", &mut intents);
        assert!(!app.composer.model_menu_open && app.permission_menu_open);
        app.handle_hit_action("topbar:details", "", &mut intents);
        let frame = app.render_frame(1440.0, 900.0, 1.0);
        let texts: Vec<&str> = frame
            .scene
            .commands
            .iter()
            .filter_map(|c| match c {
                vf_gpui::scene::DrawCommand::Text { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert!(texts.contains(&"Details") && texts.contains(&"/work/demo"));
        assert!(texts.iter().any(|t| t.contains("multimodal")), "failure reason is shown in full");
    }

    #[test]
    fn a_still_pointer_over_prompt_actions_keeps_them_visible() {
        let mut app = rich_app(false);
        let frame = app.render_frame(1440.0, 900.0, 1.0);
        let card = frame
            .scene
            .hit_regions
            .iter()
            .find(|r| r.action == "turn:hover" && r.payload == "6")
            .cloned()
            .unwrap_or_else(|| panic!("prompt region"));
        app.dispatch_ui_event(UiEvent::PointerMove { x: card.rect.x + 10.0, y: card.rect.y + 10.0 });
        let frame = app.render_frame(1440.0, 900.0, 1.0);
        let copy = frame
            .scene
            .hit_regions
            .iter()
            .find(|r| r.action == "turn:copy" && r.payload == "6")
            .cloned()
            .unwrap_or_else(|| panic!("copy button"));
        for i in 0..6 {
            let dx = if i % 2 == 0 { 0.5 } else { -0.5 };
            app.dispatch_ui_event(UiEvent::PointerMove { x: copy.rect.x + 11.0 + dx, y: copy.rect.y + 11.0 });
            let frame = app.render_frame(1440.0, 900.0, 1.0);
            assert!(frame.scene.hit_regions.iter().any(|r| r.action == "turn:copy" && r.payload == "6"), "move {i}");
        }
    }




    #[test]
    fn requesting_a_fork_keeps_the_current_branch_and_draft_until_checkout() {
        let mut app = VfWebApp::new(ThemeMode::Dark, false);
        let snapshot = |branch: &str| {
            serde_json::from_value(json!({
                "addr": {"session": "fixture", "branch": branch}, "head": 1, "rev": 1,
                "nodes": [{"id": 1, "session_uid": "fixture", "kind": "user", "created_ms": 0}],
            }))
            .unwrap_or_else(|err| panic!("fixture snapshot: {err}"))
        };
        app.load_path_snapshot(snapshot("main"));
        app.composer
            .set_draft_text("fixture", "main", "pending draft".to_owned());
        let mut intents = Vec::new();
        app.handle_hit_action("tree:fork", "1", &mut intents);
        assert!(
            matches!(intents.as_slice(), [ClientIntent::ForkBranch { session_uid, branch_id, node_id: 1, .. }]
            if session_uid == "fixture" && branch_id == "main")
        );
        assert_eq!(app.state.active_branch_id(), Some("main"));
        assert_eq!(app.state.branches.len(), 1);
        app.load_path_snapshot(snapshot("server-fork"));
        assert_eq!(app.state.active_branch_id(), Some("server-fork"));
        assert_eq!(
            app.composer.draft_for("fixture", "main").text,
            "pending draft"
        );
        assert!(
            app.composer
                .draft_for("fixture", "server-fork")
                .text
                .is_empty()
        );
    }

    #[test]
    fn archived_rollback_receipt_has_no_undo_action() {
        let mut app = VfWebApp::new(ThemeMode::Dark, false);
        let snap = serde_json::from_value(json!({
            "addr": {"session": "archive", "branch": "main"}, "head": 2, "rev": 1,
            "nodes": [
                {"id": 1, "session_uid": "archive", "kind": "user", "created_ms": 0},
                {"id": 2, "session_uid": "archive", "parent_id": 1, "kind": "file_rollback", "created_ms": 1,
                    "meta": {"archived_rollback": true, "plan_fp": "archive-plan",
                        "range": {"anchor_node_id": null, "tip_node_id": 1, "steps": 1, "first_step": 1},
                        "files": [{"path": "fixture.txt", "change": "modified", "choice": "restore_before"}]}}
            ],
            "file_rollback_files": [
                {"node_id": 2, "path": "fixture.txt", "state": "done", "outcome": "restored"}
            ],
        }))
        .unwrap_or_else(|err| panic!("fixture snapshot: {err}"));
        app.load_path_snapshot(snap);
        assert!(app.state.rollback_meta(2).is_some());
        let frame = app.render_frame(1280.0, 900.0, 1.0);
        assert!(
            !frame
                .scene
                .hit_regions
                .iter()
                .any(|hit| hit.action == "rollback:undo")
        );
        let mut intents = Vec::new();
        app.handle_hit_action("rollback:undo", "2", &mut intents);
        assert!(intents.is_empty());
    }

    #[test]
    fn restored_denial_replaces_removed_arguments_in_card_and_copy() {
        use vf_gpui::scene::DrawCommand;
        use vf_harness_proto::tree::ExecStatus;

        let mut app = VfWebApp::new(ThemeMode::Dark, false);
        let final_args = json!({"content": "frozen content"});
        let snap = serde_json::from_value(json!({
            "addr": {"session": "denial", "branch": "main"}, "head": 2, "rev": 1,
            "nodes": [
                {"id": 1, "session_uid": "denial", "kind": "tool_call", "gen_id": 1,
                    "created_ms": 0, "meta": {"tool": "write", "args": {"path": "draft.txt", "content": "draft content"}}},
                {"id": 2, "session_uid": "denial", "parent_id": 1, "call_node_id": 1,
                    "kind": "tool_result", "body": "Denied", "created_ms": 1,
                    "meta": {"tool": "write", "status": "denied", "is_error": true, "final_args": final_args}}
            ],
        })).unwrap_or_else(|err| panic!("fixture snapshot: {err}"));
        app.load_path_snapshot(snap);
        let overlay = app
            .state
            .execs
            .get(&1)
            .unwrap_or_else(|| panic!("missing denial"));
        assert_eq!(overlay.record.status, ExecStatus::Denied);
        assert_eq!(overlay.record.file_path, None);
        assert_eq!(
            overlay.ui_details.get("path").and_then(Value::as_str),
            Some("")
        );
        let frame = app.render_frame(1280.0, 900.0, 1.0);
        assert!(
            !frame
                .scene
                .commands
                .iter()
                .any(|cmd| matches!(cmd, DrawCommand::Text { text, .. }
            if text.contains("draft.txt") || text.contains("draft content")))
        );
        let mut intents = Vec::new();
        app.handle_hit_action("card:copy_frozen_args", "1", &mut intents);
        let [ClientIntent::CopyText { text }] = intents.as_slice() else {
            panic!("missing copied frozen arguments");
        };
        assert_eq!(serde_json::from_str::<Value>(text).ok(), Some(final_args));
    }

    #[test]
    fn project_slash_expands_once_and_preserves_attachments_and_ring_zero() {
        use vf_harness_proto::events::ServerEvent;

        let registration = json!({
            "plugin_id": "repo.slash", "content_hash": "fixture", "origin": "project",
            "commands": [
                {"name": "review", "description": "Review fixture", "template": "/review ${$doc.args}"},
                {"name": "TREE", "description": "Project tree", "template": "Shadowed"}
            ],
            "theme": {"colors": {"err": "#000000", "missing-color": "#000000"}, "geometry": {"radius-card": 100}},
            "keybindings": [
                {"chord": {"mod_primary": true, "alt": true, "key": "j"}, "command": "review"},
                {"chord": {"ctrl": true, "alt": true, "key": "j"}, "command": "review"},
                {"chord": {"key": "Escape"}, "command": "review"}
            ],
        });
        let snapshot = |session: &str, plugins: Vec<Value>| {
            serde_json::from_value(json!({
            "addr": {"session": session, "branch": "main"}, "head": null, "rev": 1, "plugins": plugins,
        })).unwrap_or_else(|err| panic!("fixture snapshot: {err}"))
        };
        let mut app = VfWebApp::new(ThemeMode::Dark, false);
        app.key_router.set_control_is_mod(true);
        let error_color = app.theme.color(app.mode, "err");
        let radius = app.theme.geometry().radius_card;
        app.load_path_snapshot(snapshot("s1", vec![registration.clone()]));
        assert_eq!(app.theme.color(app.mode, "err"), error_color);
        assert!(app.theme.geometry().radius_card < 100.0);
        assert!(
            app.theme
                .diagnostics
                .iter()
                .any(|diag| diag.code == "token_locked")
        );
        assert!(
            app.theme
                .diagnostics
                .iter()
                .any(|diag| { diag.code == "unknown_token" && diag.token == "missing-color" })
        );
        assert!(
            app.key_router
                .conflicts
                .iter()
                .any(|diag| diag.code == "keybinding_conflict"
                    && diag.reserved_source == "repo.slash")
        );
        assert_eq!(app.composer.filtered_slash_commands("/tree").len(), 1);
        app.host_menu_open = true;
        let frame = app.render_frame(1280.0, 900.0, 1.0);
        for expected in [
            "Unknown theme token · missing-color",
            "Theme token is locked · err",
            "Theme geometry adjusted · radius-card",
        ] {
            assert!(frame.scene.all_commands().any(|cmd| {
                matches!(cmd, vf_gpui::scene::DrawCommand::Text { text, .. } if text == expected)
            }));
        }
        app.host_menu_open = false;

        app.composer.add_attachment(
            "s1",
            "main",
            DraftAttachment {
                id: "blob".to_owned(),
                name: "fixture.png".to_owned(),
                mime: "image/png".to_owned(),
                byte_len: 10,
                state: AttachmentUploadState::Ready {
                    recipe_hash: "fixture-hash".to_owned(),
                },
                size: None,
                preview: None,
            },
        );
        app.dispatch_ui_event(UiEvent::ComposerInput {
            text: "/review fixture".to_owned(),
        });
        let enter = |key_code| UiEvent::ComposerKeyDown {
            key: "Enter".to_owned(),
            shift: false,
            key_code,
            is_composing: false,
        };
        assert!(app.dispatch_ui_event(enter(229)).is_empty());
        assert_eq!(
            app.dispatch_ui_event(enter(13)),
            [ClientIntent::FocusComposer]
        );
        assert!(app.composer.draft_for("s1", "main").expanded_slash);
        app.dispatch_ui_event(UiEvent::ComposerInput {
            text: "/review edited".to_owned(),
        });
        let sent = app.dispatch_ui_event(enter(13));
        assert!(
            matches!(sent.first(), Some(ClientIntent::Submit { submit: SubmitKind::Prompt, text, attachment_blobs, turn_key, .. })
            if text == "/review edited" && attachment_blobs.len() == 1 && !turn_key.is_empty())
        );

        assert!(app.composer.draft_for("s1", "main").text.is_empty());
        let (handled, intents) = app.route_key_down_with_input_policy(
            true,
            true,
            true,
            false,
            "j".to_owned(),
            false,
            true,
            "s1",
            "main",
        );
        assert!(!handled && intents.is_empty());
        let (handled, intents) =
            app.route_key_down(true, true, true, false, "j".to_owned(), "s1", "main");
        assert!(handled);
        assert_eq!(intents, [ClientIntent::FocusComposer]);
        let old_hit = app
            .composer
            .project_commands
            .first()
            .map(|item| item.action.clone())
            .unwrap_or_default();
        app.dispatch_ui_event(UiEvent::ComposerInput { text: "/re".into() });
        let mut disabled = registration.clone();
        disabled
            .as_object_mut()
            .unwrap_or_else(|| panic!("registration fixture must be an object"))
            .insert("disabled".to_owned(), json!(true));
        app.ingest_server_event(ServerEventEnvelope {
            seq: 1,
            event: ServerEvent::DocPatch {
                session_uid: "s1".into(),
                scope: "plugin_trust".into(),
                plugin_id: "repo.slash".into(),
                branch_id: Some("main".into()),
                key: None,
                value: disabled,
            },
        });
        let mut intents = Vec::new();
        app.handle_hit_action("composer:run_slash", &old_hit, &mut intents);
        assert!(intents.is_empty());
        assert_eq!(app.composer.draft_for("s1", "main").text, "/re");
        assert_eq!(app.theme.geometry().radius_card, radius);
        assert!(app.key_router.conflicts.is_empty());
        app.load_path_snapshot(snapshot("s1", vec![registration]));
        assert!(!app.composer.project_commands.is_empty());
        app.begin_address_load();
        assert!(app.composer.project_commands.is_empty());
        assert!(app.key_router.conflicts.is_empty());
        assert_eq!(app.theme.geometry().radius_card, radius);
        app.load_path_snapshot(snapshot("s2", vec![]));
        assert!(app.composer.project_commands.is_empty());
    }
    use vf_harness_proto::tree::Node;

    #[test]
    fn invalid_manifest_is_visible_in_the_degraded_health_group() {
        let mut app = VfWebApp::new(ThemeMode::Dark, false);
        app.state
            .register_plugin_entry(crate::state::PluginRegistration {
                plugin_id: "broken".to_owned(),
                diagnostic: Some(crate::state::ManifestDiagnostic {
                    pointer: "/view/0/title".to_owned(),
                    message: "missing required field".to_owned(),
                }),
                ..Default::default()
            });
        assert_eq!(app.state.boundary.summary().degraded, 1);
        app.host_menu_open = true;
        app.state.popover_overflow_plugin = Some("broken".to_owned());
        let frame = app.render_frame(1440.0, 1000.0, 1.0);
        for expected in ["degraded", "DEGRADED", "/view/0/title"] {
            assert!(
                frame.scene.all_commands().any(|command| matches!(command,
                    vf_gpui::scene::DrawCommand::Text { text, .. } if text.contains(expected)
                )),
                "missing {expected}"
            );
        }
        assert!(
            frame
                .scene
                .hit_regions
                .iter()
                .any(|region| region.action == "ring0:copy_plugin_diagnostics")
        );
        assert!(!frame.scene.hit_regions.iter().any(|region| matches!(
            region.action.as_str(),
            "ring0:enable_plugin" | "ring0:disable_plugin"
        )));
    }











    #[test]
    fn failed_prompt_restores_draft_attachments_and_reuses_op_id_until_acked() {
        use vf_harness_proto::events::ServerEvent;

        let mut app = VfWebApp::new(ThemeMode::Dark, false);
        app.state.set_op_prefix("test-inst");
        app.load_path_snapshot(PathSnapshot {
            addr: vf_harness_proto::tree::SessionAddr {
                session: "s1".to_owned(),
                branch: "main".to_owned(),
            },
            head: Some(1),
            rev: 1,
            view_revision: 1,
            last_seq: 1,
            nodes: Vec::new(),
            run: None,
            failure: None,
            approvals: Vec::new(),
            session_rules: Vec::new(),
            wait_for: Vec::new(),
            plugins: Vec::new(),
            branches: Vec::new(),
            branch_map: Vec::new(),
            stage_layout: vf_harness_proto::layout::StageLayoutRef::default(),
            file_rollback_files: Vec::new(),
            usage: None,
            permissions: None,
            models: Vec::new(),
            wired_limit_bytes: None,
            selection: None,
            context: None,
            can_sign_out: false,
            workspace: None,
            member: None,
        });

        app.dispatch_ui_event(UiEvent::ComposerInput {
            text: "send with image".to_owned(),
        });
        app.dispatch_ui_event(UiEvent::ComposerPasteFiles {
            files: vec![AttachmentMeta {
                id: "att-1".to_owned(),
                name: "shot.png".to_owned(),
                mime: "image/png".to_owned(),
                byte_len: 128,
                width: None,
                height: None,
                preview: None,
            }],
        });
        app.dispatch_ui_event(UiEvent::ComposerAttachmentUpdated {
            id: "att-1".to_owned(),
            state: AttachmentUploadState::Ready {
                recipe_hash: "blob-hash-1".to_owned(),
            },
        });

        let first_intents = app.dispatch_ui_event(UiEvent::ComposerKeyDown {
            key: "Enter".to_owned(),
            shift: false,
            key_code: 13,
            is_composing: false,
        });
        let Some(ClientIntent::Submit {
            submit: SubmitKind::Prompt,
            op_id: first_op,
            turn_key: first_turn_key,
            head_node_id: first_head,
            text,
            attachment_blobs,
            ..
        }) = first_intents.first().cloned()
        else {
            panic!("expected Submit(Prompt) intent, got {first_intents:?}");
        };
        assert!(!first_turn_key.is_empty());
        assert_eq!(first_head, Some(1));
        assert_eq!(text, "send with image");
        assert_eq!(attachment_blobs.len(), 1);
        assert!(app.composer.draft_for("s1", "main").text.is_empty());
        assert!(app.composer.pending_sends.contains_key(&first_op));

        // Simulate SSE advancing branch head while transport response was lost.
        app.ingest_server_event(ServerEventEnvelope {
            seq: 2,
            event: ServerEvent::BranchMoved {
                session_uid: "s1".to_owned(),
                branch_id: "main".to_owned(),
                head_node_id: Some(9),
                rev: 2,
            },
        });

        app.handle_prompt_response(&first_op, false, true, Some("Request failed"), None);
        let restored = app.composer.draft_for("s1", "main");
        assert_eq!(restored.text, "send with image");
        assert_eq!(restored.attachments.len(), 1);
        assert_eq!(
            restored.retry.as_ref().map(|t| t.op_id.as_str()),
            Some(first_op.as_str())
        );
        assert_eq!(
            restored.retry.as_ref().and_then(|t| t.head_node_id),
            Some(1)
        );
        assert_eq!(
            app.state.toast.as_ref().map(|t| (t.text.as_str(), t.tone)),
            Some(("Request failed", Tone::Danger))
        );

        let retry_intents = app.dispatch_ui_event(UiEvent::ComposerKeyDown {
            key: "Enter".to_owned(),
            shift: false,
            key_code: 13,
            is_composing: false,
        });
        let Some(ClientIntent::Submit {
            submit: SubmitKind::Prompt,
            op_id: retry_op,
            turn_key: retry_turn_key,
            head_node_id: retry_head,
            text: retry_text,
            attachment_blobs: retry_blobs,
            ..
        }) = retry_intents.first().cloned()
        else {
            panic!("expected retry Submit(Prompt) intent, got {retry_intents:?}");
        };
        assert_eq!(retry_op, first_op);
        assert_eq!(retry_turn_key, first_turn_key);
        assert_eq!(retry_head, Some(1));
        assert_eq!(retry_text, "send with image");
        assert_eq!(retry_blobs.len(), 1);

        app.handle_prompt_response(&retry_op, true, false, None, Some(1));
        assert!(app.composer.pending_sends.is_empty());
        assert!(app.composer.draft_for("s1", "main").text.is_empty());
        assert!(app.composer.draft_for("s1", "main").attachments.is_empty());

        // Definitive 409 rejection keeps draft+attachments but allocates a fresh op_id and head.
        app.dispatch_ui_event(UiEvent::ComposerInput {
            text: "conflict retry".to_owned(),
        });
        app.dispatch_ui_event(UiEvent::ComposerPasteFiles {
            files: vec![AttachmentMeta {
                id: "att-2".to_owned(),
                name: "diff.png".to_owned(),
                mime: "image/png".to_owned(),
                byte_len: 64,
                width: None,
                height: None,
                preview: None,
            }],
        });
        app.dispatch_ui_event(UiEvent::ComposerAttachmentUpdated {
            id: "att-2".to_owned(),
            state: AttachmentUploadState::Ready {
                recipe_hash: "blob-hash-2".to_owned(),
            },
        });
        let third_intents = app.dispatch_ui_event(UiEvent::ComposerKeyDown {
            key: "Enter".to_owned(),
            shift: false,
            key_code: 13,
            is_composing: false,
        });
        let Some(ClientIntent::Submit {
            submit: SubmitKind::Prompt,
            op_id: third_op,
            turn_key: third_turn_key,
            head_node_id: third_head,
            ..
        }) = third_intents.first().cloned()
        else {
            panic!("expected third Submit(Prompt) intent");
        };
        assert_ne!(third_op, first_op);
        assert_ne!(third_turn_key, first_turn_key);
        assert_eq!(third_head, Some(9));

        app.ingest_server_event(ServerEventEnvelope {
            seq: 3,
            event: ServerEvent::BranchMoved {
                session_uid: "s1".to_owned(),
                branch_id: "main".to_owned(),
                head_node_id: Some(12),
                rev: 3,
            },
        });
        app.handle_prompt_response(
            &third_op,
            false,
            false,
            Some("branch head is Some(12)"),
            None,
        );
        let after_409 = app.composer.draft_for("s1", "main");
        assert_eq!(after_409.text, "conflict retry");
        assert_eq!(after_409.attachments.len(), 1);
        assert_eq!(after_409.retry, None);

        let fourth_intents = app.dispatch_ui_event(UiEvent::ComposerKeyDown {
            key: "Enter".to_owned(),
            shift: false,
            key_code: 13,
            is_composing: false,
        });
        let Some(ClientIntent::Submit {
            submit: SubmitKind::Prompt,
            op_id: fourth_op,
            turn_key: fourth_turn_key,
            head_node_id: fourth_head,
            attachment_blobs: fourth_blobs,
            ..
        }) = fourth_intents.first().cloned()
        else {
            panic!("expected fourth Submit(Prompt) intent");
        };
        assert_ne!(fourth_op, third_op);
        assert_ne!(fourth_turn_key, third_turn_key);
        assert_eq!(fourth_head, Some(12));
        assert_eq!(fourth_blobs.len(), 1);
    }


    #[test]
    fn plugin_trust_tombstone_closes_pending_trust_dialog_and_clears_capsule() {
        use crate::state::{PluginRegistration, PluginTier};
        use vf_harness_proto::events::ServerEvent;
        use vf_harness_proto::ext::Origin;

        let mut app = VfWebApp::new(ThemeMode::Dark, false);
        let view_json = json!({"id": "bar", "title": "Bar", "spec": {
            "version": 1,
            "slot": { "slot": "topbar_items" },
            "local": {},
            "root": { "kind": "text", "value": "Widget" }
        }});
        app.load_path_snapshot(PathSnapshot {
            addr: vf_harness_proto::tree::SessionAddr {
                session: "s-trust".to_owned(),
                branch: "main".to_owned(),
            },
            head: None,
            rev: 1,
            view_revision: 1,
            last_seq: 1,
            nodes: Vec::new(),
            run: None,
            failure: None,
            approvals: Vec::new(),
            session_rules: Vec::new(),
            wait_for: Vec::new(),
            plugins: vec![PluginRegistration {
                plugin_id: "ws.gone".to_owned(),
                content_hash: "aaaa1111bbbb2222".to_owned(),
                origin: Origin::Project,
                tier: PluginTier::C1,
                needs_trust: true,
                views: vec![
                    serde_json::from_value(view_json.clone())
                        .unwrap_or_else(|e| panic!("bad view spec: {e}")),
                ],
                ..PluginRegistration::default()
            }],
            branches: Vec::new(),
            branch_map: Vec::new(),
            stage_layout: vf_harness_proto::layout::StageLayoutRef::default(),
            file_rollback_files: Vec::new(),
            usage: None,
            permissions: None,
            models: Vec::new(),
            wired_limit_bytes: None,
            selection: None,
            context: None,
            can_sign_out: false,
            workspace: None,
            member: None,
        });

        assert!(app.dialogs.is_open());
        assert_eq!(app.state.boundary.records().len(), 1);
        assert_eq!(
            app.state.plugin_views.get("topbar.items").map(Vec::len),
            Some(1)
        );

        app.ingest_server_event(ServerEventEnvelope {
            seq: 2,
            event: ServerEvent::DocPatch {
                session_uid: "s-trust".to_owned(),
                scope: "plugin_trust".to_owned(),
                plugin_id: "ws.gone".to_owned(),
                branch_id: Some("main".to_owned()),
                key: None,
                value: json!({
                    "plugin_id": "ws.gone",
                    "content_hash": "aaaa1111bbbb2222",
                    "origin": "project",
                    "removed": true,
                    "disabled": true,
                    "needs_trust": false,
                    "views": [],
                }),
            },
        });

        assert!(!app.dialogs.is_open());
        assert!(app.state.boundary.records().is_empty());
        assert!(app.state.plugin_views.is_empty());
        assert!(!app.state.plugin_registrations.contains_key("ws.gone"));

        app.ingest_server_event(ServerEventEnvelope {
            seq: 3,
            event: ServerEvent::DocPatch {
                session_uid: "s-trust".to_owned(),
                scope: "plugin_trust".to_owned(),
                plugin_id: "ws.gone".to_owned(),
                branch_id: Some("main".to_owned()),
                key: None,
                value: json!({
                    "plugin_id": "ws.gone",
                    "content_hash": "aaaa1111bbbb2222",
                    "origin": "project",
                    "disabled": false,
                    "needs_trust": true,
                    "tier": "C1",
                    "views": [view_json],
                }),
            },
        });
        assert!(app.dialogs.is_open());
        assert!(!app.state.boundary.is_blocked("ws.gone", "aaaa1111bbbb2222"));
        assert_eq!(
            app.state.plugin_views.get("topbar.items").map(Vec::len),
            Some(1)
        );
    }

    #[test]
    fn load_path_snapshot_reprompts_untrusted_plugins_after_dialog_reset() {
        use crate::state::{PluginRegistration, PluginTier};
        use vf_harness_proto::ext::Origin;
        use vf_harness_proto::tree::SessionAddr;

        let make_snap = |branch: &str| PathSnapshot {
            addr: SessionAddr {
                session: "s-reprompt".to_owned(),
                branch: branch.to_owned(),
            },
            head: None,
            rev: 1,
            view_revision: 1,
            last_seq: 1,
            nodes: Vec::new(),
            run: None,
            failure: None,
            approvals: Vec::new(),
            session_rules: Vec::new(),
            wait_for: Vec::new(),
            plugins: vec![PluginRegistration {
                plugin_id: "ws.untrusted".to_owned(),
                content_hash: "deadbeef1234".to_owned(),
                origin: Origin::Project,
                tier: PluginTier::C1,
                needs_trust: true,
                ..PluginRegistration::default()
            }],
            branches: Vec::new(),
            branch_map: Vec::new(),
            stage_layout: vf_harness_proto::layout::StageLayoutRef::default(),
            file_rollback_files: Vec::new(),
            usage: None,
            permissions: None,
            models: Vec::new(),
            wired_limit_bytes: None,
            selection: None,
            context: None,
            can_sign_out: false,
            workspace: None,
            member: None,
        };

        let mut app = VfWebApp::new(ThemeMode::Dark, false);
        app.load_path_snapshot(make_snap("main"));
        assert!(app.dialogs.is_open());

        app.load_path_snapshot(make_snap("alt"));
        assert!(app.dialogs.is_open());
    }

    fn phase_two_app() -> VfWebApp {
        let mut app = VfWebApp::new(ThemeMode::Light, false);
        let snap: PathSnapshot = serde_json::from_value(json!({
            "addr": {"session": "s2", "branch": "main"},
            "head": 3,
            "rev": 4,
            "last_seq": 9,
            "nodes": [
                {"id": 1, "session_uid": "s2", "parent_id": null, "kind": "user", "body": "Add retry", "created_ms": 1},
                {"id": 2, "session_uid": "s2", "parent_id": 1, "gen_id": 1, "kind": "tool_call", "body": "edit",
                 "meta": {"tool_name": "edit", "args": {"path": "src/net.rs", "old": "a", "new": "b"}}, "created_ms": 2},
                {"id": 3, "session_uid": "s2", "parent_id": 2, "gen_id": 1, "kind": "tool_result", "call_node_id": 2,
                 "body": "ok", "meta": {"tool_name": "edit"}, "created_ms": 3}
            ],
            "branches": [
                {"session_uid": "s2", "id": "main", "name": "main", "head_node_id": 3, "rev": 4, "updated_ms": 5},
                {"session_uid": "s2", "id": "try-b", "name": "try b", "head_node_id": 1, "rev": 1, "updated_ms": 9}
            ],
            "usage": {"used": 1200, "size": 8000}
        }))
        .unwrap_or_else(|e| panic!("bad snapshot: {e}"));
        app.load_path_snapshot(snap);
        app
    }

    #[test]
    fn session_list_freezes_hover_order() {
        use crate::state::SessionSummary;
        use vf_gpui::scene::DrawCommand;

        let summary = |uid: &str, title: &str, updated_ms: i64| SessionSummary {
            uid: uid.to_owned(),
            workspace: "/work/demo".to_owned(),
            title: title.to_owned(),
            archived: false,
            meta_rev: 3,
            branch_count: 1,
            preview: format!("Preview {uid}"),
            status: crate::state::SessionStatus::Idle,
            updated_ms,
            team: None,
            isolation: None,
        };
        let page = |rows: Vec<SessionSummary>| SessionPage {
            sessions: rows,
            next: None,
        };
        let mut app = VfWebApp::new(ThemeMode::Light, false);
        let snap: PathSnapshot = serde_json::from_value(json!({
            "addr": {"session": "s-a", "branch": "main"}, "head": null, "rev": 1, "last_seq": 1,
            "branches": [{"session_uid": "s-a", "id": "main", "name": "main", "head_node_id": null, "rev": 1, "updated_ms": 1}]
        }))
        .unwrap_or_else(|e| panic!("bad snapshot: {e}"));
        app.load_path_snapshot(snap);
        let (vw, vh) = (1440.0, 857.0);
        app.dispatch_ui_event(UiEvent::SessionsLoaded {
            page: page(vec![
                summary("s-a", "Alpha", 30),
                summary("s-b", "", 20),
                summary("s-c", "Gamma", 10),
            ]),
            now_ms: 100_000,
        });
        let row_order = |app: &mut VfWebApp| -> Vec<String> {
            let frame = app.render_frame(vw, vh, 1.0).scene;
            let mut rows: Vec<(f32, String)> = frame
                .hit_regions
                .iter()
                .filter_map(|r| {
                    r.id.strip_prefix("sessions:row:")
                        .map(|uid| (r.rect.y, uid.to_owned()))
                })
                .collect();
            rows.sort_by(|a, b| a.0.total_cmp(&b.0));
            rows.into_iter().map(|(_, uid)| uid).collect()
        };
        assert_eq!(row_order(&mut app), vec!["s-a", "s-b", "s-c"]);
        // The island and the list share one title rule, and an untitled row reads New session.
        let frame = app.render_frame(vw, vh, 1.0);
        assert_eq!(frame.title, "Alpha");
        let texts: Vec<String> = frame
            .scene
            .commands
            .iter()
            .filter_map(|c| match c {
                DrawCommand::Text { text, .. } => Some(text.clone()),
                _ => None,
            })
            .collect();
        assert!(texts.iter().any(|t| t == "New session"));
        assert!(!texts.iter().any(|t| t == "s-b"));

        // The pointer rests on the list: a refresh that reorders rows keeps them in place and
        // adds new rows at the end.
        let Some(row_b) = frame
            .scene
            .hit_regions
            .iter()
            .find(|r| r.id == "sessions:row:s-b")
            .cloned()
        else {
            panic!("missing row");
        };
        app.dispatch_ui_event(UiEvent::PointerMove {
            x: row_b.rect.x + 20.0,
            y: row_b.rect.y + 10.0,
        });
        app.dispatch_ui_event(UiEvent::SessionsLoaded {
            page: page(vec![
                summary("s-c", "Gamma", 50),
                summary("s-d", "Delta", 40),
                summary("s-a", "Alpha", 30),
                summary("s-b", "", 20),
            ]),
            now_ms: 100_000,
        });
        assert_eq!(row_order(&mut app), vec!["s-a", "s-b", "s-c", "s-d"]);
        // The hovered row offers its menu, and leaving the list adopts the server order.
        let hovered = app.render_frame(vw, vh, 1.0).scene;
        assert!(
            hovered
                .hit_regions
                .iter()
                .any(|r| r.id == "sessions:more:s-b")
        );
        assert!(
            !hovered
                .hit_regions
                .iter()
                .any(|r| r.id == "sessions:more:s-a")
        );
        app.dispatch_ui_event(UiEvent::PointerMove { x: 900.0, y: 400.0 });
        assert_eq!(row_order(&mut app), vec!["s-c", "s-d", "s-a", "s-b"]);

        // Rename sends the row's revision, Escape sends nothing, archive drops the row.
        let mut intents = Vec::new();
        app.handle_hit_action("sessions:rename", "s-c", &mut intents);
        assert!(matches!(intents.as_slice(),
            [ClientIntent::EditSessionTitle { session_uid, title, .. }] if session_uid == "s-c" && title == "Gamma"));
        let sent = app.dispatch_ui_event(UiEvent::SessionTitleEdited {
            session_uid: "s-c".to_owned(),
            title: Some("  Gamma notes ".to_owned()),
        });
        assert_eq!(
            sent,
            vec![ClientIntent::UpdateSession {
                session_uid: "s-c".to_owned(),
                expected_meta_rev: 3,
                title: Some("Gamma notes".to_owned()),
                archived: None,
            }]
        );
        assert!(
            app.dispatch_ui_event(UiEvent::SessionTitleEdited {
                session_uid: "s-c".to_owned(),
                title: None,
            })
            .is_empty()
        );
        let mut intents = Vec::new();
        app.handle_hit_action("sessions:archive", "s-d", &mut intents);
        assert_eq!(
            intents,
            vec![ClientIntent::UpdateSession {
                session_uid: "s-d".to_owned(),
                expected_meta_rev: 3,
                title: None,
                archived: Some(true),
            }]
        );
        let mut archived = summary("s-d", "Delta", 40);
        archived.archived = true;
        app.dispatch_ui_event(UiEvent::SessionUpdated { summary: archived });
        assert_eq!(row_order(&mut app), vec!["s-c", "s-a", "s-b"]);

        // Opening another row remembers this branch and checks out the other session.
        let mut intents = Vec::new();
        app.handle_hit_action("sessions:open", "s-b", &mut intents);
        assert_eq!(
            intents,
            vec![ClientIntent::CheckoutBranch {
                session_uid: "s-b".to_owned(),
                branch_id: "main".to_owned(),
            }]
        );
        // An agent title arrives as an event and changes the row in place.
        app.ingest_server_event(ServerEventEnvelope {
            seq: 2,
            event: vf_harness_proto::events::ServerEvent::DocPatch {
                session_uid: "s-a".to_owned(),
                scope: "session_meta".to_owned(),
                plugin_id: "session".to_owned(),
                branch_id: Some("main".to_owned()),
                key: Some("title".to_owned()),
                value: json!({"title": "Alpha renamed", "title_source": "agent", "meta_rev": 4}),
            },
        });
        assert_eq!(app.render_frame(vw, vh, 1.0).title, "Alpha renamed");
        assert_eq!(app.sessions.row("s-a").map(|r| r.meta_rev), Some(4));
    }

    #[test]
    fn session_list_scrolls_to_last_row() {
        use crate::state::SessionSummary;

        let mut app = VfWebApp::new(ThemeMode::Light, false);
        let snap: PathSnapshot = serde_json::from_value(json!({
            "addr": {"session": "s-0", "branch": "main"}, "head": null, "rev": 1, "last_seq": 1,
            "branches": [{"session_uid": "s-0", "id": "main", "name": "main", "head_node_id": null, "rev": 1, "updated_ms": 1}]
        }))
        .unwrap_or_else(|e| panic!("bad snapshot: {e}"));
        app.load_path_snapshot(snap);
        let rows = (0..40)
            .map(|i| SessionSummary {
                uid: format!("s-{i}"),
                workspace: "/work/demo".to_owned(),
                title: format!("Task {i}"),
                archived: false,
                meta_rev: 1,
                branch_count: 1,
                preview: String::new(),
                status: crate::state::SessionStatus::Idle,
                updated_ms: 1000 - i,
                team: None,
                isolation: None,
            })
            .collect();
        app.dispatch_ui_event(UiEvent::SessionsLoaded {
            page: SessionPage {
                sessions: rows,
                next: None,
            },
            now_ms: 100_000,
        });
        let (vw, vh) = (1440.0, 857.0);
        let row_rect = |frame: &SceneFrame, uid: &str| {
            frame
                .hit_regions
                .iter()
                .find(|r| r.id == format!("sessions:row:{uid}"))
                .map(|r| r.rect)
        };
        let frame = app.render_frame(vw, vh, 1.0).scene;
        let list = app.sessions.list_rect;
        assert!(row_rect(&frame, "s-39").is_none());
        assert!(app.sessions.max_scroll_y > 0.0);

        app.dispatch_ui_event(UiEvent::Wheel {
            x: list.x + 20.0,
            y: list.y + 100.0,
            delta_x: 0.0,
            delta_y: 100_000.0,
            delta_mode: 0,
        });
        assert_eq!(app.sessions.scroll_y, app.sessions.max_scroll_y);
        let frame = app.render_frame(vw, vh, 1.0).scene;
        let last = row_rect(&frame, "s-39").unwrap_or_else(|| panic!("last row not drawn"));
        // The whole row is on screen and clears the bottom of the list.
        assert_eq!(last.h, 32.0);
        assert!(last.y + last.h <= list.y + list.h - 12.0);
        assert!(row_rect(&frame, "s-0").is_none());

        // The list holds still while the rename field is open.
        app.sessions.editing = Some("s-39".to_owned());
        app.dispatch_ui_event(UiEvent::Wheel {
            x: list.x + 20.0,
            y: list.y + 100.0,
            delta_x: 0.0,
            delta_y: -200.0,
            delta_mode: 0,
        });
        assert_eq!(app.sessions.scroll_y, app.sessions.max_scroll_y);
    }

    #[test]
    fn session_list_reads_once_at_a_time() {
        use crate::state::SessionPage;

        let snap = || -> PathSnapshot {
            serde_json::from_value(json!({
                "addr": {"session": "s-a", "branch": "main"}, "head": null, "rev": 1, "last_seq": 1,
                "branches": [{"session_uid": "s-a", "id": "main", "name": "main", "head_node_id": null, "rev": 1, "updated_ms": 1}]
            }))
            .unwrap_or_else(|e| panic!("bad snapshot: {e}"))
        };
        let reads = |app: &mut VfWebApp| {
            app.render_frame(1440.0, 857.0, 1.0)
                .intents
                .iter()
                .filter(|i| matches!(i, ClientIntent::LoadSessions))
                .count()
        };
        let mut app = VfWebApp::new(ThemeMode::Light, false);
        app.load_path_snapshot(snap());
        app.dispatch_ui_event(UiEvent::SessionsStale);
        assert_eq!(reads(&mut app), 1, "a snapshot asks for the list once");
        assert_eq!(reads(&mut app), 0);
        // Another snapshot while the read is in flight waits for it.
        app.load_path_snapshot(snap());
        app.dispatch_ui_event(UiEvent::SessionsStale);
        assert_eq!(reads(&mut app), 0);
        app.dispatch_ui_event(UiEvent::SessionsLoaded {
            page: SessionPage {
                sessions: Vec::new(),
                next: None,
            },
            now_ms: 1,
        });
        assert_eq!(reads(&mut app), 1);

        // A failed create shows why, and leaving the window unfreezes the list.
        app.dispatch_ui_event(UiEvent::SessionCreateFailed {
            message: "The workspace is gone.".to_owned(),
        });
        assert_eq!(
            app.state.toast.as_ref().map(|t| t.text.as_str()),
            Some("The workspace is gone.")
        );
        app.rail_open_override = Some(true);
        app.render_frame(1440.0, 857.0, 1.0);
        let list = app.sessions.list_rect;
        app.dispatch_ui_event(UiEvent::PointerMove {
            x: list.x + 20.0,
            y: list.y + 20.0,
        });
        assert!(app.sessions.hovering);
        app.dispatch_ui_event(UiEvent::PointerLeave);
        assert!(!app.sessions.hovering);
    }



    fn key(app: &mut VfWebApp, mod_primary: bool, alt: bool, k: &str) -> Vec<ClientIntent> {
        app.route_key_down(mod_primary, false, alt, false, k.to_owned(), "s2", "main")
            .1
    }



    #[test]
    fn rollback_opens_from_a_card_arms_applies_once_and_settles_the_record_after_the_toast_expires()
    {
        let mut app = phase_two_app();
        app.now_ms = 1000;
        let mut intents = Vec::new();
        app.handle_hit_action("rollback:open", "2", &mut intents);
        assert!(matches!(
            intents.as_slice(),
            [ClientIntent::RollbackPreflight {
                anchor: Some(1),
                tip: 3,
                ..
            }]
        ));
        let plan: FileRollbackPlan = serde_json::from_value(json!({
            "kind": "file_rollback_plan", "plan_id": "rbp_1", "plan_fp": "fp1",
            "range": {"anchor_node_id": 1, "tip_node_id": 3, "steps": 2, "first_step": 2},
            "files": [{"path": "src/net.rs", "change": "modified", "status": "clean",
              "default_choice": "restore_before", "call_node_ids": [2], "binary": false,
              "before": {"hash": "aa", "bytes": 10, "lines": 1},
              "after": {"hash": "bb", "bytes": 12, "lines": 1},
              "current": {"hash": "bb", "bytes": 12, "lines": 1}}],
            "untracked": [], "blocked": null
        }))
        .unwrap_or_else(|e| panic!("bad plan: {e}"));
        app.handle_rollback_plan(plan);
        assert!(app.rollback.is_some());
        let frame = app.render_frame(1400.0, 900.0, 1.0);
        assert!(frame.security_dialog_open);
        assert!(frame.composer_disabled);

        assert!(key(&mut app, true, false, "Enter").is_empty());
        app.now_ms = 1600;
        let _ = app.route_key_down(false, false, false, false, "Tab".to_owned(), "s2", "main");
        assert_eq!(
            app.rollback.as_ref().map(|d| d.focus),
            Some(RollbackFocus::Approve)
        );
        assert!(key(&mut app, false, false, "Enter").is_empty());
        assert!(app.rollback.is_some());
        let sent = key(&mut app, true, false, "Enter");
        let op = sent
            .iter()
            .find_map(|i| match i {
                ClientIntent::FileRollback { op_id, choices, .. } => {
                    assert_eq!(choices.len(), 1);
                    Some(op_id.clone())
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("rollback was not sent"));
        assert!(key(&mut app, false, false, "Escape").is_empty());
        assert!(app.rollback.is_some());
        app.handle_rollback_apply_response(
            &op,
            true,
            r#"{"record_node_id": 4, "outcomes": [{"path": "src/net.rs", "outcome": "pending"}]}"#,
        );
        assert!(app.rollback.is_none());
        assert_eq!(app.focused_node_id, Some(4));
        assert_eq!(
            app.undo_toast.as_ref().map(|toast| toast.text.as_str()),
            Some("Rolling back files")
        );
        // The settlement arrives after the pending toast has expired.
        app.now_ms += 7000;
        let _ = app.render_frame(1280.0, 800.0, 1.0);
        assert!(app.undo_toast.is_none());
        app.ingest_server_event(ServerEventEnvelope {
            seq: 10,
            event: vf_harness_proto::events::ServerEvent::FileRollbackSettled {
                session_uid: "s2".to_owned(),
                branch_id: "main".to_owned(),
                node_id: 4,
                outcomes: serde_json::from_value(json!([
                    {"path": "src/net.rs", "outcome": "restored", "saved_blob_hash": "bb"}
                ]))
                .unwrap_or_else(|e| panic!("{e}")),
            },
        });
        let row = app
            .state
            .rollback_rows
            .get(&4)
            .and_then(|r| r.first())
            .cloned();
        assert_eq!(
            row.as_ref().and_then(|r| r.outcome),
            Some(vf_harness_proto::rollback::FileRollbackOutcome::Restored)
        );
        assert_eq!(row.and_then(|r| r.saved_blob_hash), Some("bb".to_owned()));
        assert_eq!(
            app.undo_toast.as_ref().map(|toast| toast.text.as_str()),
            Some("1 file rolled back")
        );
    }

    #[test]
    fn late_deltas_never_revive_a_finished_run() {
        let mut app = phase_two_app();
        let ev = |seq: u64, event| ServerEventEnvelope { seq, event };
        use vf_harness_proto::events::ServerEvent;
        app.ingest_server_event(ev(
            20,
            ServerEvent::RunState {
                session_uid: "s2".to_owned(),
                branch_id: "main".to_owned(),
                run_id: 7,
                epoch: 1,
                phase: RunPhase::Done,
                resume_turn_key: None,
            },
        ));
        app.ingest_server_event(ev(
            0,
            ServerEvent::TokenDelta {
                session_uid: "s2".to_owned(),
                branch_id: "main".to_owned(),
                run_id: 7,
                epoch: 1,
                delta: "late".to_owned(),
            },
        ));
        app.ingest_server_event(ev(
            0,
            ServerEvent::ReasoningDelta {
                session_uid: "s2".to_owned(),
                branch_id: "main".to_owned(),
                run_id: 7,
                epoch: 1,
                delta: "late".to_owned(),
            },
        ));
        assert!(!app.state.active_runs.contains_key("main"));
    }








    #[test]
    fn signout_keeps_draft_and_fences_stream() {
        let mut app = VfWebApp::new(ThemeMode::Light, false);
        app.state.set_op_prefix("s2");

        let make_snap = |can_sign_out: bool| -> PathSnapshot {
            serde_json::from_value(json!({
                "addr": { "session": "s1", "branch": "main" },
                "head": 2,
                "rev": 2,
                "last_seq": 2,
                "nodes": [
                    { "id": 1, "session_uid": "s1", "parent_id": null, "kind": "user", "body": "Check host menu settings", "created_ms": 1000 },
                    { "id": 2, "session_uid": "s1", "parent_id": 1, "kind": "assistant", "body": "Host menu ready.", "created_ms": 2000 }
                ],
                "branches": [
                    { "session_uid": "s1", "id": "main", "name": "main", "head_node_id": 2, "rev": 2, "updated_ms": 2000 }
                ],
                "permissions": {
                    "mode": "ask",
                    "sandbox": "workspace-write",
                    "allow_network": false
                },
                "context": {
                    "model": "qwen-32b",
                    "used": 14000,
                    "window": 128000,
                    "soft": 76800,
                    "hard": 111616,
                    "effective": 76800,
                    "ratio": 60,
                    "reserve": 16384
                },
                "can_sign_out": can_sign_out
            }))
            .unwrap_or_else(|e| panic!("s2 snap: {e}"))
        };

        // 1. can_sign_out = false hides Sign out in the host menu.
        app.load_path_snapshot(make_snap(false));
        app.host_menu_open = true;
        let frame_no_signout = app.render_frame(1440.0, 857.0, 1.0);
        assert!(
            !frame_no_signout
                .scene
                .hit_regions
                .iter()
                .any(|h| h.action == "ring0:sign_out"),
            "Sign out must be hidden when can_sign_out is false"
        );
        // Limits are shown read-only (no edit-hard-limit action in host menu).
        assert!(frame_no_signout.scene.all_commands().any(|c| matches!(
            c,
            vf_gpui::scene::DrawCommand::Text { text, .. } if text.contains("111k hard cap")
        )));
        assert!(
            !frame_no_signout
                .scene
                .hit_regions
                .iter()
                .any(|h| h.action.contains("edit_limit") || h.action.contains("set_hard")),
            "host limits must remain read-only"
        );

        // 2. can_sign_out = true shows Sign out; theme & glass switches update state & emit intents.
        app.load_path_snapshot(make_snap(true));
        app.host_menu_open = true;
        let frame_signout = app.render_frame(1440.0, 857.0, 1.0);
        assert!(
            frame_signout
                .scene
                .hit_regions
                .iter()
                .any(|h| h.action == "ring0:sign_out"),
            "Sign out must be visible when can_sign_out is true"
        );

        let mut theme_intents = Vec::new();
        app.handle_hit_action("ring0:set_theme", "dark", &mut theme_intents);
        assert_eq!(app.mode, ThemeMode::Dark);
        assert_eq!(
            app.state.theme_preference,
            crate::state::ThemePreference::Dark
        );
        assert_eq!(theme_intents.len(), 1);
        let theme_proj = theme_intents[0]
            .project(&mut app.state)
            .unwrap_or_else(|e| panic!("project theme: {e}"));
        assert_eq!(theme_proj["kind"], "set_theme");
        assert_eq!(theme_proj["preference"], "dark");

        let mut glass_intents = Vec::new();
        app.handle_hit_action("ring0:set_glass", "solid", &mut glass_intents);
        assert_eq!(
            app.state.glass_preference,
            crate::state::GlassPreference::Solid
        );
        let glass_proj = glass_intents[0]
            .project(&mut app.state)
            .unwrap_or_else(|e| panic!("project glass: {e}"));
        assert_eq!(glass_proj["kind"], "set_glass");
        assert_eq!(glass_proj["mode"], "solid");

        // 3. Sign out preserves the active composer draft and fences stale SSE events.
        app.dispatch_ui_event(UiEvent::ComposerInput {
            text: "Unsent draft that must survive sign-out and 401".to_owned(),
        });
        let mut signout_intents = Vec::new();
        app.handle_hit_action("ring0:sign_out", "", &mut signout_intents);
        assert_eq!(signout_intents.len(), 1);
        let signout_proj = signout_intents[0]
            .project(&mut app.state)
            .unwrap_or_else(|e| panic!("project signout: {e}"));
        assert_eq!(signout_proj["kind"], "sign_out");
        assert!(app.state.stream_fenced);
        assert_eq!(
            app.composer.draft_for("s1", "main").text,
            "Unsent draft that must survive sign-out and 401"
        );

        // Stale SSE event after sign-out / 401 is dropped by the stream fence.
        let nodes_before = app.state.nodes.len();
        app.ingest_server_event(ServerEventEnvelope {
            seq: 3,
            event: vf_harness_proto::events::ServerEvent::NodeCommitted {
                session_uid: "s1".to_owned(),
                branch_id: "main".to_owned(),
                node: Node {
                    id: 99,
                    session_uid: "s1".to_owned(),
                    parent_id: Some(2),
                    gen_id: None,
                    kind: NodeKind::Assistant,
                    call_node_id: None,
                    call_id: None,
                    body: "Stale event from old stream".to_owned(),
                    meta: None,
                    blobs: Vec::new(),
                    created_ms: 3000,
                },
            },
        });
        assert_eq!(app.state.nodes.len(), nodes_before);
        assert!(!app.state.nodes.contains_key(&99));

        // 4. Reloading authenticated snapshot clears the fence and still preserves the draft.
        app.load_path_snapshot(make_snap(true));
        assert!(!app.state.stream_fenced);
        assert_eq!(
            app.composer.draft_for("s1", "main").text,
            "Unsent draft that must survive sign-out and 401"
        );
    }

    #[test]
    fn tooltip_dispatch_ui_event_lifecycle() {
        let mut app = VfWebApp::new(ThemeMode::Dark, false);
        let mut scene = vf_gpui::scene::SceneBuilder::new(1280.0, 800.0, 1.0);
        let btn_rect = Rect::new(100.0, 200.0, 32.0, 28.0);
        crate::ui::hit(&mut scene, btn_rect, "test:unload", "");
        scene.tooltip("test:unload", "Unload model", Some("U"));
        app.last_frame = Some(scene.finish());

        app.dispatch_ui_event(UiEvent::Tick { now_ms: 1_000 });
        app.dispatch_ui_event(UiEvent::PointerMove { x: 112.0, y: 212.0 });
        assert_eq!(app.tooltip.next_timer_ms(1_000, false), Some(500));
        assert!(app.tooltip.active_render(1_000, false).is_none());

        // Once the 120 ms button hover ease settles, compute_next_timer_ms reflects the tooltip dwell timer.
        for t in [1_050, 1_100, 1_150] {
            app.dispatch_ui_event(UiEvent::Tick { now_ms: t });
        }
        assert_eq!(app.compute_next_timer_ms(), Some(350));

        app.dispatch_ui_event(UiEvent::Tick { now_ms: 1_500 });
        assert!(app.tooltip.active_render(1_500, false).is_some());
        assert_eq!(app.compute_next_timer_ms(), Some(16));

        let mut overlay_scene = vf_gpui::scene::SceneBuilder::new(1280.0, 800.0, 1.0);
        let pal = crate::tokens::Palette2026::for_mode(app.mode);
        let Some((target, alpha)) = app.tooltip.active_render(1_620, false) else {
            panic!("expected tooltip at 620 ms");
        };
        crate::tooltip::render_tooltip(
            &mut overlay_scene,
            &pal,
            &crate::browser_measure::LiveMeasurer::new(&app.measurer),
            Rect::new(0.0, 0.0, 1280.0, 800.0),
            target,
            alpha,
        );
        let rendered = overlay_scene.finish();
        assert!(rendered.commands.is_empty());
        assert!(!rendered.overlay.is_empty());

        app.dispatch_ui_event(UiEvent::Tick { now_ms: 1_620 });
        assert_eq!(app.compute_next_timer_ms(), None);

        app.dispatch_ui_event(UiEvent::PointerDown {
            x: 112.0,
            y: 212.0,
            clicks: 1,
            shift: false,
            button: 0,
        });
        assert!(app.tooltip.active_render(1_620, false).is_none());

        // Jittering PointerMove on the same hit id after dismiss must not re-arm the tooltip.
        app.dispatch_ui_event(UiEvent::PointerMove { x: 112.5, y: 212.5 });
        app.dispatch_ui_event(UiEvent::Tick { now_ms: 2_220 });
        assert!(app.tooltip.active_render(2_220, false).is_none());
        assert_eq!(app.compute_next_timer_ms(), None);
    }

    #[test]
    fn diff_line_mention_reads_the_real_git_diff_and_settles_without_repaint() {
        use vf_harness_proto::workspace::{
            GitDiffHunk, GitDiffLine, GitDiffView, GitFileDiff, GitFileStatus, GitLineKind,
        };

        let mut app = rich_app(false);
        app.set_now_ms(1_000);
        let diff = GitDiffView {
            git: true,
            base: Some("dc737b5".to_owned()),
            truncated: false,
            files: vec![
                GitFileDiff {
                    path: "src/lib.rs".to_owned(),
                    status: GitFileStatus::Modified,
                    added: 1,
                    removed: 1,
                    binary: false,
                    truncated: false,
                    hunks: vec![GitDiffHunk {
                        old_start: 41,
                        old_lines: 2,
                        new_start: 41,
                        new_lines: 2,
                        lines: vec![
                            GitDiffLine {
                                kind: GitLineKind::Removed,
                                old_line: Some(41),
                                new_line: None,
                                text: "old".to_owned(),
                            },
                            GitDiffLine {
                                kind: GitLineKind::Added,
                                old_line: None,
                                new_line: Some(42),
                                text: "new".to_owned(),
                            },
                        ],
                    }],
                },
                GitFileDiff {
                    path: "bash_only.rs".to_owned(),
                    status: GitFileStatus::Added,
                    added: 1,
                    removed: 0,
                    binary: false,
                    truncated: false,
                    hunks: vec![GitDiffHunk {
                        old_start: 0,
                        old_lines: 0,
                        new_start: 1,
                        new_lines: 1,
                        lines: vec![GitDiffLine {
                            kind: GitLineKind::Added,
                            old_line: None,
                            new_line: Some(1),
                            text: "fn x() {}".to_owned(),
                        }],
                    }],
                },
            ],
        };
        app.set_session_diff("rich", diff);
        app.set_reduced_motion(true);
        app.handle_hit_action("topbar:changes", "", &mut Vec::new());
        app.set_reduced_motion(false);
        let frame = app.render_frame(1440.0, 900.0, 1.0);
        assert!(frame.scene.hit_regions.iter().any(|h| h.action == "diff:revert_file" && h.payload == "src/lib.rs"));
        assert!(!frame.scene.hit_regions.iter().any(|h| h.action == "diff:revert_file" && h.payload == "bash_only.rs"));
        assert!(frame.scene.hit_regions.iter().any(|h| h.action == "diff:mention_line" && h.payload == "src/lib.rs:42"));

        let mut intents = Vec::new();
        app.last_shift_down = false;
        assert!(app.handle_hit_action("diff:mention_line", "src/lib.rs:42", &mut intents));
        assert_eq!(app.composer.draft_for("rich", "main").text, "@src/lib.rs:L42 ");
        assert!(intents.iter().any(|i| matches!(i, ClientIntent::FocusComposer)));
        assert!(app.any_surface_anim_active());

        app.last_shift_down = true;
        assert!(app.handle_hit_action("diff:mention_line", "src/lib.rs:47", &mut intents));
        assert_eq!(app.composer.draft_for("rich", "main").text, "@src/lib.rs:L42-47 ");

        // Animation settles to zero repaint after 400ms
        app.set_now_ms(1_400);
        assert!(!app.any_surface_anim_active());
        assert_eq!(app.deck_border_pulse(), 0.0);
    }

    #[test]
    fn worktree_launchpad_applies_the_patch_and_archives() {
        use vf_harness_proto::workspace::{ApplyPatchResult, GitDiffView, IsolationKind};

        let mut app = VfWebApp::new(ThemeMode::Light, false);
        let snap: PathSnapshot = serde_json::from_value(json!({
            "addr": {"session": "wt-1", "branch": "main"}, "head": null, "rev": 1, "last_seq": 1,
            "branches": [{"session_uid": "wt-1", "id": "main", "name": "main", "head_node_id": null, "rev": 1, "updated_ms": 1}]
        }))
        .unwrap_or_else(|e| panic!("bad snapshot: {e}"));
        app.load_path_snapshot(snap);
        app.set_session_diff("wt-1", GitDiffView { git: true, base: None, files: Vec::new(), truncated: false });

        let frame = app.render_frame(1440.0, 900.0, 1.0);
        assert!(frame.scene.hit_regions.iter().any(|h| h.action == "launchpad:workspace_menu"));

        let mut intents = Vec::new();
        assert!(app.handle_hit_action("launchpad:set_workspace", "worktree", &mut intents));
        assert!(app.launchpad_worktree);

        // Preflight conflict disables confirm; clean preflight requires arming delay + Mod+Enter
        app.set_now_ms(1_000);
        app.handle_apply_patch_result(
            "worktree",
            "wt-1",
            true,
            ApplyPatchResult {
                applied: false,
                dry_run: true,
                files: vec!["src/lib.rs".to_owned()],
                conflicts: Vec::new(),
                message: String::new(),
            },
            &mut intents,
        );
        // Bare Enter never confirms; Mod+Enter before 500ms arming delay does not confirm
        let out_bare = app.route_phase_two_key(false, false, false, false, "Enter", false);
        assert!(out_bare.is_some_and(|v| v.is_empty()));
        let out_early = app.route_phase_two_key(true, false, false, false, "Enter", false);
        assert!(out_early.is_some_and(|v| v.is_empty()));
        app.set_now_ms(1_600);
        let out_armed = app.route_phase_two_key(true, false, false, false, "Enter", false);
        assert!(out_armed.is_some_and(|v| v.iter().any(|i| matches!(i, ClientIntent::ApplyWorktree { dry_run: false, .. }))));

        app.handle_apply_patch_result(
            "worktree",
            "wt-1",
            false,
            ApplyPatchResult {
                applied: false,
                dry_run: true,
                files: vec!["src/lib.rs".to_owned()],
                conflicts: vec!["src/lib.rs".to_owned()],
                message: "conflict".to_owned(),
            },
            &mut intents,
        );
        let frame = app.render_frame(1440.0, 900.0, 1.0);
        assert!(!frame.scene.hit_regions.iter().any(|h| h.action == "worktree:apply_confirm"));
        assert!(frame.scene.hit_regions.iter().any(|h| h.action == "worktree:apply_cancel"));

        // Real ServerEvent triggers diff refresh
        use vf_harness_proto::events::{RunPhase, ServerEvent};
        use vf_harness_proto::tree::ExecStatus;
        assert!(VfWebApp::should_refresh_diff(&ServerEvent::ToolCallUpdated {
            session_uid: "s".to_owned(),
            branch_id: "main".to_owned(),
            run_id: 1,
            call_node_id: 2,
            tool: "bash".to_owned(),
            status: ExecStatus::Done,
        }));
        assert!(VfWebApp::should_refresh_diff(&ServerEvent::RunState {
            session_uid: "s".to_owned(),
            branch_id: "main".to_owned(),
            run_id: 1,
            epoch: 1,
            phase: RunPhase::Done,
            resume_turn_key: None,
        }));
        assert!(!VfWebApp::should_refresh_diff(&ServerEvent::RunState {
            session_uid: "s".to_owned(),
            branch_id: "main".to_owned(),
            run_id: 1,
            epoch: 1,
            phase: RunPhase::Running,
            resume_turn_key: None,
        }));
        assert!(VfWebApp::should_refresh_diff(&ServerEvent::FileRollbackSettled {
            session_uid: "s".to_owned(),
            branch_id: "main".to_owned(),
            node_id: 3,
            outcomes: Vec::new(),
        }));

        // Dirty worktree archive opens Keep/Discard modal
        app.sessions.rows.push(SessionSummary {
            uid: "wt-1".to_owned(),
            workspace: "vesperforge".to_owned(),
            title: "wt".to_owned(),
            archived: false,
            meta_rev: 2,
            branch_count: 1,
            preview: String::new(),
            status: crate::state::SessionStatus::Idle,
            updated_ms: 1,
            team: None,
            isolation: Some(IsolationKind::Worktree),
        });
        assert!(app.handle_hit_action("sessions:archive", "wt-1", &mut intents));
        assert!(intents.iter().any(|i| matches!(i, ClientIntent::CheckArchiveWorktree { .. })));
    }

    #[test]
    fn approval_collapse_stops_redrawing_after_its_duration() {
        let mut fold = crate::stream::StreamFold::default();
        fold.approval_collapse.begin_frame();
        assert_eq!(fold.approval_collapse.sync("approval:42", true, 1_000), 1.0);
        fold.approval_collapse.end_frame(1_000);
        assert!(!fold.approval_collapse.is_animating(1_000));

        fold.approval_collapse.begin_frame();
        let mid = fold.approval_collapse.sync("approval:42", false, 1_000);
        assert!((mid - 1.0).abs() < 1e-4);
        fold.approval_collapse.end_frame(1_000);
        assert!(fold.approval_collapse.is_animating(1_000));

        let done_ms = 1_000 + crate::tokens::M_ENTER + 1;
        fold.approval_collapse.begin_frame();
        let end_t = fold.approval_collapse.sync("approval:42", false, done_ms);
        assert!(end_t <= 0.001);
        fold.approval_collapse.end_frame(done_ms);
        assert!(!fold.approval_collapse.is_animating(done_ms));
    }

    #[test]
    fn approval_request_fills_the_session_rule_and_sends_allow_in_session() {
        let mut app = VfWebApp::new(ThemeMode::Dark, false);
        app.load_path_snapshot(PathSnapshot {
            addr: vf_harness_proto::tree::SessionAddr {
                session: "s1".to_owned(),
                branch: "main".to_owned(),
            },
            head: None,
            rev: 1,
            view_revision: 1,
            last_seq: 1,
            nodes: Vec::new(),
            run: None,
            failure: None,
            approvals: Vec::new(),
            session_rules: Vec::new(),
            wait_for: Vec::new(),
            plugins: Vec::new(),
            branches: Vec::new(),
            branch_map: Vec::new(),
            stage_layout: vf_harness_proto::layout::StageLayoutRef::default(),
            file_rollback_files: Vec::new(),
            usage: None,
            permissions: None,
            models: Vec::new(),
            wired_limit_bytes: None,
            selection: None,
            context: None,
            can_sign_out: false,
            workspace: None,
            member: None,
        });
        let rule = vf_harness_proto::events::SessionRuleView {
            id: "cmd:cargo test".to_owned(),
            kind: vf_harness_proto::events::SessionRuleKind::Command,
            label: "cargo test".to_owned(),
        };
        app.state.apply_server_event(ServerEventEnvelope {
            seq: 2,
            event: vf_harness_proto::events::ServerEvent::ApprovalRequested {
                session_uid: "s1".to_owned(),
                branch_id: "main".to_owned(),
                run_id: 1,
                approval: ApprovalId {
                    call_node_id: 9,
                    fingerprint: "fp9".to_owned(),
                },
                tool: "bash".to_owned(),
                args: json!({ "command": "cargo test -p vf-web" }),
                principal: "root:1".to_owned(),
                session_rule: Some(rule.clone()),
            },
        });
        assert_eq!(
            app.state.execs.get(&9).and_then(|o| o.session_rule.as_ref()),
            Some(&rule)
        );
        let mut intents = Vec::new();
        app.handle_hit_action("approval:split_menu", "9:fp9", &mut intents);
        assert_eq!(app.fold.split_menu_for.as_deref(), Some("9:fp9"));
        app.handle_hit_action("approval:allow_session", "9:fp9", &mut intents);
        assert!(app.fold.split_menu_for.is_none());
        assert!(matches!(
            intents.as_slice(),
            [ClientIntent::ResolveApproval {
                approval: ApprovalId { call_node_id: 9, .. },
                decision: ApprovalDecision::AllowSession,
            }]
        ));
    }

    #[test]
    fn at_mention_ignores_emails_and_drills_into_directories() {
        assert_eq!(crate::mention_menu::active_at_token("lin@example.com"), None);
        assert_eq!(
            crate::mention_menu::active_at_token("inspect @crates/vf"),
            Some((8, "crates/vf"))
        );
        assert_eq!(crate::mention_menu::active_at_token("@"), Some((0, "")));

        let mut st = ClientState::new(false);
        st.workspace_files = vec![
            "crates/vf-harness/".to_owned(),
            "crates/vf-web/src/app.rs".to_owned(),
            "web/other.rs".to_owned(),
        ];
        let items = crate::mention_menu::build_at_items(&st, None, "crates/");
        assert_eq!(items.len(), 2);
        assert_eq!(items.first().map(|i| i.is_dir), Some(true));
        assert!(items.iter().all(|i| i.insert_text.starts_with("@crates/")));
    }

    #[cfg(feature = "visual-fixture")]
    #[test]
    fn bento_and_changes_scenes_keep_chrome_copy_to_the_whitelist() {
        let allowed_chrome: &[&str] = &[
            "New session", "Active", "vesperforge", "northstar",
            "Details", "Trail", "Changes", "Team", "Apply",
            "Send", "Stop", "Stop all", "Ask", "Full access",
            "In place", "Worktree", "Warm", "Start a team", "External",
            "Needs approval", "Running", "Idle",
            "Thought 6.0s", "Thought 8.0s", "steps", "Picked up", "lead",
            "Why does fetch give up on the first timeout?",
            "Add a retry with backoff to fetch() and keep the tests green.",
            "Compare against this screenshot and list what is still off.",
            "Steer or queue", "Ask, or type / for commands", "Direct the team",
            "Decoding", "KV", "prefill", "steer", "lanes", "tok",
            "Allow once", "Deny", "Deny and steer", "workspace write",
            "Read 4 files", "Lead", "Coordinating 2 tasks",
            "fetch retry backoff", "Port CLI flags to derive", "Release 0.9 checklist",
            "Explain scheduler admission", "Glass alignment check", "Profile cold start",
            "Mobile table selection", "index export bench",
            "Freeze main and list what blocks 0.9.",
            "Verify liquid glass and hover feedback on every clickable control.",
            "report ready, 3 findings", "patch ready, 2 files",
            "Two blockers. Hover and press feedback is missing on some controls, and the glass tiers drift",
            "between light and dark.", "refreshes the glass snapshots.", ". worker-2",
            "2 running", "@Everyone", "@Lead", "Workspace write", "tok/s", "worker-2 wants to run",
            "Splitting this in two. worker-1 audits hover and press states in",
            ". worker-2 refreshes the glass snapshots.",
            "All 12 tests pass. The retry is exponential from 200 ms, capped at 5 s, and only fires on timeouts, so other errors still surface immediately.",
            "calls send once and returns the first error, so a single timeout fails the whole call.",
            "I'll add the retry in one place so every caller gets it.",
            "Fixed optical centering in", "and the glass budget check. Context accounting now matches the pill.",
            "covers the cap and the timeout-only path. Callers need no cha",
            "DeepSeek-V4.1", "Qwen3.8-27B", "High", "Qwen4-35B-A3B",
            "Resume fetch retry backoff", "Review 3 modified files", "New session",
            "worker-1", "worker-2", "worker-3", "worker-4", "worker-5", "worker-6",
            "worker-7", "worker-8", "worker-9", "worker-10", "worker-11", "spawned", "wants to run",
        ];

        // Reply text of the fixture turns as it wraps beside an open drawer. It is data, not chrome.
        let fixture_prose: &[&str] = &[
            "12 passed", "calls", "in", "covers the cap and", "the whole call.",
            "All 12 tests pass. The retry is exponential from 200 ms, capped at 5 s, and only fires on",
            "once and returns the first error, so a single timeout fails",
            "the timeout-only path. Callers need no cha",
            "timeouts, so other errors still surface immediately.",
        ];
        for (name, vw, vh) in [
            ("bento-4", 1440.0, 900.0),
            ("bento-6", 1440.0, 900.0),
            ("bento-12", 1440.0, 900.0),
            ("changes-3-open", 1440.0, 900.0),
            ("changes-8-collapsed", 1440.0, 900.0),
            ("changes-apply-header", 1440.0, 900.0),
            ("launchpad-worktree-chip", 1440.0, 900.0),
            ("peek-running", 1440.0, 900.0),
        ] {
            let mut app = VfWebApp::new(ThemeMode::Light, false);
            app.load_demo_state(name);
            let frame = app.render_frame(vw, vh, 1.0);
            assert!(!frame.scene.commands.is_empty(), "{name} rendered empty");
            crate::ui::assert_chrome_copy_whitelist(&frame.scene, None, fixture_prose, allowed_chrome);
            if name == "bento-12" {
                assert!(frame.scene.hit_regions.iter().any(|h| h.action == "inspector:tab" && h.payload == "team"));
            }
            if name == "changes-apply-header" {
                for tab in ["details", "trail", "changes"] {
                    assert!(frame.scene.hit_regions.iter().any(|h| h.action == "inspector:tab" && h.payload == tab), "missing tab {tab}");
                }
                assert!(!frame.scene.hit_regions.iter().any(|h| h.action == "inspector:tab" && h.payload == "team"));
            }
            if name == "peek-running" {
                for tab in ["details", "trail", "changes", "team"] {
                    assert!(frame.scene.hit_regions.iter().any(|h| h.action == "inspector:tab" && h.payload == tab), "peek missing tab {tab}");
                }
            }
        }
    }

    #[test]
    fn changes_drawer_scrolls_three_long_files_with_footers_to_the_bottom() {
        use crate::tokens::RectExt;
        use vf_harness_proto::workspace::{
            GitDiffHunk, GitDiffLine, GitDiffView, GitFileDiff, GitFileStatus, GitLineKind,
        };

        let mut app = rich_app(false);
        let make_file = |path: &str| {
            let mut lines = Vec::new();
            for i in 1..=20 {
                lines.push(GitDiffLine {
                    kind: GitLineKind::Added,
                    old_line: None,
                    new_line: Some(i),
                    text: format!("let line_{i} = \"value_{i}\";"),
                });
            }
            GitFileDiff {
                path: path.to_owned(),
                status: GitFileStatus::Modified,
                added: 20,
                removed: 0,
                binary: false,
                truncated: false,
                hunks: vec![GitDiffHunk {
                    old_start: 0,
                    old_lines: 0,
                    new_start: 1,
                    new_lines: 20,
                    lines,
                }],
            }
        };
        app.set_session_diff(
            "rich",
            GitDiffView {
                git: true,
                base: Some("dc737b5".to_owned()),
                truncated: false,
                files: vec![
                    make_file("src/one.rs"),
                    make_file("src/two.rs"),
                    make_file("src/three.rs"),
                ],
            },
        );
        app.set_reduced_motion(true);
        app.handle_hit_action("topbar:changes", "", &mut Vec::new());
        app.set_reduced_motion(false);

        let _ = app.render_frame(1280.0, 620.0, 1.0);
        assert!(app.right_stage_metrics.max_scroll_y > 0.0);

        let _ = app.dispatch_ui_event(UiEvent::Wheel {
            x: 1120.0,
            y: 300.0,
            delta_x: 0.0,
            delta_y: 5000.0,
            delta_mode: 0,
        });
        let frame = app.render_frame(1280.0, 620.0, 1.0);
        assert!(app.diff_scroll_y > 0.0);

        let Some(last_footer) = frame
            .scene
            .hit_regions
            .iter()
            .find(|h| h.action == "diff:expand" && h.payload == "src/three.rs")
        else {
            panic!("third file should render a +N lines footer");
        };
        assert!(
            last_footer.rect.bottom() <= 620.0,
            "last file footer bottom {} must fit inside viewport 620.0",
            last_footer.rect.bottom()
        );
    }

    #[test]
    fn member_peek_scrolls_without_lead_changes_and_arms_the_apply_timer() {
        use crate::tokens::RectExt;
        use vf_harness_proto::workspace::{
            ApplyPatchResult, GitDiffHunk, GitDiffLine, GitDiffView, GitFileDiff, GitFileStatus,
            GitLineKind,
        };

        let mut app = VfWebApp::new(ThemeMode::Light, false);
        assert!(app.state.workspace_diff.is_none());

        let long_line = "let very_long_identifier_name_that_exceeds_drawer_width = 1234567890_1234567890_1234567890;";
        let make_file = |path: &str| {
            let mut lines = vec![GitDiffLine {
                kind: GitLineKind::Added,
                old_line: None,
                new_line: Some(1),
                text: long_line.to_owned(),
            }];
            for i in 2..=18 {
                lines.push(GitDiffLine {
                    kind: GitLineKind::Added,
                    old_line: None,
                    new_line: Some(i),
                    text: format!("let m_{i} = {i};"),
                });
            }
            GitFileDiff {
                path: path.to_owned(),
                status: GitFileStatus::Modified,
                added: 18,
                removed: 0,
                binary: false,
                truncated: false,
                hunks: vec![GitDiffHunk {
                    old_start: 0,
                    old_lines: 0,
                    new_start: 1,
                    new_lines: 18,
                    lines,
                }],
            }
        };
        app.load_team_snapshot(team::TeamSnapshot {
            team: 1,
            name: Some("t".to_owned()),
            lead: "lead".to_owned(),
            last_seq: 0,
            receive_external: false,
            members: vec![
                team::TeamMemberView {
                    session: "lead".to_owned(),
                    name: "Lead".to_owned(),
                    lead: true,
                    status: "idle".to_owned(),
                    run: None,
                    context_used: None,
                    context_window: None,
                    context_effective: None,
                },
                team::TeamMemberView {
                    session: "w1".to_owned(),
                    name: "worker-1".to_owned(),
                    lead: false,
                    status: "running".to_owned(),
                    run: None,
                    context_used: None,
                    context_window: None,
                    context_effective: None,
                },
            ],
            wait_for: Vec::new(),
            main: Vec::new(),
            activity: Vec::new(),
            changes: Vec::new(),
            external_leads: Vec::new(),
        });
        app.set_member_peek_data(
            "w1",
            None,
            Some(GitDiffView {
                git: true,
                base: Some("dc737b5".to_owned()),
                truncated: false,
                files: vec![
                    make_file("src/m1.rs"),
                    make_file("src/m2.rs"),
                    make_file("src/m3.rs"),
                ],
            }),
        );
        app.set_reduced_motion(true);
        app.handle_hit_action("team:peek", "w1", &mut Vec::new());
        app.set_reduced_motion(false);

        let frame1 = app.render_frame(1280.0, 620.0, 1.0);
        assert!(app.right_stage_metrics.max_scroll_y > 0.0);

        let Some(line_hit) = frame1
            .scene
            .hit_regions
            .iter()
            .find(|h| h.action == "diff:mention_line" && h.payload == "src/m1.rs:1")
        else {
            panic!("member peek line hit");
        };
        let _ = app.dispatch_ui_event(UiEvent::Wheel {
            x: line_hit.rect.x + 8.0,
            y: line_hit.rect.y + 8.0,
            delta_x: 120.0,
            delta_y: 0.0,
            delta_mode: 0,
        });
        assert!(app.diff_scroll_x.get("src/m1.rs").copied().unwrap_or(0.0) > 0.0);

        let _ = app.dispatch_ui_event(UiEvent::Wheel {
            x: 1120.0,
            y: 300.0,
            delta_x: 0.0,
            delta_y: 5000.0,
            delta_mode: 0,
        });
        let frame2 = app.render_frame(1280.0, 620.0, 1.0);
        assert!(app.diff_scroll_y > 0.0);
        let Some(last_footer) = frame2
            .scene
            .hit_regions
            .iter()
            .find(|h| h.action == "diff:expand" && h.payload == "src/m3.rs")
        else {
            panic!("member third file should render a +N lines footer");
        };
        assert!(last_footer.rect.bottom() <= 620.0);

        app.now_ms = 1000;
        app.apply_dialog = Some(crate::inspector::ApplyPreflightDialog {
            target: crate::inspector::ApplyTargetKind::Worktree {
                session_uid: "s1".to_owned(),
            },
            target_label: "main".to_owned(),
            result: ApplyPatchResult {
                applied: false,
                dry_run: true,
                files: vec!["src/a.rs".to_owned()],
                conflicts: Vec::new(),
                message: String::new(),
            },
            applying: false,
            opened_at_ms: 1000,
        });
        assert_eq!(app.compute_next_timer_ms(), Some(500));
        app.now_ms = 1500;
        assert_eq!(app.compute_next_timer_ms(), None);
    }

    #[cfg(feature = "visual-fixture")]
    #[test]
    fn bottom_approval_split_menu_flips_upward_and_wins_the_hit_test() {
        let mut app = VfWebApp::new(ThemeMode::Dark, false);
        app.load_demo_state("approval-split-menu-bottom");
        let _ = app.render_frame(1440.0, 900.0, 1.0);
        let total_h = app.last_transcript_metrics.first().map_or(0.0, |m| m.height);
        let max_scroll = (total_h - app.last_transcript_viewport_h).max(0.0);
        app.transcript_scroll.scroll_y = max_scroll;
        let frame = app.render_frame(1440.0, 900.0, 1.0);
        let Some(allow_session) = frame
            .scene
            .hit_regions
            .iter()
            .find(|r| r.action == "approval:allow_session")
        else {
            panic!("approval:allow_session hit region must exist");
        };
        let Some(allow_once) = frame
            .scene
            .hit_regions
            .iter()
            .find(|r| r.action == "approval:allow_once")
        else {
            panic!("approval:allow_once hit region must exist");
        };
        let Some(deck_bg) = frame
            .scene
            .hit_regions
            .iter()
            .find(|r| r.action == "deck:bg")
        else {
            panic!("deck:bg hit region must exist");
        };
        assert!(
            allow_session.rect.y + allow_session.rect.h <= allow_once.rect.y,
            "split menu ({}) must flip upward above the Allow once button ({})",
            allow_session.rect.y + allow_session.rect.h,
            allow_once.rect.y
        );
        assert!(
            allow_session.rect.y + allow_session.rect.h <= deck_bg.rect.y,
            "split menu must sit above the deck when at the bottom of a long stream"
        );
        let cx = allow_session.rect.x + allow_session.rect.w * 0.5;
        let cy = allow_session.rect.y + allow_session.rect.h * 0.5;
        let Some(hit) = vf_gpui::input::hit_test(&frame.scene.hit_regions, cx, cy) else {
            panic!("hit_test must find a region");
        };
        assert_eq!(hit.action, "approval:allow_session");
        crate::ui::assert_overlay_wins_hit_and_restores_layer(&frame.scene, "approval:split_menu_bg", &["approval:allow_session"], None);
    }

    #[test]
    fn selecting_a_skill_keeps_the_draft_and_uses_the_team_draft() {
        let mut app = VfWebApp::new(ThemeMode::Dark, false);
        app.state.session = Some(vf_harness_proto::tree::SessionMeta {
            uid: "s-1".to_owned(),
            workspace_root: "/tmp/ws".to_owned(),
            title: "Test".to_owned(),
            active_branch: "main".to_owned(),
            created_ms: 0,
            archived: false,
        });
        app.composer.set_draft_text("s-1", "main", "check tests".to_owned());
        let mut intents = Vec::new();
        assert!(app.handle_hit_action("mention:select_skill", "/review ", &mut intents));
        assert_eq!(app.composer.draft_for("s-1", "main").text, "/review check tests");

        // Slash-prefixed draft is replaced rather than doubled.
        app.composer.set_draft_text("s-1", "main", "/rev".to_owned());
        assert!(app.handle_hit_action("mention:select_skill", "/review ", &mut intents));
        assert_eq!(app.composer.draft_for("s-1", "main").text, "/review ");

        // Team Deck routes both mention:select_skill and composer:insert_mention to team draft key.
        app.load_team_snapshot(team::TeamSnapshot {
            team: 1,
            name: Some("t".to_owned()),
            lead: "s-1".to_owned(),
            last_seq: 0,
            receive_external: false,
            members: Vec::new(),
            wait_for: Vec::new(),
            main: Vec::new(),
            activity: Vec::new(),
            changes: Vec::new(),
            external_leads: Vec::new(),
        });
        let Some(tkey) = app.active_team_draft_key() else {
            panic!("active_team_draft_key must exist when team is active");
        };
        app.composer.set_draft_text(&tkey, "main", "hello team".to_owned());
        assert!(app.handle_hit_action("mention:select_skill", "/deploy ", &mut intents));
        assert_eq!(app.composer.draft_for(&tkey, "main").text, "/deploy hello team");
        assert!(app.handle_hit_action("composer:insert_mention", "@alice", &mut intents));
        assert_eq!(app.composer.draft_for(&tkey, "main").text, "/deploy hello team @alice ");
    }

    #[cfg(feature = "visual-fixture")]
    #[test]
    fn approval_and_mention_scenes_keep_chrome_copy_to_the_whitelist() {
        let fixture_data = [
            "vesperforge",
            "main",
            "Scoped approval check",
            "Mentions and rules",
            "Symbol convergence",
            "Run the web crate unit tests.",
            "Audit the stream layout and scroll metrics.",
            "Review the web mentions and approval UI.",
            "Verified that the stream axis reserves 28px above the Command Deck.",
            "When an approval card sits at the bottom of the scroll viewport, the split dropdown flips",
            "upward above the button so the Deck never covers it.",
            "Next I will run the web crate unit test suite to verify the hit-test order on the Overlay",
            "layer.",
            "Ready to run the test command.",
            "Thought 3.0s",
            "Checked the layout and rule markers.",
            "Qwen3.8-27B",
            "High",
            "Glass alignment check",
            "Release 0.9 checklist",
            "fetch retry backoff",
            "Image tiling bench",
            "Explain scheduler admission",
            "Mobile table selection",
            "Port CLI flags to derive",
            "Profile cold start",
            "northstar",
            "index export bench",
            "Lead",
            "worker-1",
            "worker-2",
            "@diff",
            "app.rs",
            "web/crates/vf-web/src/app.rs",
            "driver.rs",
            "stream.rs",
            "vf-harness/",
            "/audit",
            "/clear",
            "/fork",
            "/handoff",
            "/model",
            "/new",
            "/recovery",
            "/rewind",
            "/safe",
            "/tree",
        ];
        let allowed = [
            "New session",
            "Search",
            "Filter",
            "bash wants to run",
            "workspace write, network off",
            "Allow once",
            "Allow in this session",
            "Deny",
            "Ask",
            "Full access",
            "Sandbox",
            "Workspace write",
            "External",
            "Direct the team",
            "@Lead",
            "Ask, or type / for commands",
            "Details",
            "Files",
            "Members",
            "Commands",
            "Sessions",
            "Branches",
            "Active",
            "Ready",
            "Send",
            "New",
            "Focus the branch tree panel",
            "Fork a new branch at the active head",
            "Toggle Safe mode",
            "Open the zero-Wasm recovery page",
            "Clear the current composer draft",
            "Start a new session",
            "Choose model and reasoning effort",
            "Rewind to before the last turn",
            "Compact context into a handoff checkpoint",
            "Run security audit",
        ];
        for scene_name in [
            "approval-plain",
            "approval-split",
            "approval-split-menu",
            "approval-split-menu-bottom",
            "perm-menu-rules",
            "at-empty-query",
            "at-team-members",
            "slash-with-skills",
            "cmdk-prefix-slash",
            "cmdk-prefix-at",
        ] {
            let mut app = VfWebApp::new(ThemeMode::Dark, false);
            app.load_demo_state(scene_name);
            let frame = app.render_frame(1440.0, 900.0, 1.0);
            crate::ui::assert_chrome_copy_whitelist(&frame.scene, None, &fixture_data, &allowed);
        }
    }
}
