use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use vf_gpui::anchor::DomAnchor;
use vf_gpui::boundary::PluginHealthState;
use vf_gpui::input::{
    CursorKind, HostAction, KeyChord, KeyContext, KeyRouteResult, KeyRouter, ReservedAction,
    hit_test,
};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, SceneBuilder, SceneFrame};
use vf_gpui::text::{CachedTextMeasurer, TextMeasurer, TypeStep, truncate_middle, type_metrics};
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
use vf_harness_proto::view::{Tone, ViewAction, ViewNode, ViewSlot, ViewSpec};

use crate::composer::{
    AttachmentUploadState, BUILTIN_SLASH_COMMANDS, ComposerKeyOutcome, ComposerState,
    DraftAttachment, ProjectSlashCommand, render_composer,
};
use crate::dialogs::{
    ElevationRequest, QueuedSecurityDialog, SecurityDialogQueue, TrustApplyState,
    handle_dialog_key, render_security_dialog, trigger_approve_action, trigger_safe_action,
};
use crate::ring0::{render_health_popover, render_reload_strip, render_ring0_bar};
use crate::rollback::{
    DiffLoad, DiffTab, RollbackDialog, RollbackFocus, RollbackKeyOutcome, RollbackPhase,
    RollbackRequest, render_rollback,
};
use crate::slot_panels::{
    self, PanelMenu, PanelTab, SlotPanelsState, StripInfo, TabFit, panel_tabs,
    render_fallback_strip, render_panel_header, render_panel_menu,
};
use crate::stage_layout::{
    CHAT_TAB, DeferredLayoutOp, GalleryFocus, GalleryState, HostSlot, PreviewState,
    ResolvedTemplate, STAGE_TRANSITION_MS, StageDivider, StageFallback, StageSolve, StripFocus,
    can_preview, drag_divider, find_template, gallery_templates, render_fold_tabs, render_gallery,
    render_layout_chip, render_preview_strip, resolve_effective, solve_stage, stage_panes,
};
use crate::state::{
    AttachmentBlobRef, ClientIntent, ClientState, PathSnapshot, SandboxDecisionState,
    SandboxUiDetails, SessionSnapshot, ToastMessage, abbreviate_home, grant_allows_elevation,
};
use crate::transcript::{
    CardFocusItem, external_approval_height, render_external_approval, render_inspector_card,
    render_transcript,
};
use crate::tree_nav::{TreeNavState, render_tree_nav};
use crate::view_renderer::{
    ViewButtonAction, ViewRenderEnv, merge_local_defaults, render_view_spec,
};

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
    },
    PointerUp {
        x: f32,
        y: f32,
    },
    Wheel {
        x: f32,
        y: f32,
        delta_y: f32,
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
}

/// Theme styling synced to the native DOM `<textarea>` overlay.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ComposerDomTheme {
    pub background: String,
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
    /// Reads the shell runs without a user event: compare snapshots and rollback compares.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub intents: Vec<ClientIntent>,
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
}

/// Read only state of `Host(CompareTranscript)` (section 14.6).
#[derive(Clone, Debug, Default)]
pub struct CompareView {
    pub branch_id: Option<String>,
    pub state: Option<ClientState>,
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

/// Top-level Phase 0 browser client application coordinating GPUI and domain state.
pub struct VfWebApp {
    pub theme: ThemeTokenStore,
    pub mode: ThemeMode,
    pub state: ClientState,
    address_loading: bool,
    pub composer: ComposerState,
    pub transcript_scroll: VirtualListState,
    pub tree_nav: TreeNavState,
    pub key_router: KeyRouter,
    pub measurer: CachedTextMeasurer,
    pub panels: ShellPanels,
    pub health_popover_open: bool,
    pub approval_dialog_open: bool,
    pub dialogs: SecurityDialogQueue,
    pub focused_node_id: Option<i64>,
    pub card_focus_item: Option<CardFocusItem>,
    pub focused_card_at_ms: Option<(i64, u64)>,
    focused_approval: Option<ApprovalId>,
    pub now_ms: u64,
    pub reduced_motion: bool,
    pub popover_scroll_y: f32,
    pub popover_max_scroll_y: f32,
    pub capsule_hovered: bool,
    pub capsule_pulse_until_ms: Option<u64>,
    pub last_capsule_severity: Option<PluginHealthState>,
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
    pub rollback_queued: Option<(FileRollbackPlan, RollbackRequest, Option<i64>)>,
    pub undo_toast: Option<UndoToast>,
    /// Session, branch and record of a rollback whose settlement still owes a receipt toast. It
    /// outlives the toast that announced it and clears when the view moves elsewhere.
    pending_rollback_toast: Option<(String, String, i64)>,
    pub local_clock_ms: u64,
    pub layout_chip_hovered: bool,
    reset_op: Option<(String, StageLayoutRef)>,
    layout_signature: Option<String>,
    host_rects: BTreeMap<HostSlot, Rect>,
    transition: Option<(u64, BTreeMap<HostSlot, Rect>)>,
    composer_clip: Option<Rect>,
    frame_template: (ResolvedTemplate, Option<StageFallback>),
    frame_tree_in_stage: bool,
    frame_intents: Vec<ClientIntent>,
    frame_panel_menus: Vec<(String, PanelMenu, Rect, Vec<PanelTab>, TabFit)>,
    last_stage_solve: Option<StageSolve>,
    needs_rerender: bool,
    last_frame: Option<SceneFrame>,
    last_actions: Vec<ViewButtonAction>,
    last_viewport: (f32, f32, f32),
    current_cursor: CursorKind,
    last_transcript_metrics: Vec<VirtualItemMetrics>,
    last_transcript_viewport_h: f32,
}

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
            address_loading: false,
            composer: ComposerState::new(),
            transcript_scroll: VirtualListState::new(),
            tree_nav: TreeNavState::default(),
            key_router: KeyRouter::new(),
            measurer: CachedTextMeasurer::new(),
            panels: ShellPanels::default(),
            health_popover_open: false,
            approval_dialog_open: false,
            dialogs: SecurityDialogQueue::new(),
            focused_node_id: None,
            card_focus_item: None,
            focused_card_at_ms: None,
            focused_approval: None,
            now_ms: 0,
            reduced_motion: false,
            popover_scroll_y: 0.0,
            popover_max_scroll_y: 0.0,
            capsule_hovered: false,
            capsule_pulse_until_ms: None,
            last_capsule_severity: None,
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
            layout_chip_hovered: false,
            reset_op: None,
            layout_signature: None,
            host_rects: BTreeMap::new(),
            transition: None,
            composer_clip: None,
            frame_template: (ResolvedTemplate::builtin(BuiltinStageLayout::Default), None),
            frame_tree_in_stage: false,
            frame_intents: Vec::new(),
            frame_panel_menus: Vec::new(),
            last_stage_solve: None,
            needs_rerender: false,
            last_frame: None,
            last_actions: Vec::new(),
            last_viewport: (1280.0, 800.0, 1.0),
            current_cursor: CursorKind::Default,
            last_transcript_metrics: Vec::new(),
            last_transcript_viewport_h: 400.0,
        }
    }

    pub fn set_now_ms(&mut self, now_ms: u64) {
        self.now_ms = now_ms;
    }

    pub fn set_reduced_motion(&mut self, reduced: bool) {
        self.reduced_motion = reduced;
    }

    pub fn focus_node(&mut self, node_id: Option<i64>) {
        self.set_focused_node(node_id);
    }

    pub fn load_snapshot(&mut self, snap: SessionSnapshot) {
        self.address_loading = false;
        let before = self.snapshot_marks();
        let previous_approval = self.state.external_approval().map(|(call_id, _)| call_id);
        if !snap.models.is_empty() {
            self.composer.available_models = snap.models.clone();
            if let Some(first) = snap.models.first() {
                self.composer.selected_model = first.clone();
            }
        }
        self.state.load_snapshot(snap);
        self.composer.slash_completed();
        self.sync_project_declarations();
        self.tree_nav.selected_node_id = self.state.active_branch().and_then(|b| b.head_node_id);
        self.dialogs = SecurityDialogQueue::new();
        self.state
            .prompted_trust_keys
            .retain(|key| self.state.trusted_hashes.contains(key));
        self.last_capsule_severity = self.state.boundary.highest_state();
        self.capsule_pulse_until_ms = None;
        self.enqueue_pending_trust_if_idle();
        self.settle_phase_two_after_load(before, previous_approval);
    }

    pub fn load_path_snapshot(&mut self, snap: PathSnapshot) {
        self.address_loading = false;
        let before = self.snapshot_marks();
        let previous_approval = self.state.external_approval().map(|(call_id, _)| call_id);
        self.state.load_path_snapshot(snap);
        self.composer.slash_completed();
        self.sync_project_declarations();
        self.tree_nav.selected_node_id = self.state.active_branch().and_then(|b| b.head_node_id);
        self.dialogs = SecurityDialogQueue::new();
        self.state
            .prompted_trust_keys
            .retain(|key| self.state.trusted_hashes.contains(key));
        self.last_capsule_severity = self.state.boundary.highest_state();
        self.capsule_pulse_until_ms = None;
        self.enqueue_pending_trust_if_idle();
        self.settle_phase_two_after_load(before, previous_approval);
    }

    /// Session, branch and saved layout before a snapshot replaces them.
    fn snapshot_marks(&self) -> (Option<String>, Option<String>, StageLayoutRef) {
        (
            self.state.session.as_ref().map(|s| s.uid.clone()),
            self.state.active_branch_id().map(ToOwned::to_owned),
            self.state.stage_layout_saved.clone(),
        )
    }

    /// Drops the phase 2 state a new snapshot makes stale. Rollback reviews, preflights, the
    /// gallery and a pending reset belong to the path they were opened on. A session switch or
    /// Safe mode also ends the preview and the window fallback (section 14.4).
    fn settle_phase_two_after_load(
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
        } else {
            self.reconcile_external_approval(previous_approval);
        }
        if session_changed || self.state.safe_mode {
            self.preview = None;
            self.stage_failed = None;
            self.stage_tab = CHAT_TAB.to_owned();
        }
        if session_changed {
            self.compare = CompareView::default();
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
        self.state.apply_server_event(env);
        self.reconcile_external_approval(previous_approval);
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
        self.state.handle_action_response(resp);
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
    ) {
        if ok {
            self.composer.finish_pending_send(op_id);
            return;
        }
        let restored = self.composer.fail_pending_send(op_id, retry_same_op);
        let err_text = message
            .map(str::trim)
            .filter(|m| !m.is_empty())
            .unwrap_or("Request failed")
            .to_owned();
        let err_text = if restored {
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

    fn sync_health_cues(&mut self) {
        let new_sev = self.state.boundary.highest_state();
        if let Some(sev) = new_sev
            && self.last_capsule_severity.is_none_or(|prev| sev > prev)
            && sev > PluginHealthState::Healthy
        {
            if !self.reduced_motion {
                self.capsule_pulse_until_ms = Some(self.now_ms.saturating_add(400));
            }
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
        self.last_capsule_severity = new_sev;
    }

    pub fn set_theme_mode(&mut self, mode: ThemeMode) {
        self.mode = mode;
        self.theme.replay_overrides_for_mode(mode);
    }

    pub fn begin_address_load(&mut self) {
        self.address_loading = true;
        self.set_focused_node(None);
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
        let vw = viewport_w.max(320.0);
        let vh = viewport_h.max(240.0);
        let height_changed = self.last_viewport.1 != vh;
        self.last_viewport = (vw, vh, dpr);
        if height_changed
            && self
                .state
                .plugin_registrations
                .values()
                .any(|reg| reg.declarations.theme.is_some())
        {
            self.sync_project_theme();
        }
        self.state.boundary.begin_pass();
        self.needs_rerender = false;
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
        self.frame_template = self.effective_template();
        self.frame_tree_in_stage = stage_panes(&self.frame_template.0)
            .0
            .iter()
            .any(|p| p.name == "tree");

        let geom = self.theme.geometry().clone();
        let u = geom.space_unit;
        let bar_h = geom.ring0_bar_height;
        let status_h = 24.0;
        let bottom_h = if self.panels.panel_bottom {
            geom.panel_bottom_height
                .clamp(120.0, (0.6 * (vh - bar_h)).max(120.0))
        } else {
            0.0
        };

        if let Some((_, _, shown_at)) = self.state.reload_success
            && self.now_ms.saturating_sub(shown_at) >= 3000
        {
            self.state.reload_success = None;
        }
        if let Some(until) = self.capsule_pulse_until_ms
            && self.now_ms >= until
        {
            self.capsule_pulse_until_ms = None;
        }

        let right_has_tabs = !panel_tabs(
            "sidebar.right",
            &self.state,
            &self.panel_host_tabs("sidebar.right"),
            &self.panels_state.hidden,
        )
        .is_empty()
            || self.panels_state.opened_empty.contains("sidebar.right");
        let left_docked = self.panels.sidebar_left && vw >= 860.0;
        let right_docked = self.panels.sidebar_right && right_has_tabs && vw >= 1180.0;
        let rollback_open = self.rollback.is_some();
        let security_dialog_open =
            self.dialogs.is_open() || self.approval_dialog_open || rollback_open;
        let popover_open = self.health_popover_open && !security_dialog_open;
        let popover_inert = !security_dialog_open
            && (popover_open
                || self.gallery.is_some()
                || (!left_docked && self.panels.drawer_left_open)
                || (!right_docked && self.panels.drawer_right_open));
        let overlay_obscuring = security_dialog_open || popover_inert;
        let left_w = if left_docked {
            geom.sidebar_left_width
        } else {
            0.0
        };
        let right_w = if right_docked {
            geom.sidebar_right_width
        } else {
            0.0
        };

        let body_y = bar_h;
        let body_h = (vh - bar_h - status_h - bottom_h).max(120.0);
        let stage_x = left_w;
        let stage_w = (vw - left_w - right_w).max(240.0);

        let mut scene = SceneBuilder::new(vw, vh, dpr);
        scene.set_cursor(self.current_cursor);
        let mut actions = Vec::new();
        self.frame_panel_menus.clear();

        scene.fill_rect(
            Rect::new(0.0, 0.0, vw, vh),
            self.theme.color(self.mode, "background"),
            0.0,
        );

        if left_docked {
            self.render_panel_slot(
                "sidebar.left",
                Rect::new(0.0, body_y, left_w, body_h),
                false,
                security_dialog_open,
                popover_inert,
                &mut actions,
                &mut scene,
            );
        }

        let stage_rect = Rect::new(stage_x, body_y, stage_w, body_h);
        self.render_stage_main(
            stage_rect,
            security_dialog_open,
            popover_inert,
            &mut actions,
            &mut scene,
        );

        if right_docked {
            let right_rect = Rect::new(stage_x + stage_w, body_y, right_w, body_h);
            self.render_panel_slot(
                "sidebar.right",
                right_rect,
                false,
                security_dialog_open,
                popover_inert,
                &mut actions,
                &mut scene,
            );
        }

        if bottom_h > 0.0 {
            let panel_rect = Rect::new(0.0, body_y + body_h, vw, bottom_h);
            self.render_panel_slot(
                "panel.bottom",
                panel_rect,
                false,
                security_dialog_open,
                popover_inert,
                &mut actions,
                &mut scene,
            );
        }

        self.render_status_bar(
            Rect::new(0.0, vh - status_h, vw, status_h),
            security_dialog_open,
            popover_inert,
            &mut actions,
            &mut scene,
        );

        if !left_docked && self.panels.drawer_left_open {
            scene.fill_rect(
                Rect::new(0.0, bar_h, vw, vh - bar_h),
                self.theme.color(self.mode, "overlay"),
                0.0,
            );
            self.render_panel_slot(
                "sidebar.left",
                Rect::new(
                    0.0,
                    bar_h,
                    geom.sidebar_left_width.min(vw - 48.0),
                    vh - bar_h,
                ),
                true,
                security_dialog_open,
                popover_inert,
                &mut actions,
                &mut scene,
            );
        } else if !right_docked && self.panels.drawer_right_open {
            let dw = geom.sidebar_right_width.min(vw - 48.0);
            scene.fill_rect(
                Rect::new(0.0, bar_h, vw, vh - bar_h),
                self.theme.color(self.mode, "overlay"),
                0.0,
            );
            self.render_panel_slot(
                "sidebar.right",
                Rect::new(vw - dw, bar_h, dw, vh - bar_h),
                true,
                security_dialog_open,
                popover_inert,
                &mut actions,
                &mut scene,
            );
        }

        for (slot, menu, header, tabs, fit) in std::mem::take(&mut self.frame_panel_menus) {
            render_panel_menu(
                &slot,
                menu,
                header,
                &tabs,
                &fit,
                &mut self.panels_state,
                &self.theme,
                self.mode,
                &mut scene,
            );
        }

        if let Some(toast) = &self.state.toast {
            let xs = type_metrics(geom.text_base, TypeStep::Xs);
            let tw =
                (self.measurer.measure_width(&toast.text, xs.size, false) + 6.0 * u).min(vw - 32.0);
            let trect = Rect::new(
                stage_x + ((stage_w - tw) * 0.5).max(8.0),
                vh - status_h - 34.0,
                tw,
                24.0,
            );
            scene.fill_rect(trect, self.theme.color(self.mode, "popover"), 12.0);
            scene.stroke_rect(
                trect,
                self.theme.tone_color(self.mode, Some(toast.tone)),
                1.0,
                12.0,
                false,
            );
            scene.text(
                trect.x + 3.0 * u,
                trect.y + 4.0,
                toast.text.clone(),
                self.theme.color(self.mode, "popover-foreground"),
                xs.size,
                xs.line_height,
                false,
                FontWeight::Medium,
                false,
                Some((tw - 6.0 * u).max(0.0)),
            );
        }
        if let Some(toast) = &self.undo_toast {
            let sm = type_metrics(geom.text_base, TypeStep::Sm);
            let text_w = self.measurer.measure_width(&toast.text, sm.size, false);
            let act_w = self
                .measurer
                .measure_width(&toast.action_label, sm.size, false)
                + 4.0 * u;
            let tw = (text_w + act_w + 8.0 * u).min(vw - 32.0);
            let y = vh
                - status_h
                - if self.state.toast.is_some() {
                    66.0
                } else {
                    38.0
                };
            let trect = Rect::new(stage_x + ((stage_w - tw) * 0.5).max(8.0), y, tw, 28.0);
            scene.fill_rect(trect, self.theme.color(self.mode, "popover"), 14.0);
            scene.stroke_rect(
                trect,
                self.theme.tone_color(self.mode, Some(toast.tone)),
                1.0,
                14.0,
                false,
            );
            crate::ui::label(
                &mut scene,
                trect.x + 3.0 * u,
                trect.y + 5.0,
                toast.text.clone(),
                self.theme.color(self.mode, "popover-foreground"),
                sm,
                FontWeight::Regular,
                (tw - act_w - 6.0 * u).max(0.0),
            );
            let act = Rect::new(
                trect.x + trect.w - act_w - 2.0 * u,
                trect.y + 2.0,
                act_w,
                24.0,
            );
            crate::ui::label(
                &mut scene,
                act.x + 2.0 * u,
                act.y + 3.0,
                toast.action_label.clone(),
                self.theme.color(self.mode, "primary"),
                sm,
                FontWeight::Medium,
                act_w,
            );
            crate::ui::hit(&mut scene, act, "toast:action", "");
        }

        let pulse_alpha = self
            .capsule_pulse_until_ms
            .filter(|&until| self.now_ms < until && !self.reduced_motion)
            .map_or(0.0, |until| {
                let elapsed = 400_u64.saturating_sub(until.saturating_sub(self.now_ms)) as f32;
                if elapsed <= 200.0 {
                    elapsed / 200.0
                } else {
                    (400.0 - elapsed) / 200.0
                }
            });

        let ring0_tm = type_metrics(13.0, TypeStep::Ring0);
        let rec_w = self
            .measurer
            .measure_width("Recovery", ring0_tm.size, false)
            + 3.0 * u;
        let safe_lbl = if self.state.safe_mode {
            "SAFE MODE [on]"
        } else {
            "Safe mode [off]"
        };
        let safe_w = self.measurer.measure_width(safe_lbl, ring0_tm.size, false) + 3.0 * u;
        let capsule_right_x = vw - 2.0 * u - rec_w - 2.0 * u - safe_w - 3.0 * u;

        if let Some(gallery) = self.gallery.as_mut()
            && !security_dialog_open
        {
            let templates = gallery_templates(&self.state);
            render_gallery(
                gallery,
                &templates,
                &self.state.stage_layout_saved,
                vw,
                vh,
                &self.theme,
                self.mode,
                &self.measurer,
                &mut scene,
            );
        }

        if popover_open && !self.state.safe_mode {
            render_health_popover(
                &self.state,
                capsule_right_x,
                &mut self.popover_scroll_y,
                &mut self.popover_max_scroll_y,
                vw,
                vh,
                &self.theme,
                self.mode,
                &self.measurer,
                &mut scene,
            );
        }

        if let Some(dialog) = self.rollback.as_mut() {
            let total = 1 + self.dialogs.total_count();
            render_rollback(
                dialog,
                total,
                vw,
                vh,
                self.now_ms,
                self.reduced_motion,
                &self.theme,
                self.mode,
                &self.measurer,
                &mut scene,
            );
        } else if self.dialogs.is_open() {
            render_security_dialog(
                &mut self.dialogs,
                vw,
                vh,
                self.now_ms,
                self.reduced_motion,
                &self.theme,
                self.mode,
                &self.measurer,
                &mut scene,
            );
        }

        let _ = render_ring0_bar(
            &self.state,
            self.capsule_hovered,
            pulse_alpha,
            vw,
            &self.theme,
            &self.measurer,
            &mut scene,
        );

        self.state.boundary.end_pass(self.local_clock_ms);
        self.sync_health_cues();
        self.sync_rollback_diffs();

        let frame = scene.finish();
        self.last_frame = Some(frame.clone());
        self.last_actions = actions;

        let session_uid = self.state.session.as_ref().map_or("", |s| s.uid.as_str());
        let branch_id = self.state.active_branch_id().unwrap_or("main");
        let draft = self.composer.draft_for(session_uid, branch_id);
        let base_tm = type_metrics(geom.text_base, TypeStep::Base);
        let title = self
            .state
            .session
            .as_ref()
            .map_or_else(|| "VF Harness".to_owned(), |s| s.title.clone());
        let next_timer_ms = self.compute_next_timer_ms();
        let composer_clip = self.composer_clip;

        RenderedAppFrame {
            scene: frame,
            composer_text: draft.text,
            composer_placeholder: if self.state.resume_turn_key(branch_id).is_some() {
                "Paused. Add a message to resume.".to_owned()
            } else {
                "Ask, or type / for commands".to_owned()
            },
            composer_disabled: overlay_obscuring || self.state.session.is_none(),
            composer_theme: ComposerDomTheme {
                background: self.theme.color(self.mode, "background").to_hex(),
                foreground: self.theme.color(self.mode, "foreground").to_hex(),
                muted_foreground: self.theme.color(self.mode, "muted-foreground").to_hex(),
                font_sans: geom.font_sans,
                font_size_px: base_tm.size,
                line_height_px: base_tm.line_height,
            },
            safe_mode: self.state.safe_mode,
            title,
            security_dialog_open,
            reduced_motion: self.reduced_motion,
            next_timer_ms,
            live_announcement: self.live_announcement.take(),
            composer_clip,
            intents: std::mem::take(&mut self.frame_intents),
        }
    }

    fn compute_next_timer_ms(&self) -> Option<u64> {
        let mut next = self.dialogs.next_timer_ms(self.now_ms, self.reduced_motion);
        let mut at = |d: u64| {
            next = Some(next.map_or(d, |c: u64| c.min(d)));
        };
        if let Some((_, _, shown_at)) = self.state.reload_success {
            let exp = shown_at.saturating_add(3000);
            if self.now_ms < exp {
                at(exp.saturating_sub(self.now_ms));
            }
        }
        if let Some(until) = self.capsule_pulse_until_ms
            && self.now_ms < until
            && !self.reduced_motion
        {
            at(until.saturating_sub(self.now_ms).min(50));
        }
        if self.transition.is_some() || self.needs_rerender {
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

        match event {
            UiEvent::PointerMove { x, y } => {
                let hit = self
                    .last_frame
                    .as_ref()
                    .and_then(|frame| hit_test(&frame.hit_regions, x, y));
                let cursor = hit.map_or(CursorKind::Default, |r| r.cursor);
                self.capsule_hovered = hit.is_some_and(|r| r.id == "ring0:health_capsule");
                self.layout_chip_hovered = hit.is_some_and(|r| r.action == "layout:open_gallery");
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
            UiEvent::PointerDown { x, y } => {
                let hit = self
                    .last_frame
                    .as_ref()
                    .and_then(|f| hit_test(&f.hit_regions, x, y))
                    .cloned();
                if let Some(region) = hit {
                    self.close_transient_menus(&region.action);
                    if self.health_popover_open
                        && !self.dialogs.is_open()
                        && !region.action.starts_with("health_pop:")
                        && !region.action.starts_with("ring0:")
                    {
                        self.health_popover_open = false;
                        self.state.popover_overflow_plugin = None;
                    } else {
                        self.handle_hit_action(&region.action, &region.payload, &mut intents);
                    }
                } else if !self.dialogs.is_open() {
                    self.close_transient_menus("");
                    self.health_popover_open = false;
                    self.state.popover_overflow_plugin = None;
                }
            }
            UiEvent::PointerUp { .. } => {
                self.drag = None;
            }
            UiEvent::Wheel { x, y, delta_y } => {
                let over = self
                    .last_frame
                    .as_ref()
                    .and_then(|f| hit_test(&f.hit_regions, x, y))
                    .map(|r| r.action.clone())
                    .unwrap_or_default();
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
                } else if self.health_popover_open {
                    self.popover_scroll_y =
                        (self.popover_scroll_y + delta_y).clamp(0.0, self.popover_max_scroll_y);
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
            }
            UiEvent::ComposerInput { text } => {
                if !session_uid.is_empty() {
                    self.composer.set_draft_text(&session_uid, &branch_id, text);
                }
            }
            UiEvent::ComposerFocus { focused } => {
                self.composer.focused = focused;
                if focused {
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
                if self.dialogs.is_open() || self.rollback.is_some() || self.approval_dialog_open {
                    return intents;
                }
                if self.state.external_approval().is_some() {
                    self.composer.slash_completed();
                }
                if key == "Escape"
                    && !self.composer.is_composing
                    && !is_composing
                    && key_code != 229
                    && let Some(intent) = self.stop_active_run(&session_uid, &branch_id)
                {
                    self.composer.slash_completed();
                    intents.push(intent);
                    return intents;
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
                        if let Some(intent) = self.submit_or_expand_slash(&session_uid, &branch_id)
                        {
                            intents.push(intent);
                        }
                    }
                    ComposerKeyOutcome::RunSlash(cmd) => {
                        self.execute_slash_command(&cmd, &session_uid, &branch_id, &mut intents);
                    }
                    ComposerKeyOutcome::InterruptOrBlur => {
                        if let Some(intent) = self.stop_active_run(&session_uid, &branch_id) {
                            intents.push(intent);
                        } else {
                            self.composer.focused = false;
                        }
                    }
                    ComposerKeyOutcome::EditLastUserMessage => {
                        if let Some(last_user) = self
                            .state
                            .active_branch_path()
                            .iter()
                            .rev()
                            .find(|n| n.kind == NodeKind::User)
                        {
                            self.composer.set_draft_text(
                                &session_uid,
                                &branch_id,
                                last_user.body.clone(),
                            );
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
                if self.health_popover_open {
                    self.health_popover_open = false;
                    self.state.popover_overflow_plugin = None;
                } else if self.tree_nav.pending_move_head_node_id.is_some() {
                    self.tree_nav.pending_move_head_node_id = None;
                } else if self.panels.drawer_left_open || self.panels.drawer_right_open {
                    self.panels.drawer_left_open = false;
                    self.panels.drawer_right_open = false;
                } else if let Some(intent) = self.stop_active_run(session_uid, branch_id) {
                    intents.push(intent);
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
                self.panels.sidebar_left = !self.panels.sidebar_left;
                true
            }
            KeyRouteResult::Host(HostAction::ToggleSidebarRight) => {
                let tabs = self.panel_tabs_for("sidebar.right");
                if tabs.is_empty() {
                    if !self.panels_state.opened_empty.remove("sidebar.right") {
                        self.panels_state
                            .opened_empty
                            .insert("sidebar.right".to_owned());
                    }
                    self.panels.sidebar_right = true;
                } else {
                    self.panels.sidebar_right = !self.panels.sidebar_right;
                }
                true
            }
            KeyRouteResult::Host(HostAction::TogglePanelBottom) => {
                self.panels.panel_bottom = !self.panels.panel_bottom;
                true
            }
            KeyRouteResult::Host(HostAction::UndoHeadMove) => {
                if let Some(intent) = self.state.undo_last_head_move() {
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
            KeyRouteResult::Host(HostAction::CommandPalette | HostAction::SessionSwitcher) => true,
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
            self.tree_nav.selected_node_id = Some(id);
        }
    }

    fn handle_hit_action(&mut self, action: &str, payload: &str, intents: &mut Vec<ClientIntent>) {
        let session_uid = self
            .state
            .session
            .as_ref()
            .map(|s| s.uid.clone())
            .unwrap_or_default();
        let branch_id = self.state.active_branch_id().unwrap_or("main").to_owned();

        if self.rollback.is_some() {
            if action.starts_with("rollback:") {
                self.handle_phase_two_hit(action, payload, intents);
                return;
            }
            if !action.starts_with("ring0:") {
                return;
            }
        }
        if self.dialogs.is_open() && !action.starts_with("dialog:") && !action.starts_with("ring0:")
        {
            return;
        }
        if self.handle_phase_two_hit(action, payload, intents) {
            return;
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
            "transcript:jump_latest" => {
                self.transcript_scroll.follow_tail = true;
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
            "transcript:toggle_reasoning" => {
                if let Some(id_str) = payload.strip_prefix("reason-")
                    && let Ok(nid) = id_str.parse::<i64>()
                {
                    let next = !self
                        .state
                        .reasoning_expand_overrides
                        .get(&nid)
                        .copied()
                        .unwrap_or(false);
                    self.state.reasoning_expand_overrides.insert(nid, next);
                }
            }
            "transcript:toggle_original" => {
                if let Ok(nid) = payload.parse::<i64>()
                    && !self.state.show_original_overrides.insert(nid)
                {
                    self.state.show_original_overrides.remove(&nid);
                }
            }
            "tree:select_node" => {
                if let Ok(nid) = payload.parse::<i64>() {
                    if self.tree_nav.pending_move_head_node_id == Some(nid) {
                        self.tree_nav.pending_move_head_node_id = None;
                        let old_tip = self.state.active_branch().and_then(|b| b.head_node_id);
                        if let Some(intent) = self.state.move_active_head(nid) {
                            intents.push(intent);
                        }
                        if let Some(tip) = old_tip {
                            let changed = self.state.files_changed_between(nid, tip);
                            if changed > 0 {
                                self.state.toast = None;
                                self.undo_toast = Some(UndoToast {
                                    text: format!(
                                        "Head moved. {changed} {} changed after this point {} still on disk.",
                                        if changed == 1 { "file" } else { "files" },
                                        if changed == 1 { "is" } else { "are" }
                                    ),
                                    action_label: "Roll back files".to_owned(),
                                    action: "rollback:open_range".to_owned(),
                                    payload: format!("{nid}:{tip}"),
                                    until_ms: self.now_ms.saturating_add(6000),
                                    tone: Tone::Default,
                                });
                            }
                        }
                    } else if self.tree_nav.selected_node_id == Some(nid)
                        && self.state.active_branch_path().iter().any(|n| n.id == nid)
                    {
                        self.tree_nav.pending_move_head_node_id = Some(nid);
                    } else {
                        self.tree_nav.selected_node_id = Some(nid);
                        self.tree_nav.pending_move_head_node_id = None;
                    }
                }
            }
            "tree:checkout" => {
                if let Some(intent) = self.state.checkout_branch(payload) {
                    intents.push(intent);
                }
            }
            "tree:checkout_by_name" => {
                let bid = self
                    .state
                    .branches
                    .values()
                    .find(|b| b.name == payload)
                    .map(|b| b.id.clone());
                if let Some(id) = bid
                    && let Some(intent) = self.state.checkout_branch(&id)
                {
                    intents.push(intent);
                }
            }
            "tree:fork" => {
                if let Ok(nid) = payload.parse::<i64>()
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
                if let Some(intent) = self.submit_or_expand_slash(&session_uid, &branch_id) {
                    intents.push(intent);
                }
            }
            "composer:stop" => {
                if let Some(intent) = self.stop_active_run(&session_uid, &branch_id) {
                    intents.push(intent);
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
            "ring0:toggle_health_popover" => {
                self.health_popover_open = !self.health_popover_open;
                if !self.health_popover_open {
                    self.state.popover_overflow_plugin = None;
                }
            }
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
                self.health_popover_open = false;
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
            _ => {}
        }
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

    fn submit_composer(&mut self, session_uid: &str, branch_id: &str) -> Option<ClientIntent> {
        let offline = matches!(
            self.state.connection,
            crate::state::ConnectionStatus::Reconnecting { .. }
                | crate::state::ConnectionStatus::LoadError { .. }
        );
        if !self.composer.can_send(session_uid, branch_id, offline) {
            return None;
        }
        let mut draft = self.composer.draft_for(session_uid, branch_id);
        let turn_key = if draft.retry_op_id.is_some() {
            draft.retry_resume_turn_key.clone()
        } else {
            self.state.resume_turn_key(branch_id).map(str::to_owned)
        };
        if turn_key.is_none()
            && draft.retry_op_id.is_none()
            && self
                .state
                .active_runs
                .get(branch_id)
                .is_some_and(|run| run.phase == RunPhase::Parked)
        {
            return None;
        }
        draft.retry_resume_turn_key.clone_from(&turn_key);
        let blobs: Vec<AttachmentBlobRef> = draft
            .attachments
            .iter()
            .filter_map(|a| match &a.state {
                AttachmentUploadState::Ready { recipe_hash } => Some(AttachmentBlobRef {
                    hash: recipe_hash.clone(),
                    mime: a.mime.clone(),
                }),
                _ => None,
            })
            .collect();
        let (head_node_id, op_id) = match draft.retry_op_id.clone() {
            Some(retry_op) => {
                let retry_head = draft.retry_head_node_id.unwrap_or_else(|| {
                    self.state
                        .branches
                        .get(branch_id)
                        .and_then(|b| b.head_node_id)
                });
                (retry_head, retry_op)
            }
            None => (
                self.state
                    .branches
                    .get(branch_id)
                    .and_then(|b| b.head_node_id),
                self.state.next_op_id(),
            ),
        };
        self.composer.begin_pending_send(
            session_uid,
            branch_id,
            head_node_id,
            op_id.clone(),
            draft.clone(),
        );
        if let Some(turn_key) = turn_key {
            return Some(ClientIntent::ResumeTurn {
                session_uid: session_uid.to_owned(),
                branch_id: branch_id.to_owned(),
                turn_key,
                text: draft.text,
                attachment_blobs: blobs,
                op_id,
            });
        }
        Some(ClientIntent::SendMessage {
            session_uid: session_uid.to_owned(),
            branch_id: branch_id.to_owned(),
            head_node_id,
            text: draft.text,
            model: self.composer.selected_model.clone(),
            attachment_blobs: blobs,
            op_id,
        })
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
            _ => {}
        }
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

    fn focus_tree(&mut self) {
        if self.frame_tree_in_stage {
            if self
                .last_stage_solve
                .as_ref()
                .is_some_and(|s| s.folded.iter().any(|(n, _)| n == "tree"))
            {
                self.stage_tab = "tree".to_owned();
            }
            return;
        }
        if self.frame_template.0.builtin_id() == Some(BuiltinStageLayout::Focused)
            || self.last_viewport.0 < 1180.0
        {
            self.panels.drawer_right_open = true;
            return;
        }
        self.panels.sidebar_right = true;
    }

    fn panel_host_tabs(&self, slot: &str) -> Vec<(&'static str, &'static str)> {
        match slot {
            "sidebar.left" => vec![("sessions", "Sessions")],
            "sidebar.right" if !self.frame_tree_in_stage => vec![("tree", "Tree")],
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

    fn plugin_doc(&self, plugin_id: &str) -> Value {
        let active_bid = self.state.active_branch_id().map(ToOwned::to_owned);
        self.state
            .plugin_docs
            .get(&("branch".to_owned(), plugin_id.to_owned(), active_bid, None))
            .cloned()
            .unwrap_or_else(|| json!({}))
    }

    /// Strip model for a failing or isolated contribution. A failure noted in the open pass counts
    /// as the strike it will become when the pass closes.
    #[allow(clippy::too_many_arguments)]
    fn strip_info(
        &self,
        slot: &str,
        tab_id: &str,
        title: &str,
        plugin_id: &str,
        content_hash: &str,
        details_open: bool,
        stage: bool,
    ) -> Option<StripInfo> {
        StripInfo::from_state(
            &self.state,
            slot,
            tab_id,
            title,
            plugin_id,
            content_hash,
            details_open,
            stage,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn render_panel_slot(
        &mut self,
        slot: &str,
        bounds: Rect,
        drawer: bool,
        security_dialog_open: bool,
        popover_inert: bool,
        actions: &mut Vec<ViewButtonAction>,
        scene: &mut SceneBuilder,
    ) {
        let geom = self.theme.geometry().clone();
        let u = geom.space_unit;
        let sm = type_metrics(geom.text_base, TypeStep::Sm);
        let tabs = self.panel_tabs_for(slot);
        scene.fill_rect(bounds, self.theme.color(self.mode, "sidebar"), 0.0);
        if slot == "panel.bottom" {
            scene.line(
                bounds.x,
                bounds.y,
                bounds.x + bounds.w,
                bounds.y,
                self.theme.color(self.mode, "sidebar-border"),
                1.0,
            );
        } else {
            let edge = if slot == "sidebar.left" {
                bounds.x + bounds.w - 1.0
            } else {
                bounds.x
            };
            scene.line(
                edge,
                bounds.y,
                edge,
                bounds.y + bounds.h,
                self.theme.color(self.mode, "sidebar-border"),
                1.0,
            );
        }
        let header = Rect::new(bounds.x, bounds.y, bounds.w, slot_panels::HEADER_H);
        let fit = render_panel_header(
            slot,
            header,
            &tabs,
            &self.panels_state,
            drawer,
            &self.theme,
            self.mode,
            &self.measurer,
            scene,
        );
        let content = Rect::new(
            bounds.x,
            bounds.y + slot_panels::HEADER_H,
            bounds.w,
            (bounds.h - slot_panels::HEADER_H).max(0.0),
        );
        let active_id = self.panels_state.active_id(slot, &tabs);
        let active = active_id
            .as_ref()
            .and_then(|id| tabs.iter().find(|t| &t.tab_id == id))
            .cloned();
        match &active {
            None => {
                crate::ui::label(
                    scene,
                    content.x + 3.0 * u,
                    content.y + 3.0 * u,
                    "No panels here. Plugins can add panels to this slot.",
                    self.theme.color(self.mode, "muted-foreground"),
                    sm,
                    FontWeight::Regular,
                    content.w - 6.0 * u,
                );
            }
            Some(tab) if tab.host => match tab.tab_id.as_str() {
                "host:sessions" => self.render_sessions_content(content, scene),
                "host:tree" => render_tree_nav(
                    &self.state,
                    &self.tree_nav,
                    content,
                    &self.theme,
                    self.mode,
                    &self.measurer,
                    scene,
                ),
                _ => {}
            },
            Some(tab) => self.render_plugin_panel(
                slot,
                tab,
                content,
                security_dialog_open,
                popover_inert,
                actions,
                scene,
            ),
        }
        for tab in tabs
            .iter()
            .filter(|t| !t.host && Some(&t.tab_id) != active_id.as_ref())
        {
            self.keep_surfaces_mounted(slot, tab, content, security_dialog_open, scene);
        }
        if let Some((menu_slot, menu)) = self
            .panels_state
            .menu
            .as_ref()
            .map(|(s, m)| (s.clone(), *m))
            && menu_slot == slot
        {
            self.frame_panel_menus
                .push((slot.to_owned(), menu, header, tabs, fit));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_plugin_panel(
        &mut self,
        slot: &str,
        tab: &PanelTab,
        content: Rect,
        security_dialog_open: bool,
        popover_inert: bool,
        actions: &mut Vec<ViewButtonAction>,
        scene: &mut SceneBuilder,
    ) {
        let (Some(pid), Some(hash), Some(idx)) = (
            tab.plugin_id.clone(),
            tab.content_hash.clone(),
            tab.view_index,
        ) else {
            return;
        };
        let Some(reg) = self
            .state
            .plugin_views
            .get(slot)
            .and_then(|v| v.get(idx))
            .cloned()
        else {
            return;
        };
        let u = self.theme.geometry().space_unit;
        if !self.state.boundary.is_blocked(&pid, &hash) {
            self.state.note_slot_evaluated(&pid, &hash);
            let inst = format!("panel:{slot}:{}", tab.tab_id);
            let doc = self.plugin_doc(&pid);
            let local = merge_local_defaults(
                &reg.spec.local,
                self.state.local_states.get(&inst).unwrap_or(&Value::Null),
            );
            let mut env = ViewRenderEnv {
                instance_id: &inst,
                origin: reg.origin,
                doc: &doc,
                local: &local,
                theme: &self.theme,
                mode: self.mode,
                measurer: &self.measurer,
                slot_height: content.h,
                approval_open: security_dialog_open,
                popover_inert,
                action_sink: actions,
            };
            scene.push_clip(content);
            let result =
                render_view_spec(&reg.spec, content.inset(2.0 * u, 2.0 * u), &mut env, scene);
            scene.pop_clip();
            match result {
                Ok(()) => return,
                Err(diag) => self.state.record_slot_failure(&pid, &hash, diag),
            }
        }
        let details = self
            .panels_state
            .details_open
            .contains(&(slot.to_owned(), tab.tab_id.clone()));
        if let Some(info) =
            self.strip_info(slot, &tab.tab_id, &tab.title, &pid, &hash, details, false)
        {
            render_fallback_strip(
                &info,
                content,
                &self.theme,
                self.mode,
                &self.measurer,
                scene,
            );
            let sm = type_metrics(self.theme.geometry().text_base, TypeStep::Sm);
            crate::ui::label(
                scene,
                content.x + 3.0 * u,
                content.y + info.height() + 3.0 * u,
                "This panel is off until the plugin renders again.",
                self.theme.color(self.mode, "muted-foreground"),
                sm,
                FontWeight::Regular,
                content.w - 6.0 * u,
            );
        }
    }

    /// An inactive tab that holds a `surface` stays mounted so its iframe does not reload.
    fn keep_surfaces_mounted(
        &self,
        slot: &str,
        tab: &PanelTab,
        content: Rect,
        security_dialog_open: bool,
        scene: &mut SceneBuilder,
    ) {
        let Some(reg) = tab
            .view_index
            .and_then(|i| self.state.plugin_views.get(slot).and_then(|v| v.get(i)))
        else {
            return;
        };
        let inst = format!("panel:{slot}:{}", tab.tab_id);
        let mut surfaces = Vec::new();
        collect_surfaces(&reg.spec.root, &mut surfaces);
        for (sid, ep) in surfaces {
            scene.push_anchor(DomAnchor::surface(
                format!("surface:{inst}:{sid}"),
                sid,
                ep,
                Rect::new(content.x, content.y, 0.0, 0.0),
                security_dialog_open,
            ));
        }
    }

    fn render_sessions_content(&self, bounds: Rect, scene: &mut SceneBuilder) {
        let geom = self.theme.geometry();
        let u = geom.space_unit;
        let sm = type_metrics(geom.text_base, TypeStep::Sm);
        let xs = type_metrics(geom.text_base, TypeStep::Xs);
        if let Some(s) = &self.state.session {
            let row = Rect::new(
                bounds.x + 2.0 * u,
                bounds.y + 2.0 * u,
                (bounds.w - 4.0 * u).max(0.0),
                28.0,
            );
            scene.fill_rect(
                row,
                self.theme.color(self.mode, "sidebar-accent"),
                geom.radius_sm(),
            );
            scene.text(
                row.x + 2.0 * u,
                row.y + 5.0,
                truncate_middle(&s.title, 26),
                self.theme.color(self.mode, "sidebar-accent-foreground"),
                sm.size,
                sm.line_height,
                false,
                FontWeight::Medium,
                false,
                Some((row.w - 4.0 * u).max(0.0)),
            );
        }
        scene.text(
            bounds.x + 3.0 * u,
            bounds.y + 44.0,
            "Branches",
            self.theme.color(self.mode, "muted-foreground"),
            xs.size,
            xs.line_height,
            false,
            FontWeight::Medium,
            false,
            Some((bounds.w - 6.0 * u).max(0.0)),
        );
        let mut by = bounds.y + 66.0;
        let active_id = self.state.active_branch_id().unwrap_or("");
        for (bid, b) in &self.state.branches {
            if by + 24.0 > bounds.y + bounds.h {
                break;
            }
            let row = Rect::new(bounds.x + 2.0 * u, by, (bounds.w - 4.0 * u).max(0.0), 24.0);
            let is_active = bid == active_id;
            if is_active {
                scene.fill_rect(
                    row,
                    self.theme.color(self.mode, "sidebar-accent"),
                    geom.radius_sm(),
                );
            }
            scene.text(
                row.x + 2.0 * u,
                row.y + 3.0,
                format!("[b] {}", truncate_middle(&b.name, 22)),
                self.theme.color(
                    self.mode,
                    if is_active {
                        "sidebar-accent-foreground"
                    } else {
                        "sidebar-foreground"
                    },
                ),
                sm.size,
                sm.line_height,
                false,
                FontWeight::Regular,
                false,
                Some((row.w - 4.0 * u).max(0.0)),
            );
            scene.push_hit(vf_gpui::input::HitRegion {
                id: format!("sidebar:branch:{bid}"),
                rect: row,
                cursor: CursorKind::Pointer,
                action: "tree:checkout".to_owned(),
                payload: bid.clone(),
            });
            by += 26.0;
        }
    }

    fn render_stage_main(
        &mut self,
        bounds: Rect,
        security_dialog_open: bool,
        popover_inert: bool,
        actions: &mut Vec<ViewButtonAction>,
        scene: &mut SceneBuilder,
    ) {
        let geom = self.theme.geometry().clone();
        let u = geom.space_unit;
        let sm = type_metrics(geom.text_base, TypeStep::Sm);
        let topbar_h = 32.0;
        let mut y = bounds.y + topbar_h;

        if let Some(preview) = &self.preview {
            render_preview_strip(
                preview,
                Rect::new(bounds.x, y, bounds.w, 32.0),
                self.now_ms,
                self.reduced_motion,
                &self.theme,
                self.mode,
                &self.measurer,
                scene,
            );
            y += 32.0;
        }
        y += render_reload_strip(
            &self.state,
            Rect::new(bounds.x, y, bounds.w, 160.0),
            self.now_ms,
            &self.theme,
            self.mode,
            &self.measurer,
            scene,
        );
        let (mut template, fallback) = self.frame_template.clone();
        if let Some(fb) = &fallback {
            let details = self
                .panels_state
                .details_open
                .contains(&("stage.main".to_owned(), fb.plugin_id.clone()));
            let info = self
                .strip_info(
                    "stage.main",
                    &fb.plugin_id,
                    &fb.title,
                    &fb.plugin_id,
                    &fb.content_hash,
                    details,
                    true,
                )
                .unwrap_or_else(|| StripInfo {
                    slot: "stage.main".to_owned(),
                    tab_id: fb.plugin_id.clone(),
                    title: fb.title.clone(),
                    plugin_id: fb.plugin_id.clone(),
                    strikes: 1,
                    isolated: false,
                    more_instances: 0,
                    details_open: false,
                    diagnostic: Some(vf_gpui::boundary::SlotDiagnostic {
                        stage: "layout".to_owned(),
                        code: fb.code.clone(),
                        message: format!("{} cannot be shown", fb.title),
                        pointer: fb.pointer.clone(),
                    }),
                    first_ms: None,
                    last_ms: None,
                    stage: true,
                });
            render_fallback_strip(
                &info,
                Rect::new(bounds.x, y, bounds.w, info.height()),
                &self.theme,
                self.mode,
                &self.measurer,
                scene,
            );
            y += info.height();
        }
        let area = Rect::new(bounds.x, y, bounds.w, (bounds.y + bounds.h - y).max(40.0));

        let session_uid = self
            .state
            .session
            .as_ref()
            .map_or_else(String::new, |s| s.uid.clone());
        let branch_id = self.state.active_branch_id().unwrap_or("main").to_owned();
        let dock_entries = if self.state.safe_mode {
            0
        } else {
            self.state
                .plugin_views
                .get("composer.dock")
                .map_or(0, |v| v.len().min(3))
        };
        let dock_h = dock_entries as f32 * 32.0;
        let approval_h = external_approval_height(&self.state);
        let dock_total = dock_h
            + approval_h
            + if dock_h > 0.0 && approval_h > 0.0 {
                u
            } else {
                0.0
            };
        let viewport_w = self.last_viewport.0;
        let stage_tab = self.stage_tab.clone();
        let solve_with = |app: &Self, template: &ResolvedTemplate| -> StageSolve {
            let guess = solve_stage(
                template,
                area,
                viewport_w,
                120.0,
                &stage_tab,
                &app.pane_overrides,
            );
            let chat_w = guess.hosts.get(&HostSlot::Composer).map_or(area.w, |r| r.w);
            let col_w = (chat_w - 8.0 * u).clamp(240.0, 860.0);
            let comp_h = app.composer.total_height(
                &session_uid,
                &branch_id,
                area.h,
                col_w - 6.0 * u,
                &app.measurer,
                geom.text_base,
            );
            solve_stage(
                template,
                area,
                viewport_w,
                comp_h + 3.0 * u,
                &stage_tab,
                &app.pane_overrides,
            )
        };
        let mut solve = solve_with(self, &template);

        if let Some(owner) = template.owner.clone() {
            let cp = scene.checkpoint();
            let act_len = actions.len();
            self.state
                .note_slot_evaluated(&owner.plugin_id, &owner.content_hash);
            let mut failure = None;
            if solve.active_tab == CHAT_TAB
                && (solve.host(HostSlot::Transcript).is_none()
                    || solve.host(HostSlot::Composer).is_none())
            {
                failure = Some(vf_gpui::boundary::SlotDiagnostic {
                    stage: "layout".to_owned(),
                    code: "host_hidden".to_owned(),
                    message: "the layout left no visible frame for the transcript or the composer"
                        .to_owned(),
                    pointer: None,
                });
            }
            if failure.is_none() {
                let doc = self.plugin_doc(&owner.plugin_id);
                for leaf_at in &solve.plugin_leaves {
                    let rect = &leaf_at.rect;
                    let inst = stage_instance_id(&owner.plugin_id, &owner.view_id, &leaf_at.path);
                    let local = merge_local_defaults(
                        &template.spec.local,
                        self.state.local_states.get(&inst).unwrap_or(&Value::Null),
                    );
                    let leaf = ViewSpec {
                        version: template.spec.version,
                        slot: ViewSlot::StageMain,
                        local: template.spec.local.clone(),
                        root: leaf_at.node.clone(),
                    };
                    let mut env = ViewRenderEnv {
                        instance_id: &inst,
                        origin: self
                            .state
                            .plugin_registrations
                            .get(&owner.plugin_id)
                            .map_or(vf_harness_proto::ext::Origin::Project, |r| r.origin),
                        doc: &doc,
                        local: &local,
                        theme: &self.theme,
                        mode: self.mode,
                        measurer: &self.measurer,
                        slot_height: rect.h,
                        approval_open: security_dialog_open,
                        popover_inert,
                        action_sink: actions,
                    };
                    scene.push_clip(*rect);
                    let res = render_view_spec(&leaf, *rect, &mut env, scene);
                    scene.pop_clip();
                    if let Err(mut diag) = res {
                        diag.pointer = Some(format!(
                            "{}{}",
                            leaf_at.path,
                            diag.pointer.as_deref().unwrap_or("")
                        ));
                        failure = Some(diag);
                        break;
                    }
                }
                let mut surfaces = Vec::new();
                for hidden in &solve.hidden_leaves {
                    let inst = stage_instance_id(&owner.plugin_id, &owner.view_id, &hidden.path);
                    surfaces.clear();
                    collect_surfaces(&hidden.node, &mut surfaces);
                    for (sid, ep) in surfaces.drain(..) {
                        scene.push_anchor(DomAnchor::surface(
                            format!("surface:{inst}:{sid}"),
                            sid,
                            ep,
                            Rect::new(bounds.x, bounds.y, 0.0, 0.0),
                            security_dialog_open,
                        ));
                    }
                }
            }
            if let Some(diag) = failure {
                scene.rollback(cp);
                actions.truncate(act_len);
                self.state
                    .record_slot_failure(&owner.plugin_id, &owner.content_hash, diag);
                self.stage_failed = Some((owner.plugin_id.clone(), owner.content_hash.clone()));
                self.needs_rerender = true;
                template = ResolvedTemplate::builtin(BuiltinStageLayout::Default);
                solve = solve_with(self, &template);
            }
        }

        let signature = format!(
            "{:?}|{}|{:?}",
            template.layout,
            solve.active_tab,
            solve.folded_names()
        );
        if self.layout_signature.as_deref() != Some(signature.as_str()) {
            if self.layout_signature.is_some() {
                self.on_layout_moved();
                if !self.reduced_motion {
                    self.transition = Some((self.now_ms, self.host_rects.clone()));
                }
            }
            self.layout_signature = Some(signature);
        }
        let progress = self
            .transition
            .as_ref()
            .map(|(start, _)| {
                self.now_ms.saturating_sub(*start) as f32 / STAGE_TRANSITION_MS as f32
            })
            .filter(|t| *t < 1.0);
        let clip_of = |app: &Self, slot: HostSlot, to: Rect| -> Option<Rect> {
            let t = progress?;
            let from = app.transition.as_ref()?.1.get(&slot)?;
            Some(crate::ui::lerp_rect(*from, to, t))
        };

        // Stage header row: branch label, layout chip, then `topbar.items`.
        scene.line(
            bounds.x,
            bounds.y + topbar_h - 1.0,
            bounds.x + bounds.w,
            bounds.y + topbar_h - 1.0,
            self.theme.color(self.mode, "border"),
            1.0,
        );
        let active_name = self
            .state
            .active_branch()
            .map_or("main", |b| b.name.as_str())
            .to_owned();
        let branch_label = format!("Branch: {active_name}");
        let branch_w =
            (self.measurer.measure_width(&branch_label, sm.size, false) + 2.0 * u).min(220.0);
        scene.text(
            bounds.x + 4.0 * u,
            bounds.y + 7.0,
            branch_label,
            self.theme.color(self.mode, "muted-foreground"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(branch_w),
        );
        let chip_title = self
            .preview
            .as_ref()
            .map_or_else(|| template.title.clone(), |p| p.title.clone());
        let chip = render_layout_chip(
            bounds.x + 4.0 * u + branch_w + 2.0 * u,
            bounds.y + 4.0,
            &chip_title,
            !solve.folded.is_empty(),
            self.layout_chip_hovered,
            &self.theme,
            self.mode,
            &self.measurer,
            scene,
        );
        let items_x = chip.x + chip.w + 3.0 * u;
        self.render_plugin_slot(
            "topbar.items",
            Rect::new(
                items_x,
                bounds.y + 4.0,
                (bounds.x + bounds.w - items_x - 2.0 * u).max(0.0),
                24.0,
            ),
            security_dialog_open,
            popover_inert,
            actions,
            scene,
        );

        if let Some(strip) = solve.tab_strip {
            render_fold_tabs(
                strip,
                &solve.folded,
                &solve.active_tab,
                self.stage_tab_focused,
                &self.theme,
                self.mode,
                &self.measurer,
                scene,
            );
        }

        if let Some(pane) = solve.host(HostSlot::TreeNav) {
            let clip = clip_of(self, HostSlot::TreeNav, pane);
            push_clip_opt(scene, clip);
            render_tree_nav(
                &self.state,
                &self.tree_nav,
                pane,
                &self.theme,
                self.mode,
                &self.measurer,
                scene,
            );
            pop_clip_opt(scene, clip);
        }
        if let Some(pane) = solve.host(HostSlot::Compare) {
            let clip = clip_of(self, HostSlot::Compare, pane);
            push_clip_opt(scene, clip);
            self.render_compare_host(pane, security_dialog_open, popover_inert, scene);
            pop_clip_opt(scene, clip);
        }
        if let Some(pane) = solve.host(HostSlot::Inspector) {
            let clip = clip_of(self, HostSlot::Inspector, pane);
            push_clip_opt(scene, clip);
            self.render_inspector_host(pane, security_dialog_open, popover_inert, actions, scene);
            pop_clip_opt(scene, clip);
        }

        let offline = matches!(
            self.state.connection,
            crate::state::ConnectionStatus::Reconnecting { .. }
                | crate::state::ConnectionStatus::LoadError { .. }
        );
        if let Some(t_rect) = solve.host(HostSlot::Transcript) {
            let comp = solve.host(HostSlot::Composer);
            let dock = if dock_total > 0.0 && comp.is_some() {
                dock_total + u
            } else {
                0.0
            };
            let transcript_rect = Rect::new(
                t_rect.x,
                t_rect.y,
                t_rect.w,
                (t_rect.h - dock - u).max(40.0),
            );
            let clip = clip_of(self, HostSlot::Transcript, t_rect);
            push_clip_opt(scene, clip);
            let (metrics, list_h) = render_transcript(
                &mut self.state,
                &mut self.transcript_scroll,
                self.focused_node_id,
                self.card_focus_item,
                transcript_rect,
                &self.theme,
                self.mode,
                &self.measurer,
                security_dialog_open,
                popover_inert,
                actions,
                scene,
            );
            pop_clip_opt(scene, clip);
            self.last_transcript_metrics = metrics;
            self.last_transcript_viewport_h = list_h;
            if dock > 0.0
                && let Some(c) = comp
            {
                let col_w = (c.w - 8.0 * u).clamp(240.0, 860.0);
                let col_x = c.x + ((c.w - col_w) * 0.5).max(0.0);
                if dock_h > 0.0 {
                    self.render_plugin_slot(
                        "composer.dock",
                        Rect::new(col_x, c.y - dock, col_w, dock_h),
                        security_dialog_open,
                        popover_inert,
                        actions,
                        scene,
                    );
                }
                if approval_h > 0.0 {
                    render_external_approval(
                        &self.state,
                        self.focused_node_id,
                        self.card_focus_item,
                        Rect::new(col_x, c.y - u - approval_h, col_w, approval_h),
                        &self.theme,
                        self.mode,
                        &self.measurer,
                        scene,
                    );
                }
            }
        }
        self.composer_clip = None;
        if let Some(c) = solve.host(HostSlot::Composer) {
            let col_w = (c.w - 8.0 * u).clamp(240.0, 860.0);
            let col_x = c.x + ((c.w - col_w) * 0.5).max(0.0);
            let comp_rect = Rect::new(col_x, c.y, col_w, (c.h - 3.0 * u).max(40.0));
            let clip = clip_of(self, HostSlot::Composer, c);
            push_clip_opt(scene, clip);
            render_composer(
                &self.composer,
                &self.state,
                comp_rect,
                &self.theme,
                self.mode,
                &self.measurer,
                offline,
                security_dialog_open || popover_inert,
                scene,
            );
            pop_clip_opt(scene, clip);
            self.composer_clip = clip;
        }

        for (idx, divider) in solve.dividers.iter().enumerate() {
            scene.line(
                divider.rect.x + 0.5,
                divider.rect.y,
                divider.rect.x + 0.5,
                divider.rect.y + divider.rect.h,
                self.theme.color(
                    self.mode,
                    if self.drag.as_ref() == Some(divider) {
                        "ring"
                    } else {
                        "border"
                    },
                ),
                1.0,
            );
            scene.push_hit(vf_gpui::input::HitRegion {
                id: format!("stage:divider:{idx}"),
                rect: Rect::new(divider.rect.x - 4.0, divider.rect.y, 8.0, divider.rect.h),
                cursor: CursorKind::ColResize,
                action: "stage:divider".to_owned(),
                payload: idx.to_string(),
            });
        }

        self.host_rects = solve.hosts.clone();
        self.last_stage_solve = Some(solve);

        if self.composer.drop_target_active {
            scene.fill_rect(
                bounds,
                self.theme.color(self.mode, "accent").with_alpha(0.85),
                geom.radius_lg(),
            );
            scene.stroke_rect(
                bounds.inset(8.0, 8.0),
                self.theme.color(self.mode, "ring"),
                2.0,
                geom.radius_lg(),
                true,
            );
            scene.text(
                bounds.x + bounds.w * 0.42,
                bounds.y + bounds.h * 0.48,
                "Drop to attach",
                self.theme.color(self.mode, "foreground"),
                type_metrics(geom.text_base, TypeStep::Lg).size,
                22.0,
                false,
                FontWeight::Semibold,
                false,
                Some(200.0),
            );
        }
    }

    /// Records the transcript anchor and closes popovers before host widgets move (section 14.5).
    fn on_layout_moved(&mut self) {
        if !self.transcript_scroll.follow_tail {
            let scroll_y = self.transcript_scroll.scroll_y;
            let mut top = 0.0_f32;
            for m in &self.last_transcript_metrics {
                if top >= scroll_y {
                    self.transcript_scroll.anchor_id = Some(m.id.clone());
                    self.transcript_scroll.anchor_offset_in_item = scroll_y - top;
                    break;
                }
                top += m.height.max(0.0);
            }
        }
        self.health_popover_open = false;
        self.state.popover_overflow_plugin = None;
        self.compare.menu_open = false;
        self.panels_state.menu = None;
        self.state.card_menu_open = None;
        self.tree_nav.menu_open = None;
    }

    fn render_compare_host(
        &mut self,
        rect: Rect,
        security_dialog_open: bool,
        popover_inert: bool,
        scene: &mut SceneBuilder,
    ) {
        let geom = self.theme.geometry().clone();
        let u = geom.space_unit;
        let sm = type_metrics(geom.text_base, TypeStep::Sm);
        let xs = type_metrics(geom.text_base, TypeStep::Xs);
        scene.fill_rect(rect, self.theme.color(self.mode, "background"), 0.0);
        let active_bid = self.state.active_branch_id().unwrap_or("").to_owned();
        let mut others: Vec<(String, String, i64)> = self
            .state
            .branches
            .values()
            .filter(|b| b.id != active_bid)
            .map(|b| (b.id.clone(), b.name.clone(), b.updated_ms))
            .collect();
        others.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
        if self
            .compare
            .branch_id
            .as_ref()
            .is_none_or(|id| !others.iter().any(|o| &o.0 == id))
        {
            self.compare.branch_id = others.first().map(|o| o.0.clone());
            self.compare.state = None;
            self.compare.scroll = VirtualListState::new();
        }
        if let Some(bid) = self.compare.branch_id.clone()
            && self.compare.state.is_none()
            && self.compare.loading.as_deref() != Some(bid.as_str())
            && self.compare.error.is_none()
            && let Some(s) = &self.state.session
        {
            self.compare.loading = Some(bid.clone());
            self.frame_intents.push(ClientIntent::FetchCompareSnapshot {
                session_uid: s.uid.clone(),
                branch_id: bid,
            });
        }

        let header = Rect::new(rect.x, rect.y, rect.w, 32.0);
        scene.line(
            header.x,
            header.y + 31.5,
            header.x + header.w,
            header.y + 31.5,
            self.theme.color(self.mode, "border"),
            1.0,
        );
        let lead = "Compare with";
        let lead_w = self.measurer.measure_width(lead, sm.size, false);
        crate::ui::label(
            scene,
            header.x + 3.0 * u,
            header.y + 7.0,
            lead,
            self.theme.color(self.mode, "muted-foreground"),
            sm,
            FontWeight::Regular,
            lead_w + 2.0,
        );
        let body = Rect::new(rect.x, rect.y + 32.0, rect.w, (rect.h - 32.0).max(0.0));
        let Some(bid) = self.compare.branch_id.clone() else {
            crate::ui::label(
                scene,
                body.x + 3.0 * u,
                body.y + 3.0 * u,
                "No other branch to compare. Fork from the tree to create one.",
                self.theme.color(self.mode, "muted-foreground"),
                sm,
                FontWeight::Regular,
                body.w - 6.0 * u,
            );
            return;
        };
        let name = others
            .iter()
            .find(|o| o.0 == bid)
            .map_or_else(|| bid.clone(), |o| o.1.clone());
        let sel_text = format!("{name}  v");
        let sel_w = (self.measurer.measure_width(&sel_text, sm.size, false) + 4.0 * u).min(200.0);
        let sel = Rect::new(
            header.x + 3.0 * u + lead_w + 2.0 * u,
            header.y + 4.0,
            sel_w,
            24.0,
        );
        scene.fill_rect(sel, self.theme.color(self.mode, "background"), geom.radius);
        scene.stroke_rect(
            sel,
            self.theme.color(self.mode, "input"),
            1.0,
            geom.radius,
            false,
        );
        crate::ui::label(
            scene,
            sel.x + 2.0 * u,
            sel.y + 3.0,
            sel_text,
            self.theme.color(self.mode, "foreground"),
            sm,
            FontWeight::Regular,
            sel_w - 4.0 * u,
        );
        crate::ui::hit(scene, sel, "compare:menu", "");
        if self.compare.state.is_some() {
            let hint = format!(
                "{} ahead, {} behind",
                self.compare.ahead, self.compare.behind
            );
            crate::ui::label(
                scene,
                sel.x + sel.w + 2.0 * u,
                header.y + 9.0,
                hint,
                self.theme.color(self.mode, "muted-foreground"),
                xs,
                FontWeight::Regular,
                (header.x + header.w - sel.x - sel.w - 4.0 * u).max(0.0),
            );
        }
        let CompareView {
            state: cstate,
            scroll,
            focused_node,
            metrics: compare_metrics,
            viewport_h: compare_viewport_h,
            ..
        } = &mut self.compare;
        match cstate.as_mut() {
            Some(cs) => {
                let start = scene.hit_count();
                let mut scratch = Vec::new();
                (*compare_metrics, *compare_viewport_h) = render_transcript(
                    cs,
                    scroll,
                    *focused_node,
                    None,
                    body,
                    &self.theme,
                    self.mode,
                    &self.measurer,
                    security_dialog_open,
                    popover_inert,
                    &mut scratch,
                    scene,
                );
                scene.retain_hits_from(start, |h| {
                    let action = match h.action.as_str() {
                        "card:toggle_raw" => "compare:toggle_raw",
                        "card:focus" => "compare:focus",
                        "transcript:toggle_reasoning" => "compare:toggle_reasoning",
                        "transcript:jump_latest" => "compare:jump_latest",
                        _ => return false,
                    };
                    h.action = action.to_owned();
                    h.id = format!("compare:{}", h.id);
                    true
                });
            }
            None => match self.compare.error.clone() {
                Some(err) => {
                    crate::ui::label(
                        scene,
                        body.x + 3.0 * u,
                        body.y + 3.0 * u,
                        format!("Could not load {name}: {err}"),
                        self.theme.color(self.mode, "status-error"),
                        sm,
                        FontWeight::Regular,
                        body.w - 6.0 * u,
                    );
                    let retry = Rect::new(
                        body.x + 3.0 * u,
                        body.y + 3.0 * u + sm.line_height + 2.0 * u,
                        crate::ui::button_width(&self.measurer, "Retry", sm, u),
                        24.0,
                    );
                    crate::ui::button(
                        scene,
                        &self.theme,
                        self.mode,
                        retry,
                        "Retry",
                        sm,
                        crate::ui::ButtonKind::Secondary,
                        false,
                        false,
                    );
                    crate::ui::hit(scene, retry, "compare:retry", "");
                }
                None => crate::ui::label(
                    scene,
                    body.x + 3.0 * u,
                    body.y + 3.0 * u,
                    format!("Loading {name}"),
                    self.theme.color(self.mode, "muted-foreground"),
                    sm,
                    FontWeight::Regular,
                    body.w - 6.0 * u,
                ),
            },
        }
        if self.compare.menu_open {
            let menu = Rect::new(
                sel.x,
                sel.y + 26.0,
                220.0_f32.max(sel.w),
                others.len().min(8) as f32 * 28.0 + 2.0 * u,
            );
            scene.fill_rect(
                menu,
                self.theme.color(self.mode, "popover"),
                geom.radius_sm(),
            );
            scene.stroke_rect(
                menu,
                self.theme.color(self.mode, "border"),
                1.0,
                geom.radius_sm(),
                false,
            );
            crate::ui::block_hits(scene, menu, "compare:menu_noop");
            let mut ry = menu.y + u;
            for (id, bname, _) in others.iter().take(8) {
                let row = Rect::new(menu.x, ry, menu.w, 28.0);
                if *id == bid {
                    scene.fill_rect(row, self.theme.color(self.mode, "accent"), 0.0);
                }
                crate::ui::label(
                    scene,
                    row.x + 3.0 * u,
                    row.y + 5.0,
                    bname.clone(),
                    self.theme.color(
                        self.mode,
                        if *id == bid {
                            "accent-foreground"
                        } else {
                            "popover-foreground"
                        },
                    ),
                    sm,
                    FontWeight::Regular,
                    row.w - 6.0 * u,
                );
                crate::ui::hit(scene, row, "compare:pick", id.clone());
                ry += 28.0;
            }
        }
    }

    fn render_inspector_host(
        &mut self,
        rect: Rect,
        security_dialog_open: bool,
        popover_inert: bool,
        actions: &mut Vec<ViewButtonAction>,
        scene: &mut SceneBuilder,
    ) {
        let geom = self.theme.geometry().clone();
        let u = geom.space_unit;
        let sm = type_metrics(geom.text_base, TypeStep::Sm);
        scene.fill_rect(rect, self.theme.color(self.mode, "background"), 0.0);
        let call = self
            .focused_node_id
            .filter(|id| self.state.execs.contains_key(id))
            .or_else(|| {
                self.tree_nav
                    .selected_node_id
                    .filter(|id| self.state.execs.contains_key(id))
            });
        let shown = call.is_some_and(|cid| {
            render_inspector_card(
                &mut self.state,
                cid,
                rect.inset(2.0 * u, 2.0 * u),
                &self.theme,
                self.mode,
                &self.measurer,
                security_dialog_open,
                popover_inert,
                actions,
                scene,
            )
        });
        if !shown {
            crate::ui::label(
                scene,
                rect.x + 3.0 * u,
                rect.y + 7.0,
                "Inspector",
                self.theme.color(self.mode, "foreground"),
                sm,
                FontWeight::Semibold,
                rect.w - 6.0 * u,
            );
            scene.line(
                rect.x,
                rect.y + 31.5,
                rect.x + rect.w,
                rect.y + 31.5,
                self.theme.color(self.mode, "border"),
                1.0,
            );
            crate::ui::label(
                scene,
                rect.x + 3.0 * u,
                rect.y + 32.0 + 3.0 * u,
                "Select a tool call to inspect it.",
                self.theme.color(self.mode, "muted-foreground"),
                sm,
                FontWeight::Regular,
                rect.w - 6.0 * u,
            );
        }
    }

    fn render_status_bar(
        &mut self,
        bounds: Rect,
        security_dialog_open: bool,
        popover_inert: bool,
        actions: &mut Vec<ViewButtonAction>,
        scene: &mut SceneBuilder,
    ) {
        let xs = type_metrics(self.theme.geometry().text_base, TypeStep::Xs);
        let u = self.theme.geometry().space_unit;
        scene.fill_rect(bounds, self.theme.color(self.mode, "card"), 0.0);
        scene.line(
            bounds.x,
            bounds.y,
            bounds.x + bounds.w,
            bounds.y,
            self.theme.color(self.mode, "border"),
            1.0,
        );
        let usage_suffix = match self.state.usage {
            Some((used, Some(size))) => format!("   ctx: {used}/{size}"),
            Some((used, None)) => format!("   ctx: {used}"),
            None => String::new(),
        };
        let left_text = format!(
            "nodes: {}   seq: {}   theme: {}{}",
            self.state.nodes.len(),
            self.state.last_seq,
            self.mode.as_str(),
            usage_suffix
        );
        scene.text(
            bounds.x + 2.0 * u,
            bounds.y + 4.0,
            left_text,
            self.theme.color(self.mode, "muted-foreground"),
            xs.size,
            xs.line_height,
            true,
            FontWeight::Regular,
            false,
            Some(280.0),
        );
        self.render_plugin_slot(
            "statusbar.items",
            Rect::new(
                bounds.x + 290.0,
                bounds.y + 2.0,
                (bounds.w - 300.0).max(0.0),
                20.0,
            ),
            security_dialog_open,
            popover_inert,
            actions,
            scene,
        );
    }

    fn render_plugin_slot(
        &mut self,
        slot_key: &str,
        bounds: Rect,
        security_dialog_open: bool,
        popover_inert: bool,
        actions: &mut Vec<ViewButtonAction>,
        scene: &mut SceneBuilder,
    ) {
        if self.state.safe_mode || bounds.w <= 8.0 || bounds.h <= 8.0 {
            return;
        }
        let Some(entries) = self.state.plugin_views.get(slot_key).cloned() else {
            return;
        };
        let active_bid = self.state.active_branch_id().map(ToOwned::to_owned);
        let xs = type_metrics(self.theme.geometry().text_base, TypeStep::Xs);
        let mut y = bounds.y;
        for (idx, reg) in entries.iter().enumerate() {
            if self
                .state
                .boundary
                .is_blocked(&reg.plugin_id, &reg.content_hash)
            {
                continue;
            }
            let inst = format!("slot:{slot_key}:{idx}");
            self.state
                .note_slot_evaluated(&reg.plugin_id, &reg.content_hash);
            let doc = self
                .state
                .plugin_docs
                .get(&(
                    "branch".to_owned(),
                    reg.plugin_id.clone(),
                    active_bid.clone(),
                    None,
                ))
                .cloned()
                .unwrap_or_else(|| json!({}));
            let local = merge_local_defaults(
                &reg.spec.local,
                self.state.local_states.get(&inst).unwrap_or(&Value::Null),
            );
            let mut env = ViewRenderEnv {
                instance_id: &inst,
                origin: reg.origin,
                doc: &doc,
                local: &local,
                theme: &self.theme,
                mode: self.mode,
                measurer: &self.measurer,
                slot_height: bounds.h,
                approval_open: security_dialog_open,
                popover_inert,
                action_sink: actions,
            };
            let slot_rect = Rect::new(bounds.x, y, bounds.w, (bounds.y + bounds.h - y).max(0.0));
            if let Err(diag) = render_view_spec(&reg.spec, slot_rect, &mut env, scene) {
                self.state
                    .record_slot_failure(&reg.plugin_id, &reg.content_hash, diag);
                let tab_id = format!("{}/{}", reg.plugin_id, reg.view_id);
                let details = self
                    .panels_state
                    .details_open
                    .contains(&(slot_key.to_owned(), tab_id.clone()));
                if let Some(info) = self.strip_info(
                    slot_key,
                    &tab_id,
                    &reg.title,
                    &reg.plugin_id,
                    &reg.content_hash,
                    details,
                    false,
                ) {
                    if matches!(slot_key, "topbar.items" | "statusbar.items") {
                        // Inline bars have no room for a strip (section 8.3.1): a 16 px icon
                        // button in the state color opens plugin health.
                        let icon = Rect::new(
                            bounds.x,
                            y + (slot_rect.h.min(24.0) - 16.0) * 0.5,
                            16.0,
                            16.0,
                        );
                        crate::ui::label(
                            scene,
                            icon.x,
                            icon.y,
                            if info.isolated { "(x)" } else { "(!)" },
                            self.theme.color(
                                self.mode,
                                if info.isolated {
                                    "status-error"
                                } else {
                                    "status-warning"
                                },
                            ),
                            xs,
                            FontWeight::Semibold,
                            18.0,
                        );
                        crate::ui::hit(scene, icon, "fallback:health", reg.plugin_id.clone());
                    } else {
                        render_fallback_strip(
                            &info,
                            Rect::new(bounds.x, y, bounds.w, info.height().min(slot_rect.h)),
                            &self.theme,
                            self.mode,
                            &self.measurer,
                            scene,
                        );
                    }
                }
            }
            y += 32.0;
        }
    }
}

/// `$local` and surface key of a stage template leaf. The template path keeps it stable while
/// panes fold and unfold.
fn stage_instance_id(plugin_id: &str, view_id: &str, path: &str) -> String {
    format!("stage:{plugin_id}:{view_id}:{path}")
}

fn push_clip_opt(scene: &mut SceneBuilder, clip: Option<Rect>) {
    if let Some(c) = clip {
        scene.push_clip(c);
    }
}

fn pop_clip_opt(scene: &mut SceneBuilder, clip: Option<Rect>) {
    if clip.is_some() {
        scene.pop_clip();
    }
}

/// Collects the static `(surface_id, entrypoint)` pairs of a view tree.
fn collect_surfaces(node: &ViewNode, out: &mut Vec<(String, String)>) {
    match node {
        ViewNode::Surface {
            surface_id,
            entrypoint,
            ..
        } => out.push((surface_id.clone(), entrypoint.clone())),
        ViewNode::Row { children, .. } | ViewNode::Col { children, .. } => {
            for c in children {
                collect_surfaces(c, out);
            }
        }
        ViewNode::Split { first, second, .. } => {
            collect_surfaces(first, out);
            collect_surfaces(second, out);
        }
        ViewNode::Tabs { tabs, .. } => {
            for t in tabs {
                collect_surfaces(&t.content, out);
            }
        }
        ViewNode::Scroll { child, .. } | ViewNode::Disclosure { child, .. } => {
            collect_surfaces(child, out);
        }
        ViewNode::List {
            item_template,
            empty,
            ..
        } => {
            collect_surfaces(item_template, out);
            if let Some(e) = empty {
                collect_surfaces(e, out);
            }
        }
        _ => {}
    }
}

impl VfWebApp {
    fn close_transient_menus(&mut self, action: &str) {
        if !matches!(action, "card:menu" | "rollback:open") {
            self.state.card_menu_open = None;
        }
        if !matches!(action, "tree:menu" | "rollback:open") {
            self.tree_nav.menu_open = None;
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

    /// Layout the stage shows: the preview when one runs, else the saved choice. A plugin layout
    /// that failed in this window shows `default` with its fallback until the user acts.
    fn effective_template(&self) -> (ResolvedTemplate, Option<StageFallback>) {
        let desired = self.preview.as_ref().map_or_else(
            || self.state.stage_layout_saved.clone(),
            |p| p.layout.clone(),
        );
        let (template, fallback) = resolve_effective(&self.state, &desired);
        if let Some(owner) = &template.owner
            && self
                .stage_failed
                .as_ref()
                .is_some_and(|(p, h)| *p == owner.plugin_id && *h == owner.content_hash)
        {
            let diag = self
                .state
                .boundary
                .record(&owner.plugin_id, &owner.content_hash)
                .and_then(|r| r.last_diagnostic.clone());
            return (
                ResolvedTemplate::builtin(BuiltinStageLayout::Default),
                Some(StageFallback {
                    plugin_id: owner.plugin_id.clone(),
                    content_hash: owner.content_hash.clone(),
                    title: template.title.clone(),
                    code: diag
                        .as_ref()
                        .map_or_else(|| "render_failed".to_owned(), |d| d.code.clone()),
                    pointer: diag.and_then(|d| d.pointer),
                }),
            );
        }
        (template, fallback)
    }

    /// Opens the stage layout gallery (section 14.3).
    pub fn open_gallery(&mut self) {
        let templates = gallery_templates(&self.state);
        let current = self.preview.as_ref().map_or_else(
            || self.state.stage_layout_saved.clone(),
            |p| p.layout.clone(),
        );
        let mut gallery = GalleryState::open(
            &templates,
            &self.state.stage_layout_saved,
            self.focused_node_id,
        );
        if let Some(pos) = templates.iter().position(|t| t.layout == current) {
            gallery.selected = pos;
        }
        self.gallery = Some(gallery);
        self.health_popover_open = false;
        self.panels_state.menu = None;
    }

    fn close_gallery(&mut self) {
        if let Some(g) = self.gallery.take()
            && self.preview.is_none()
            && let Some(ret) = g.return_focus
        {
            self.set_focused_node(Some(ret));
        }
    }

    /// Starts a client only preview on the real stage (section 14.4).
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

    /// Opens a rollback preflight for the range that ends at the head and starts after the parent
    /// of `node_id` (section 15.2).
    fn open_rollback_for_node(&mut self, node_id: i64, intents: &mut Vec<ClientIntent>) {
        self.state.card_menu_open = None;
        self.tree_nav.menu_open = None;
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
        });
    }

    /// Settles a preflight. A blocked plan opens no dialog.
    pub fn handle_rollback_plan(&mut self, plan: FileRollbackPlan) {
        let Some(pending) = self.rollback_pending.take() else {
            return;
        };
        if !self.pending_matches_path(&pending) {
            self.state.rollback_checking = None;
            return;
        }
        self.state.rollback_checking = None;
        match plan.blocked {
            Some(FileRollbackBlocked::RunActive) => {
                self.state.toast = Some(ToastMessage {
                    text: "Stop the run first. A running tool can write the same files.".to_owned(),
                    tone: Tone::Warning,
                });
                return;
            }
            Some(FileRollbackBlocked::NoTrackedFiles) => {
                self.state.toast = Some(ToastMessage {
                    text: "No file changes to roll back in these steps.".to_owned(),
                    tone: Tone::Default,
                });
                return;
            }
            None => {}
        }
        self.rollback_queued = Some((plan, pending.request, pending.return_focus));
        self.activate_queued_rollback();
    }

    fn activate_queued_rollback(&mut self) {
        if self.rollback.is_some() || self.dialogs.is_open() {
            return;
        }
        let Some((plan, request, return_focus)) = self.rollback_queued.take() else {
            return;
        };
        self.health_popover_open = false;
        self.gallery = None;
        self.panels_state.menu = None;
        self.rollback = Some(RollbackDialog::open(
            plan,
            request,
            &self.state,
            self.now_ms,
            return_focus,
        ));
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
            if let Some(d) = self.rollback.as_mut() {
                d.return_focus = Some(result.record_node_id);
            }
            self.close_rollback();
            self.transcript_scroll.follow_tail = true;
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
            "layout:open_gallery" => self.open_gallery(),
            "layout:undo_reset" => {
                self.undo_toast = None;
                if let Ok(previous) = serde_json::from_str::<StageLayoutRef>(payload) {
                    self.reset_op = None;
                    self.apply_layout(previous, intents);
                }
            }
            "gallery:close" => self.close_gallery(),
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
            "preview:back" => {
                self.open_gallery();
            }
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
                self.health_popover_open = true;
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
                self.health_popover_open = true;
                self.state
                    .popover_expanded_details
                    .insert(payload.to_owned());
            }
            "toast:action" => {
                if let Some(t) = self.undo_toast.take() {
                    self.handle_phase_two_hit(&t.action, &t.payload, intents);
                }
            }
            "compare:menu" => self.compare.menu_open = !self.compare.menu_open,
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
            "tree:menu" => {
                if let Ok(nid) = payload.parse::<i64>() {
                    self.tree_nav.menu_open = if self.tree_nav.menu_open == Some(nid) {
                        None
                    } else {
                        Some(nid)
                    };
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
                self.close_gallery();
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
                    GalleryFocus::Close => self.close_gallery(),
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
            self.open_gallery();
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
                || self.tree_nav.menu_open.is_some()
            {
                self.compare.menu_open = false;
                self.panels_state.menu = None;
                self.state.card_menu_open = None;
                self.tree_nav.menu_open = None;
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
                .filter(|id| self.state.nodes.contains_key(id))
                .or(self.tree_nav.selected_node_id);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parked_turn_and_external_approval_follow_live_and_restored_receipts() {
        use vf_harness_proto::events::{ApprovalId, ServerEvent};
        use vf_harness_proto::tree::ExecStatus;

        let approval = ApprovalId {
            call_node_id: 42,
            fingerprint: "fixture-approval".into(),
        };
        let args = json!({"command": "printf child"});
        let snapshot = |extra: Value| {
            let mut snap =
                json!({"addr": {"session": "parent", "branch": "main"}, "head": null, "rev": 1});
            if let (Some(target), Some(extra)) = (snap.as_object_mut(), extra.as_object()) {
                target.extend(extra.clone());
            }
            serde_json::from_value(snap).unwrap_or_else(|err| panic!("fixture snapshot: {err}"))
        };
        let mut app = VfWebApp::new(ThemeMode::Dark, false);
        app.load_path_snapshot(snapshot(json!({})));
        app.ingest_server_event(ServerEventEnvelope {
            seq: 1,
            event: ServerEvent::ApprovalRequested {
                session_uid: "parent".into(),
                branch_id: "child".into(),
                run_id: 99,
                approval: approval.clone(),
                tool: "bash".into(),
                args: args.clone(),
                principal: "child".into(),
            },
        });
        assert!(app.state.nodes.is_empty());
        let frame = app.render_frame(1280.0, 900.0, 1.0);
        assert!(frame.scene.hit_regions.iter().any(
            |region| region.action == "exec:approve" && region.payload == "42:fixture-approval"
        ));
        let mut intents = Vec::new();
        app.handle_hit_action("exec:approve", "42:fixture-approval", &mut intents);
        assert_eq!(
            intents,
            [ClientIntent::ResolveApproval {
                approval: approval.clone(),
                decision: ApprovalDecision::Allow
            }]
        );
        app.load_path_snapshot(snapshot(json!({"approvals": [{"approval": approval, "run_id": 99, "tool": "bash", "args": args}]})));
        assert_eq!(
            app.state.external_approval().map(|(call_id, _)| call_id),
            Some(42)
        );
        app.handle_hit_action("exec:deny", "42:fixture-approval", &mut intents);
        assert!(matches!(
            intents.last(),
            Some(ClientIntent::ResolveApproval {
                decision: ApprovalDecision::Deny,
                ..
            })
        ));
        app.ingest_server_event(ServerEventEnvelope {
            seq: 2,
            event: ServerEvent::ToolCallUpdated {
                session_uid: "parent".into(),
                branch_id: "child".into(),
                run_id: 99,
                call_node_id: 42,
                tool: "bash".into(),
                status: ExecStatus::Denied,
            },
        });
        let frame = app.render_frame(1280.0, 900.0, 1.0);
        assert!(
            !frame
                .scene
                .hit_regions
                .iter()
                .any(|region| region.action == "exec:approve")
        );
        assert!(app.state.nodes.is_empty());

        app.ingest_server_event(ServerEventEnvelope {
            seq: 3,
            event: ServerEvent::RunState {
                session_uid: "parent".into(),
                branch_id: "main".into(),
                run_id: 4,
                epoch: 1,
                phase: RunPhase::Parked,
                resume_turn_key: Some("live-park".into()),
            },
        });
        app.composer
            .set_draft_text("parent", "main", "Continue".into());
        assert!(
            matches!(app.submit_composer("parent", "main"), Some(ClientIntent::ResumeTurn { turn_key, text, .. })
            if turn_key == "live-park" && text == "Continue")
        );
        app.load_path_snapshot(snapshot(json!({"run": {"id": 7, "epoch": 2, "status": "parked", "resume_turn_key": "saved-park"}})));
        assert_eq!(app.state.resume_turn_key("main"), Some("saved-park"));
        assert!(matches!(
            app.stop_active_run("parent", "main"),
            Some(ClientIntent::StopRun { run_id: 7, .. })
        ));
    }

    #[test]
    fn child_approval_keeps_visible_receipt_and_revalidates_focus_and_fingerprint() {
        use vf_harness_proto::events::ServerEvent;
        use vf_harness_proto::tree::ExecStatus;

        let id = |call_node_id, fingerprint: &str| ApprovalId {
            call_node_id,
            fingerprint: fingerprint.to_owned(),
        };
        let snapshot = |approvals: Vec<ApprovalId>| {
            let approvals: Vec<_> = approvals.into_iter().map(|approval| {
                json!({"run_id": approval.call_node_id, "tool": "bash", "args": {}, "approval": approval})
            }).collect();
            serde_json::from_value(json!({
                "addr": {"session": "parent", "branch": "main"}, "head": null, "rev": 1,
                "approvals": approvals,
            }))
            .unwrap_or_else(|err| panic!("fixture snapshot: {err}"))
        };
        let request = |seq, approval: ApprovalId| ServerEventEnvelope {
            seq,
            event: ServerEvent::ApprovalRequested {
                session_uid: "parent".into(),
                branch_id: "child".into(),
                run_id: approval.call_node_id,
                approval,
                tool: "bash".into(),
                args: json!({}),
                principal: "child".into(),
            },
        };
        let confirm = |app: &mut VfWebApp| {
            app.route_key_down(true, false, false, false, "Enter".into(), "parent", "main")
                .1
        };
        let mut app = VfWebApp::new(ThemeMode::Dark, false);
        app.load_path_snapshot(snapshot(vec![]));
        app.ingest_server_event(request(1, id(42, "older")));
        app.focus_node(Some(42));
        app.set_now_ms(1000);
        app.ingest_server_event(request(2, id(41, "next")));
        let frame = app.render_frame(1280.0, 900.0, 1.0);
        let payloads: Vec<_> = frame
            .scene
            .hit_regions
            .iter()
            .filter(|hit| hit.action == "exec:approve")
            .map(|hit| hit.payload.as_str())
            .collect();
        assert_eq!(payloads, ["42:older"]);
        assert!(frame.scene.commands.iter().any(|cmd| matches!(cmd,
            vf_gpui::scene::DrawCommand::Text { text, .. } if text == "Child task #42 · bash"
        )));
        let mut intents = Vec::new();
        app.handle_hit_action("exec:approve", "41:next", &mut intents);
        assert!(intents.is_empty());
        assert_eq!(
            confirm(&mut app),
            [ClientIntent::ResolveApproval {
                approval: id(42, "older"),
                decision: ApprovalDecision::Allow
            }]
        );

        app.load_path_snapshot(snapshot(vec![id(41, "next"), id(42, "newer")]));
        assert_eq!(
            app.state.external_approval().map(|(call_id, _)| call_id),
            Some(42)
        );
        assert_eq!(app.focused_node_id, None);
        assert_eq!(app.focused_card_at_ms, None);
        app.handle_hit_action("exec:approve", "42:older", &mut intents);
        assert!(intents.is_empty());
        assert!(confirm(&mut app).is_empty());
        app.focus_node(Some(42));
        assert!(confirm(&mut app).is_empty());
        app.set_now_ms(1500);
        assert_eq!(
            confirm(&mut app),
            [ClientIntent::ResolveApproval {
                approval: id(42, "newer"),
                decision: ApprovalDecision::Allow
            }]
        );

        app.ingest_server_event(ServerEventEnvelope {
            seq: 3,
            event: ServerEvent::ToolCallUpdated {
                session_uid: "parent".into(),
                branch_id: "child".into(),
                run_id: 42,
                call_node_id: 42,
                tool: "bash".into(),
                status: ExecStatus::Denied,
            },
        });
        assert_eq!(
            app.state.external_approval().map(|(call_id, _)| call_id),
            Some(41)
        );
        assert_eq!(app.focused_node_id, None);
        assert_eq!(app.focused_card_at_ms, None);
        assert!(confirm(&mut app).is_empty());
        let frame = app.render_frame(1280.0, 900.0, 1.0);
        assert!(frame.scene.commands.iter().any(|cmd| matches!(cmd,
            vf_gpui::scene::DrawCommand::Text { text, .. } if text == "Child task #41 · bash"
        )));
        app.handle_hit_action("exec:deny", "41:next", &mut intents);
        assert_eq!(
            intents,
            [ClientIntent::ResolveApproval {
                approval: id(41, "next"),
                decision: ApprovalDecision::Deny
            }]
        );
    }

    #[test]
    fn archived_unknown_shows_frozen_arguments_after_continuation() {
        use vf_gpui::scene::DrawCommand;

        for (archived_state, continued, result_status) in [
            ("unknown", false, None),
            ("unknown", true, None),
            ("failed", true, Some("unknown")),
            ("failed", true, None),
        ] {
            let mut app = VfWebApp::new(ThemeMode::Dark, false);
            let mut nodes = vec![json!({
                "id": 1, "session_uid": "archive", "kind": "tool_call", "gen_id": 1,
                "created_ms": 0, "body": "", "meta": {"tool": "bash", "args": {"command": "draft command"},
                    "archived_exec": {"state": archived_state, "final_args": {"command": "frozen command"}}},
            })];
            if continued {
                nodes.push(json!({"id": 2, "session_uid": "archive", "parent_id": 1, "call_node_id": 1,
                    "kind": "skipped_tool_result", "body": "Identical fixture receipt", "created_ms": 1,
                    "meta": {"is_error": true, "status": result_status}}));
            }
            let snap = serde_json::from_value(json!({
                "addr": {"session": "archive", "branch": "main"}, "head": nodes.len(), "rev": 1, "nodes": nodes,
            })).unwrap_or_else(|err| panic!("fixture snapshot: {err}"));
            app.load_path_snapshot(snap);
            let frame = app.render_frame(1280.0, 900.0, 1.0);
            let unknown = archived_state == "unknown" || result_status == Some("unknown");
            assert_eq!(app.state.is_read_only_unknown(1), unknown);
            if !unknown {
                assert!(
                    frame
                        .scene
                        .commands
                        .iter()
                        .any(|cmd| matches!(cmd, DrawCommand::Text { text, .. }
                    if text.contains("user branched before execution")))
                );
                continue;
            }
            assert!(
                frame
                    .scene
                    .commands
                    .iter()
                    .any(|cmd| matches!(cmd, DrawCommand::Text { text, .. }
                if text == "Archived outcome is unknown."))
            );
            assert!(
                frame
                    .scene
                    .commands
                    .iter()
                    .any(|cmd| matches!(cmd, DrawCommand::Text { text, .. }
                if text.contains("frozen command")))
            );
            assert!(!frame.scene.commands.iter().any(|cmd| matches!(cmd, DrawCommand::Text { text, .. }
                if text.contains("user branched before execution") || text.contains("draft command"))));
            assert!(!frame.scene.hit_regions.iter().any(|hit| matches!(
                hit.action.as_str(),
                "exec:mark_done" | "exec:run_again" | "parallel:run_here" | "parallel:skip"
            )));
            let mut intents = Vec::new();
            for action in [
                "exec:mark_done",
                "exec:run_again",
                "parallel:run_here",
                "parallel:skip",
            ] {
                app.handle_hit_action(action, "1", &mut intents);
            }
            assert!(intents.is_empty());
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
            "theme": {"colors": {"status-error": "#000000", "missing-color": "#000000"}, "geometry": {"radius": 100}},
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
        let error_color = app.theme.color(app.mode, "status-error");
        let radius = app.theme.geometry().radius;
        app.load_path_snapshot(snapshot("s1", vec![registration.clone()]));
        assert_eq!(app.theme.color(app.mode, "status-error"), error_color);
        assert!(app.theme.geometry().radius < 100.0);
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
        app.health_popover_open = true;
        let frame = app.render_frame(1280.0, 900.0, 1.0);
        for expected in [
            "Unknown theme token · missing-color",
            "Theme token is locked · status-error",
            "Theme geometry adjusted · radius",
        ] {
            assert!(frame.scene.commands.iter().any(|cmd| {
                matches!(cmd, vf_gpui::scene::DrawCommand::Text { text, .. } if text == expected)
            }));
        }
        app.health_popover_open = false;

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
            matches!(sent.first(), Some(ClientIntent::SendMessage { text, attachment_blobs, .. })
            if text == "/review edited" && attachment_blobs.len() == 1)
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
        assert_eq!(app.theme.geometry().radius, radius);
        assert!(app.key_router.conflicts.is_empty());
        app.load_path_snapshot(snapshot("s1", vec![registration]));
        assert!(!app.composer.project_commands.is_empty());
        app.begin_address_load();
        assert!(app.composer.project_commands.is_empty());
        assert!(app.key_router.conflicts.is_empty());
        assert_eq!(app.theme.geometry().radius, radius);
        app.load_path_snapshot(snapshot("s2", vec![]));
        assert!(app.composer.project_commands.is_empty());
    }
    use vf_gpui::anchor::DomAnchorKind;
    use vf_harness_proto::tree::{Branch, Node, SessionMeta};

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
        app.health_popover_open = true;
        app.state.popover_overflow_plugin = Some("broken".to_owned());
        let frame = app.render_frame(1440.0, 1000.0, 1.0);
        for expected in ["degraded", "DEGRADED", "/view/0/title"] {
            assert!(
                frame.scene.commands.iter().any(|command| matches!(command,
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
    fn full_app_renders_all_phase0_surfaces_and_syncs_composer_dom_anchor() {
        let mut app = VfWebApp::new(ThemeMode::Dark, false);
        app.load_snapshot(SessionSnapshot {
            session: SessionMeta {
                uid: "s1".to_owned(),
                workspace_root: "/workspace/demo-repo".to_owned(),
                title: "Fix flaky fetch".to_owned(),
                active_branch: "main".to_owned(),
                created_ms: 1,
                archived: false,
            },
            branches: vec![Branch {
                session_uid: "s1".to_owned(),
                id: "main".to_owned(),
                name: "main".to_owned(),
                head_node_id: Some(2),
                rev: 1,
                updated_ms: 1,
            }],
            nodes: vec![
                Node {
                    id: 1,
                    session_uid: "s1".to_owned(),
                    parent_id: None,
                    gen_id: None,
                    kind: NodeKind::User,
                    call_node_id: None,
                    call_id: None,
                    body: "Add retry to fetch".to_owned(),
                    meta: None,
                    blobs: Vec::new(),
                    created_ms: 1000,
                },
                Node {
                    id: 2,
                    session_uid: "s1".to_owned(),
                    parent_id: Some(1),
                    gen_id: Some(1),
                    kind: NodeKind::ToolCall,
                    call_node_id: None,
                    call_id: Some("c1".to_owned()),
                    body: "src/net.rs".to_owned(),
                    meta: Some(json!({
                        "tool_name": "read",
                        "status": "done",
                        "ui_details": {
                            "path": "src/net.rs",
                            "language": "rust",
                            "start": 1,
                            "end": 10,
                            "total_lines": 10,
                            "content": "fn fetch() {}",
                            "truncated": false
                        }
                    })),
                    blobs: Vec::new(),
                    created_ms: 2000,
                },
            ],
            execs: Vec::new(),
            last_seq: 2,
            view_revision: 1,
            plugins: Vec::new(),
            models: vec!["qwen4".to_owned()],
        });

        let frame = app.render_frame(1280.0, 800.0, 2.0);
        assert!(!frame.scene.commands.is_empty());
        let composer_anchor = frame
            .scene
            .dom_anchors
            .iter()
            .find(|a| matches!(a.kind, DomAnchorKind::ComposerTextarea));
        assert!(composer_anchor.is_some());
        assert_eq!(composer_anchor.map(|a| a.visible), Some(true));

        let ime_intents = app.dispatch_ui_event(UiEvent::ComposerKeyDown {
            key: "Enter".to_owned(),
            shift: false,
            key_code: 229,
            is_composing: false,
        });
        assert!(ime_intents.is_empty());

        app.dispatch_ui_event(UiEvent::ComposerInput {
            text: "Continue".to_owned(),
        });
        let send_intents = app.dispatch_ui_event(UiEvent::ComposerKeyDown {
            key: "Enter".to_owned(),
            shift: false,
            key_code: 13,
            is_composing: false,
        });
        assert!(matches!(
            send_intents.first(),
            Some(ClientIntent::SendMessage { .. })
        ));
    }

    #[test]
    fn transcript_and_topbar_button_action_indices_align_without_offset() {
        use crate::state::PluginRegistration;
        use vf_harness_proto::ext::Origin;
        use vf_harness_proto::tree::{Branch, Node, SessionMeta};
        use vf_harness_proto::view::ViewSpec;

        let top_btn: ViewSpec = serde_json::from_value(json!({
            "version": 1,
            "slot": {"slot": "topbar_items"},
            "local": {},
            "root": {"kind": "row", "children": [
                {"kind": "button", "label": "TopAction", "action": {"kind": "copy", "text_expr": "\"top-val\""}}
            ]}
        }))
        .unwrap_or_else(|e| panic!("bad spec: {e}"));

        let mut app = VfWebApp::new(ThemeMode::Dark, false);
        app.load_snapshot(SessionSnapshot {
            session: SessionMeta {
                uid: "s1".to_owned(),
                workspace_root: "/repo".to_owned(),
                title: "Action alignment".to_owned(),
                active_branch: "main".to_owned(),
                created_ms: 1,
                archived: false,
            },
            branches: vec![Branch {
                session_uid: "s1".to_owned(),
                id: "main".to_owned(),
                name: "main".to_owned(),
                head_node_id: Some(1),
                rev: 1,
                updated_ms: 1,
            }],
            nodes: vec![Node {
                id: 1,
                session_uid: "s1".to_owned(),
                parent_id: None,
                gen_id: Some(1),
                kind: NodeKind::ToolCall,
                call_node_id: None,
                call_id: Some("c1".to_owned()),
                body: "src/lib.rs".to_owned(),
                meta: Some(json!({
                    "tool_name": "read",
                    "status": "committed",
                    "ui_details": {
                        "path": "src/lib.rs",
                        "language": "rust",
                        "start": 1,
                        "end": 10,
                        "total_lines": 10,
                        "content": "fn a() {}",
                        "truncated": false
                    }
                })),
                blobs: Vec::new(),
                created_ms: 1,
            }],
            execs: Vec::new(),
            last_seq: 1,
            view_revision: 1,
            plugins: vec![PluginRegistration {
                plugin_id: "top.plugin".to_owned(),
                content_hash: "1112223".to_owned(),
                origin: Origin::Project,
                disabled: false,
                views: vec![vf_harness_proto::view::PluginView {
                    id: "top-btn".to_owned(),
                    title: "Test view".to_owned(),
                    spec: top_btn,
                }],
                ..PluginRegistration::default()
            }],
            models: Vec::new(),
        });

        let frame = app.render_frame(1280.0, 800.0, 1.0);
        let copy_region = frame
            .scene
            .hit_regions
            .iter()
            .find(|r| r.id.starts_with("btn:act-1:"))
            .cloned();
        assert!(copy_region.is_some());
        if let Some(region) = copy_region {
            let intents = app.dispatch_ui_event(UiEvent::PointerDown {
                x: region.rect.x + 2.0,
                y: region.rect.y + 2.0,
            });
            assert_eq!(
                intents.first(),
                Some(&ClientIntent::CopyText {
                    text: "src/lib.rs".to_owned(),
                })
            );
        }
    }

    #[test]
    fn u2_plugin_slot_failure_trips_three_strike_breaker_and_popover_hides_composer() {
        use crate::state::PluginRegistration;
        use vf_harness_proto::ext::Origin;
        use vf_harness_proto::tree::{Branch, SessionMeta};
        use vf_harness_proto::view::ViewSpec;

        let broken_dock: ViewSpec = serde_json::from_value(json!({
            "version": 1,
            "slot": {"slot": "composer_dock"},
            "local": {},
            "root": {"kind": "text", "value": "${len($doc.missing)}"}
        }))
        .unwrap_or_else(|e| panic!("bad spec: {e}"));

        let mut app = VfWebApp::new(ThemeMode::Dark, false);
        app.load_snapshot(SessionSnapshot {
            session: SessionMeta {
                uid: "s1".to_owned(),
                workspace_root: "/repo".to_owned(),
                title: "Slot breaker".to_owned(),
                active_branch: "main".to_owned(),
                created_ms: 1,
                archived: false,
            },
            branches: vec![Branch {
                session_uid: "s1".to_owned(),
                id: "main".to_owned(),
                name: "main".to_owned(),
                head_node_id: None,
                rev: 1,
                updated_ms: 1,
            }],
            nodes: Vec::new(),
            execs: Vec::new(),
            last_seq: 0,
            view_revision: 1,
            plugins: vec![PluginRegistration {
                plugin_id: "dock.broken".to_owned(),
                content_hash: "badhash".to_owned(),
                origin: Origin::Project,
                disabled: false,
                views: vec![vf_harness_proto::view::PluginView {
                    id: "broken-dock".to_owned(),
                    title: "Test view".to_owned(),
                    spec: broken_dock,
                }],
                ..PluginRegistration::default()
            }],
            models: Vec::new(),
        });

        for _ in 0..3 {
            let _ = app.render_frame(1280.0, 800.0, 1.0);
        }
        assert!(app.state.boundary.is_blocked("dock.broken", "badhash"));

        app.health_popover_open = true;
        let frame = app.render_frame(1280.0, 800.0, 1.0);
        assert!(frame.composer_disabled);
        let ta_visible = frame
            .scene
            .dom_anchors
            .iter()
            .find(|a| matches!(a.kind, DomAnchorKind::ComposerTextarea))
            .map(|a| a.visible);
        assert_eq!(ta_visible, Some(false));
    }

    #[test]
    fn wheel_uses_real_transcript_metrics_and_prev_next_turn_steps_focus() {
        use vf_harness_proto::tree::{Branch, Node, SessionMeta};

        let mut app = VfWebApp::new(ThemeMode::Dark, false);
        let mut nodes = Vec::new();
        for i in 1..=30_i64 {
            nodes.push(Node {
                id: i,
                session_uid: "s1".to_owned(),
                parent_id: if i == 1 { None } else { Some(i - 1) },
                gen_id: Some(i),
                kind: NodeKind::User,
                call_node_id: None,
                call_id: None,
                body: format!("Turn message number {i} with several words for wrapping"),
                meta: None,
                blobs: Vec::new(),
                created_ms: i * 1000,
            });
        }
        app.load_snapshot(SessionSnapshot {
            session: SessionMeta {
                uid: "s1".to_owned(),
                workspace_root: "/repo".to_owned(),
                title: "Scroll test".to_owned(),
                active_branch: "main".to_owned(),
                created_ms: 1,
                archived: false,
            },
            branches: vec![Branch {
                session_uid: "s1".to_owned(),
                id: "main".to_owned(),
                name: "main".to_owned(),
                head_node_id: Some(30),
                rev: 1,
                updated_ms: 1,
            }],
            nodes,
            execs: Vec::new(),
            last_seq: 30,
            view_revision: 1,
            plugins: Vec::new(),
            models: Vec::new(),
        });

        let _ = app.render_frame(1280.0, 500.0, 1.0);
        assert_eq!(app.last_transcript_metrics.len(), 30);
        app.dispatch_ui_event(UiEvent::Wheel {
            x: 500.0,
            y: 250.0,
            delta_y: -300.0,
        });
        assert!(!app.transcript_scroll.follow_tail);

        app.dispatch_ui_event(UiEvent::KeyDown {
            mod_primary: true,
            ctrl: false,
            alt: false,
            shift: false,
            key: "ArrowUp".to_owned(),
            repeat: false,
        });
        assert_eq!(app.focused_node_id, Some(30));
        app.dispatch_ui_event(UiEvent::KeyDown {
            mod_primary: true,
            ctrl: false,
            alt: false,
            shift: false,
            key: "ArrowUp".to_owned(),
            repeat: false,
        });
        assert_eq!(app.focused_node_id, Some(29));
    }

    #[test]
    fn path_snapshot_synthesizes_builtin_cards_and_routes_approval_actions() {
        use vf_gpui::scene::DrawCommand;
        use vf_harness_proto::events::ApprovalId;

        let raw_snapshot = json!({
            "addr": { "session": "s-cards", "branch": "main" },
            "head": 10,
            "rev": 5,
            "nodes": [
                {
                    "id": 1,
                    "session_uid": "s-cards",
                    "parent_id": null,
                    "gen_id": null,
                    "kind": "user",
                    "call_node_id": null,
                    "call_id": null,
                    "body": "inspect and update",
                    "meta": null,
                    "blobs": [],
                    "created_ms": 10
                },
                {
                    "id": 2,
                    "session_uid": "s-cards",
                    "parent_id": 1,
                    "gen_id": 1,
                    "kind": "tool_call",
                    "call_node_id": null,
                    "call_id": "c-read",
                    "body": "{\"path\":\"src/lib.rs\"}",
                    "meta": { "tool": "read", "args": { "path": "src/lib.rs" }, "thought": null },
                    "blobs": [],
                    "created_ms": 11
                },
                {
                    "id": 3,
                    "session_uid": "s-cards",
                    "parent_id": 2,
                    "gen_id": null,
                    "kind": "tool_result",
                    "call_node_id": 2,
                    "call_id": "c-read",
                    "body": "pub fn a() {}\npub fn b() {}\n",
                    "meta": { "tool": "read", "is_error": false },
                    "blobs": [],
                    "created_ms": 12
                },
                {
                    "id": 4,
                    "session_uid": "s-cards",
                    "parent_id": 3,
                    "gen_id": 2,
                    "kind": "tool_call",
                    "call_node_id": null,
                    "call_id": "c-bash",
                    "body": "{\"command\":\"cargo test -q\"}",
                    "meta": { "tool": "bash", "args": { "command": "cargo test -q" }, "thought": null },
                    "blobs": [],
                    "created_ms": 13
                },
                {
                    "id": 5,
                    "session_uid": "s-cards",
                    "parent_id": 4,
                    "gen_id": null,
                    "kind": "tool_result",
                    "call_node_id": 4,
                    "call_id": "c-bash",
                    "body": "3 passed\n[stderr]\nwarning: unused\n[exit 0]",
                    "meta": { "tool": "bash", "is_error": false },
                    "blobs": [],
                    "created_ms": 14
                },
                {
                    "id": 6,
                    "session_uid": "s-cards",
                    "parent_id": 5,
                    "gen_id": 3,
                    "kind": "tool_call",
                    "call_node_id": null,
                    "call_id": "c-write",
                    "body": "{\"path\":\"out.txt\",\"content\":\"hello world\"}",
                    "meta": { "tool": "write", "args": { "path": "out.txt", "content": "hello world" }, "thought": null },
                    "blobs": [],
                    "created_ms": 15
                },
                {
                    "id": 7,
                    "session_uid": "s-cards",
                    "parent_id": 6,
                    "gen_id": null,
                    "kind": "tool_result",
                    "call_node_id": 6,
                    "call_id": "c-write",
                    "body": "wrote 11 bytes",
                    "meta": { "tool": "write", "is_error": false },
                    "blobs": [],
                    "created_ms": 16
                },
                {
                    "id": 8,
                    "session_uid": "s-cards",
                    "parent_id": 7,
                    "gen_id": 4,
                    "kind": "tool_call",
                    "call_node_id": null,
                    "call_id": "c-edit",
                    "body": "{\"path\":\"src/lib.rs\",\"old\":\"pub fn a() {}\",\"new\":\"pub fn a() -> i32 { 1 }\"}",
                    "meta": {
                        "tool": "edit",
                        "args": {
                            "path": "src/lib.rs",
                            "old": "pub fn a() {}",
                            "new": "pub fn a() -> i32 { 1 }"
                        },
                        "thought": null
                    },
                    "blobs": [],
                    "created_ms": 17
                },
                {
                    "id": 9,
                    "session_uid": "s-cards",
                    "parent_id": 8,
                    "gen_id": null,
                    "kind": "tool_result",
                    "call_node_id": 8,
                    "call_id": "c-edit",
                    "body": "edited 1 occurrence",
                    "meta": { "tool": "edit", "is_error": false },
                    "blobs": [],
                    "created_ms": 18
                },
                {
                    "id": 10,
                    "session_uid": "s-cards",
                    "parent_id": 9,
                    "gen_id": 5,
                    "kind": "tool_call",
                    "call_node_id": null,
                    "call_id": "c-ask",
                    "body": "{\"command\":\"touch ok.txt\"}",
                    "meta": { "tool": "bash", "args": { "command": "touch ok.txt" }, "thought": null },
                    "blobs": [],
                    "created_ms": 19
                }
            ],
            "run": { "id": 1, "epoch": 1, "status": "parked", "turn_key": "t1", "owner": "p1" },
            "approvals": [{
                "approval": { "call_node_id": 10, "fingerprint": "fp-10" },
                "run_id": 1,
                "tool": "bash",
                "args": { "command": "touch ok.txt" }
            }],
            "steer": []
        });

        let snap: PathSnapshot = match serde_json::from_value(raw_snapshot) {
            Ok(s) => s,
            Err(e) => panic!("invalid path snapshot json: {e}"),
        };
        let mut app = VfWebApp::new(ThemeMode::Dark, false);
        app.load_path_snapshot(snap);

        let frame = app.render_frame(1280.0, 2400.0, 1.0);
        let texts: Vec<&str> = frame
            .scene
            .commands
            .iter()
            .filter_map(|cmd| match cmd {
                DrawCommand::Text { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect();

        assert!(!texts.iter().any(|t| t.contains("view failed")));
        for expected in [
            "L1-2 of 2",
            "$ cargo test -q",
            "exit 0",
            "3 passed",
            "out.txt",
            "created",
            "11 bytes",
            "+1",
            "-1",
            "pub fn a() -> i32 { 1 }",
            "$ touch ok.txt",
            "Allow once",
            "Deny",
        ] {
            assert!(
                texts.iter().any(|t| t.contains(expected)),
                "missing rendered text {expected:?} in {texts:?}"
            );
        }

        let Some(allow_region) = frame
            .scene
            .hit_regions
            .iter()
            .find(|r| r.action == "exec:approve" && r.payload == "10:fp-10")
            .cloned()
        else {
            panic!("missing exec:approve hit region");
        };
        let Some(deny_region) = frame
            .scene
            .hit_regions
            .iter()
            .find(|r| r.action == "exec:deny" && r.payload == "10:fp-10")
            .cloned()
        else {
            panic!("missing exec:deny hit region");
        };

        let expected_id = ApprovalId {
            call_node_id: 10,
            fingerprint: "fp-10".to_owned(),
        };
        let allow_intents = app.dispatch_ui_event(UiEvent::PointerDown {
            x: allow_region.rect.x + 2.0,
            y: allow_region.rect.y + 2.0,
        });
        assert_eq!(
            allow_intents.first(),
            Some(&ClientIntent::ResolveApproval {
                approval: expected_id.clone(),
                decision: ApprovalDecision::Allow,
            })
        );
        if let Some(first) = allow_intents.first() {
            let wire = serde_json::to_value(first);
            assert_eq!(
                wire.ok(),
                Some(json!({
                    "kind": "resolve_approval",
                    "approval": { "call_node_id": 10, "fingerprint": "fp-10" },
                    "decision": "allow"
                }))
            );
        }

        let deny_intents = app.dispatch_ui_event(UiEvent::PointerDown {
            x: deny_region.rect.x + 2.0,
            y: deny_region.rect.y + 2.0,
        });
        assert_eq!(
            deny_intents.first(),
            Some(&ClientIntent::ResolveApproval {
                approval: expected_id.clone(),
                decision: ApprovalDecision::Deny,
            })
        );

        let unfocused_key = app.dispatch_ui_event(UiEvent::KeyDown {
            mod_primary: true,
            ctrl: false,
            alt: false,
            shift: false,
            key: "Enter".to_owned(),
            repeat: false,
        });
        assert!(unfocused_key.is_empty());

        app.focus_node(Some(10));
        app.set_now_ms(500);
        let key_intents = app.dispatch_ui_event(UiEvent::KeyDown {
            mod_primary: true,
            ctrl: false,
            alt: false,
            shift: false,
            key: "Enter".to_owned(),
            repeat: false,
        });
        assert_eq!(
            key_intents.first(),
            Some(&ClientIntent::ResolveApproval {
                approval: expected_id,
                decision: ApprovalDecision::Allow,
            })
        );
    }

    #[test]
    fn phase1_spec_d_raw_awaiting_approval_preserves_footer_and_frozen_args() {
        use vf_gpui::scene::DrawCommand;
        use vf_harness_proto::events::{
            ApprovalDecision, ApprovalId, ServerEvent, ServerEventEnvelope,
        };
        use vf_harness_proto::tree::{Branch, ExecClass, ExecStatus, Node, SessionMeta};

        let rects_intersect = |a: Rect, b: Rect| {
            a.x < b.x + b.w && a.x + a.w > b.x && a.y < b.y + b.h && a.y + a.h > b.y
        };

        let mut app = VfWebApp::new(ThemeMode::Dark, false);
        app.set_now_ms(1000);
        let fp = "abcdef0123456789fedcba9876543210".to_owned();
        app.load_snapshot(SessionSnapshot {
            session: SessionMeta {
                uid: "s1".to_owned(),
                workspace_root: "/repo".to_owned(),
                title: "Raw Approval".to_owned(),
                active_branch: "main".to_owned(),
                created_ms: 1,
                archived: false,
            },
            branches: vec![Branch {
                session_uid: "s1".to_owned(),
                id: "main".to_owned(),
                name: "main".to_owned(),
                head_node_id: Some(11),
                rev: 1,
                updated_ms: 1,
            }],
            nodes: vec![
                Node {
                    id: 10,
                    session_uid: "s1".to_owned(),
                    parent_id: None,
                    gen_id: Some(1),
                    kind: NodeKind::ToolCall,
                    call_node_id: None,
                    call_id: Some("call-10".to_owned()),
                    body: String::new(),
                    meta: Some(json!({
                        "tool": "bash",
                        "class": "exec",
                        "args": {"cmd": "echo hi", "cwd": "/tmp"},
                        "status": "running",
                        "needs_approval": true,
                        "pending_approval": {"call_node_id": 10, "fingerprint": fp},
                    })),
                    blobs: Vec::new(),
                    created_ms: 1000,
                },
                Node {
                    id: 11,
                    session_uid: "s1".to_owned(),
                    parent_id: Some(10),
                    gen_id: Some(2),
                    kind: NodeKind::ToolCall,
                    call_node_id: None,
                    call_id: Some("call-11".to_owned()),
                    body: String::new(),
                    meta: Some(json!({
                        "tool": "bash",
                        "class": "exec",
                        "args": {"cmd": "ls -la"},
                        "status": "unknown",
                    })),
                    blobs: Vec::new(),
                    created_ms: 1100,
                },
            ],
            execs: vec![
                vf_harness_proto::tree::ExecRecord {
                    call_node_id: 10,
                    run_id: 1,
                    class: ExecClass::Shell,
                    status: ExecStatus::Awaiting,
                    final_args: Some(json!({"cmd": "echo hi", "cwd": "/tmp"})),
                    file_path: None,
                    before_recipe: None,
                    after_recipe: None,
                    receipt_recipe: None,
                },
                vf_harness_proto::tree::ExecRecord {
                    call_node_id: 11,
                    run_id: 1,
                    class: ExecClass::Shell,
                    status: ExecStatus::Unknown,
                    final_args: Some(json!({"cmd": "ls -la"})),
                    file_path: None,
                    before_recipe: None,
                    after_recipe: None,
                    receipt_recipe: None,
                },
            ],
            last_seq: 2,
            view_revision: 1,
            plugins: Vec::new(),
            models: Vec::new(),
        });

        app.ingest_server_event(ServerEventEnvelope {
            seq: 3,
            event: ServerEvent::ApprovalRequested {
                session_uid: "s1".to_owned(),
                branch_id: "main".to_owned(),
                run_id: 1,
                approval: ApprovalId {
                    call_node_id: 10,
                    fingerprint: fp.clone(),
                },
                tool: "bash".to_owned(),
                args: json!({"cmd": "echo hi", "cwd": "/tmp"}),
                principal: "user".to_owned(),
            },
        });

        let raw_hit_10 = {
            let f = app.render_frame(1280.0, 900.0, 1.0);
            let Some(raw) = f
                .scene
                .hit_regions
                .iter()
                .find(|r| r.action == "card:toggle_raw" && r.payload == "10")
                .cloned()
            else {
                panic!("missing card:raw:10");
            };
            raw
        };
        let _ = app.dispatch_ui_event(UiEvent::PointerDown {
            x: raw_hit_10.rect.x + 2.0,
            y: raw_hit_10.rect.y + 2.0,
        });
        let raw_hit_11 = {
            let f = app.render_frame(1280.0, 900.0, 1.0);
            let Some(raw) = f
                .scene
                .hit_regions
                .iter()
                .find(|r| r.action == "card:toggle_raw" && r.payload == "11")
                .cloned()
            else {
                panic!("missing card:raw:11");
            };
            raw
        };
        let _ = app.dispatch_ui_event(UiEvent::PointerDown {
            x: raw_hit_11.rect.x + 2.0,
            y: raw_hit_11.rect.y + 2.0,
        });

        let frame_raw = app.render_frame(1280.0, 900.0, 1.0);
        let texts: Vec<String> = frame_raw
            .scene
            .commands
            .iter()
            .filter_map(|c| match c {
                DrawCommand::Text { text, .. } => Some(text.clone()),
                _ => None,
            })
            .collect();
        assert!(texts.iter().any(|t| t == "Arguments (frozen)"));
        assert!(texts.iter().any(|t| t.contains("fp abcdef0123456789")));
        assert!(texts.iter().any(|t| t.contains("\"echo hi\"")));
        assert!(texts.iter().any(|t| t == "Copy"));

        let Some(allow) = frame_raw
            .scene
            .hit_regions
            .iter()
            .find(|r| r.action == "exec:approve" && r.payload == format!("10:{fp}"))
            .cloned()
        else {
            panic!("missing Allow once hit region in Raw mode");
        };
        let Some(deny) = frame_raw
            .scene
            .hit_regions
            .iter()
            .find(|r| r.action == "exec:deny" && r.payload == format!("10:{fp}"))
            .cloned()
        else {
            panic!("missing Deny hit region in Raw mode");
        };
        assert!(allow.rect.h >= 32.0);
        assert!(deny.rect.h >= 32.0);

        let code_bg = app.theme.color(ThemeMode::Dark, "code-background").to_css();
        for cmd in &frame_raw.scene.commands {
            if let DrawCommand::FillRect { rect, color, .. } = cmd
                && *color == code_bg
            {
                assert!(
                    !rects_intersect(*rect, allow.rect),
                    "code-background overlaps Allow once"
                );
                assert!(
                    !rects_intersect(*rect, deny.rect),
                    "code-background overlaps Deny"
                );
            }
        }

        let Some(raw_btn_hit) = frame_raw
            .scene
            .hit_regions
            .iter()
            .find(|r| r.action == "card:toggle_raw" && r.payload == "10")
            .cloned()
        else {
            panic!("missing active raw button");
        };
        let accent = app.theme.color(ThemeMode::Dark, "accent").to_css();
        assert!(frame_raw.scene.commands.iter().any(|c| {
            matches!(c, DrawCommand::FillRect { rect, color, .. } if *color == accent && rects_intersect(*rect, raw_btn_hit.rect))
        }));

        let Some(mark_done) = frame_raw
            .scene
            .hit_regions
            .iter()
            .find(|r| r.action == "exec:mark_done" && r.payload == "11")
            .cloned()
        else {
            panic!("missing Unknown Mark done in Raw mode");
        };
        let Some(mark_failed) = frame_raw
            .scene
            .hit_regions
            .iter()
            .find(|r| r.action == "exec:run_again" && r.payload == "11")
            .cloned()
        else {
            panic!("missing Unknown Run again in Raw mode");
        };
        assert!(mark_done.rect.h >= 32.0);
        assert!(mark_failed.rect.h >= 32.0);

        let Some(copy_hit) = frame_raw
            .scene
            .hit_regions
            .iter()
            .find(|r| r.action == "card:copy_frozen_args" && r.payload == "10")
            .cloned()
        else {
            panic!("missing copy frozen args hit region");
        };
        let copy_intents = app.dispatch_ui_event(UiEvent::PointerDown {
            x: copy_hit.rect.x + 2.0,
            y: copy_hit.rect.y + 2.0,
        });
        assert!(matches!(
            copy_intents.first(),
            Some(ClientIntent::CopyText { text }) if text.contains("\"echo hi\"")
        ));

        app.focus_node(Some(10));
        app.set_now_ms(1200);
        let early_key = app.dispatch_ui_event(UiEvent::KeyDown {
            mod_primary: true,
            ctrl: false,
            alt: false,
            shift: false,
            key: "Enter".to_owned(),
            repeat: false,
        });
        assert!(
            early_key.is_empty(),
            "500ms focus guard must block early Mod+Enter"
        );

        app.set_now_ms(2000);
        let repeat_key = app.dispatch_ui_event(UiEvent::KeyDown {
            mod_primary: true,
            ctrl: false,
            alt: false,
            shift: false,
            key: "Enter".to_owned(),
            repeat: true,
        });
        assert!(repeat_key.is_empty(), "repeat keydown must be ignored");

        let ready_key = app.dispatch_ui_event(UiEvent::KeyDown {
            mod_primary: true,
            ctrl: false,
            alt: false,
            shift: false,
            key: "Enter".to_owned(),
            repeat: false,
        });
        assert!(matches!(
            ready_key.first(),
            Some(ClientIntent::ResolveApproval {
                decision: ApprovalDecision::Allow,
                ..
            })
        ));

        app.ingest_server_event(ServerEventEnvelope {
            seq: 4,
            event: ServerEvent::ToolCallUpdated {
                session_uid: "s1".to_owned(),
                branch_id: "main".to_owned(),
                run_id: 1,
                call_node_id: 10,
                tool: "bash".to_owned(),
                status: ExecStatus::Approved,
            },
        });
        let frame_resolved = app.render_frame(1280.0, 900.0, 1.0);
        let post_texts: Vec<String> = frame_resolved
            .scene
            .commands
            .iter()
            .filter_map(|c| match c {
                DrawCommand::Text { text, .. } => Some(text.clone()),
                _ => None,
            })
            .collect();
        assert!(post_texts.iter().any(|t| t == "Arguments (frozen)"));
        assert!(!post_texts.iter().any(|t| t.contains("fp abcdef")));
    }

    #[test]
    fn phase1_spec_0_and_a_trust_modal_queue_arming_iframe_pause_and_lifecycle() {
        use crate::state::{
            PermissionRisk, PluginPermission, PluginPermissionDiff, PluginRegistration, PluginTier,
            PreviousTrustInfo,
        };
        use vf_gpui::anchor::DomAnchorKind;
        use vf_gpui::boundary::PluginHealthState;
        use vf_gpui::scene::DrawCommand;
        use vf_harness_proto::events::ActionResponse;
        use vf_harness_proto::ext::Origin;
        use vf_harness_proto::tree::{Branch, SessionMeta};
        use vf_harness_proto::view::ViewSpec;

        let surface_spec: ViewSpec = serde_json::from_value(json!({
            "version": 1,
            "slot": {"slot": "sidebar_right"},
            "local": {},
            "root": {"kind": "surface", "surface_id": "panel", "entrypoint": "/plugins/trusted/surfaces/panel.html"}
        }))
        .unwrap_or_else(|e| panic!("bad spec: {e}"));

        let perms: Vec<PluginPermission> = (0..10)
            .map(|i| PluginPermission {
                verb: format!("perm_{i}"),
                detail: format!("Capability detail {i}"),
                risk: if i == 0 {
                    PermissionRisk::High
                } else if i == 1 {
                    PermissionRisk::Elevated
                } else {
                    PermissionRisk::Plain
                },
            })
            .collect();

        let make_snap = || SessionSnapshot {
            session: SessionMeta {
                uid: "s1".to_owned(),
                workspace_root: "/repo".to_owned(),
                title: "Trust test".to_owned(),
                active_branch: "main".to_owned(),
                created_ms: 1,
                archived: false,
            },
            branches: vec![Branch {
                session_uid: "s1".to_owned(),
                id: "main".to_owned(),
                name: "main".to_owned(),
                head_node_id: None,
                rev: 1,
                updated_ms: 1,
            }],
            nodes: Vec::new(),
            execs: Vec::new(),
            last_seq: 1,
            view_revision: 1,
            plugins: vec![
                PluginRegistration {
                    plugin_id: "trusted".to_owned(),
                    content_hash:
                        "1111222233334444555566667777888899990000aaaabbbbccccddddeeeeffff"
                            .to_owned(),
                    origin: Origin::UserGlobal,
                    disabled: false,
                    views: vec![vf_harness_proto::view::PluginView {
                        id: "canvas".to_owned(),
                        title: "Canvas view".to_owned(),
                        spec: surface_spec.clone(),
                    }],
                    ..PluginRegistration::default()
                },
                PluginRegistration {
                    plugin_id: "ws.alpha".to_owned(),
                    content_hash:
                        "aaaabbbbccccddddeeeeffff0000111122223333444455556666777788889999"
                            .to_owned(),
                    origin: Origin::Project,
                    tier: PluginTier::C1,
                    capabilities: vec!["L1".to_owned(), "L2".to_owned()],
                    permissions: perms.clone(),
                    needs_trust: true,
                    ..PluginRegistration::default()
                },
                PluginRegistration {
                    plugin_id: "ws.beta".to_owned(),
                    content_hash:
                        "ffff0000111122223333444455556666777788889999aaaabbbbccccddddeeee"
                            .to_owned(),
                    origin: Origin::Project,
                    tier: PluginTier::B,
                    capabilities: vec!["L1".to_owned()],
                    permissions: vec![PluginPermission {
                        verb: "read".to_owned(),
                        detail: "Read workspace".to_owned(),
                        risk: PermissionRisk::Plain,
                    }],
                    needs_trust: true,
                    previous_trust: Some(PreviousTrustInfo {
                        content_hash: "0123456789abcdef".to_owned(),
                        trusted_at: "2026-12-09".to_owned(),
                        adds: vec![PluginPermissionDiff {
                            detail: "Network egress".to_owned(),
                            risk: PermissionRisk::Elevated,
                        }],
                        removes: Vec::new(),
                    }),
                    ..PluginRegistration::default()
                },
            ],
            models: Vec::new(),
        };

        let mut app = VfWebApp::new(ThemeMode::Dark, false);
        let mut initial_snap = make_snap();
        initial_snap.plugins.clear();
        app.load_snapshot(initial_snap);
        app.dispatch_ui_event(UiEvent::ComposerFocus { focused: true });
        app.dispatch_ui_event(UiEvent::ComposerInput {
            text: "draft in progress".to_owned(),
        });
        app.panels_state
            .active
            .insert("sidebar.right".to_owned(), "trusted/canvas".to_owned());
        app.load_snapshot(make_snap());
        assert!(!app.dialogs.is_open());
        assert_eq!(
            app.state.boundary.highest_state(),
            Some(PluginHealthState::NeedsTrust)
        );

        app.dispatch_ui_event(UiEvent::ComposerInput {
            text: String::new(),
        });
        app.dispatch_ui_event(UiEvent::ComposerFocus { focused: false });
        app.set_now_ms(1000);
        app.set_reduced_motion(true);
        app.load_snapshot(make_snap());

        let f1 = app.render_frame(1280.0, 900.0, 1.0);
        assert!(f1.security_dialog_open);
        assert!(f1.reduced_motion);
        assert_eq!(f1.next_timer_ms, Some(500));

        let surface_anchor = f1
            .scene
            .dom_anchors
            .iter()
            .find(|a| matches!(a.kind, DomAnchorKind::SurfaceIframe { .. }));
        assert_eq!(surface_anchor.map(|a| a.visible), Some(false));
        assert_eq!(
            surface_anchor.and_then(|a| a.placeholder_reason.as_deref()),
            Some("Paused while a security dialog is open")
        );

        let overlay = app.theme.color(ThemeMode::Dark, "overlay").to_css();
        assert!(f1.scene.commands.iter().any(|c| {
            matches!(c, DrawCommand::FillRect { rect, color, .. } if *color == overlay && rect.y == 28.0)
        }));

        let texts: Vec<String> = f1
            .scene
            .commands
            .iter()
            .filter_map(|c| match c {
                DrawCommand::Text { text, .. } => Some(text.clone()),
                _ => None,
            })
            .collect();
        assert!(texts.iter().any(|t| t == "1 of 2"));
        assert!(texts.iter().any(|t| t == "Tier C1  Project command"));
        assert!(texts.iter().any(|t| t == "Ready in 0.5 s"));
        assert!(texts.iter().any(|t| t.contains("aaaa bbbb cccc dddd")));
        assert!(texts.iter().any(|t| t == "Show 2 more"));

        let early_approve = app.dispatch_ui_event(UiEvent::KeyDown {
            mod_primary: true,
            ctrl: false,
            alt: false,
            shift: false,
            key: "Enter".to_owned(),
            repeat: false,
        });
        assert!(early_approve.is_empty());

        let scrim_click = app.dispatch_ui_event(UiEvent::PointerDown { x: 10.0, y: 100.0 });
        assert!(scrim_click.is_empty());
        assert!(app.dialogs.is_open());

        app.set_now_ms(1600);
        let repeat_approve = app.dispatch_ui_event(UiEvent::KeyDown {
            mod_primary: true,
            ctrl: false,
            alt: false,
            shift: false,
            key: "Enter".to_owned(),
            repeat: true,
        });
        assert!(repeat_approve.is_empty());

        let copy_hash_hit = f1
            .scene
            .hit_regions
            .iter()
            .find(|r| r.action == "dialog:copy_hash")
            .cloned();
        if let Some(hit) = copy_hash_hit {
            let copy_intents = app.dispatch_ui_event(UiEvent::PointerDown {
                x: hit.rect.x + 2.0,
                y: hit.rect.y + 2.0,
            });
            assert!(matches!(
                copy_intents.first(),
                Some(ClientIntent::CopyText { text }) if text.len() == 64 && text.starts_with("aaaabbbb")
            ));
        }

        let trust_intents = app.dispatch_ui_event(UiEvent::KeyDown {
            mod_primary: true,
            ctrl: false,
            alt: false,
            shift: false,
            key: "Enter".to_owned(),
            repeat: false,
        });
        let Some(ClientIntent::TrustPlugin { op_id, .. }) = trust_intents.first().cloned() else {
            panic!("expected TrustPlugin intent, got {trust_intents:?}");
        };

        let f_applying = app.render_frame(1280.0, 900.0, 1.0);
        assert!(
            f_applying
                .scene
                .commands
                .iter()
                .any(|c| { matches!(c, DrawCommand::Text { text, .. } if text == "Trusting") })
        );
        let ignored_enter = app.dispatch_ui_event(UiEvent::KeyDown {
            mod_primary: false,
            ctrl: false,
            alt: false,
            shift: false,
            key: "Enter".to_owned(),
            repeat: false,
        });
        assert!(ignored_enter.is_empty());

        app.handle_action_response(ActionResponse::Rejected {
            code: "stage_3_verify".to_owned(),
            message: "hash mismatch on stage 3".to_owned(),
        });
        let f_err = app.render_frame(1280.0, 900.0, 1.0);
        assert!(
            f_err
                .scene
                .commands
                .iter()
                .any(|c| { matches!(c, DrawCommand::Text { text, .. } if text == "Retry") })
        );

        let Some(retry_hit) = f_err
            .scene
            .hit_regions
            .iter()
            .find(|r| r.action == "dialog:approve")
            .cloned()
        else {
            panic!("missing Retry button");
        };
        let retry_intents = app.dispatch_ui_event(UiEvent::PointerDown {
            x: retry_hit.rect.x + 2.0,
            y: retry_hit.rect.y + 2.0,
        });
        let Some(ClientIntent::TrustPlugin {
            plugin_id: _,
            content_hash: _,
            op_id: retry_op,
        }) = retry_intents.first().cloned()
        else {
            panic!("expected retry TrustPlugin intent");
        };
        assert_ne!(op_id, retry_op);

        let f_reapply = app.render_frame(1280.0, 900.0, 1.0);
        assert!(
            f_reapply
                .scene
                .commands
                .iter()
                .any(|c| { matches!(c, DrawCommand::Text { text, .. } if text == "Trusting") })
        );
        let cancel_on_applying = app.dispatch_ui_event(UiEvent::KeyDown {
            mod_primary: false,
            ctrl: false,
            alt: false,
            shift: false,
            key: "Escape".to_owned(),
            repeat: false,
        });
        assert!(matches!(
            cancel_on_applying.first(),
            Some(ClientIntent::CancelPluginTrust { op_id: cid, .. }) if cid == &retry_op
        ));
        assert!(app.state.pending_trust_op.is_none());
        app.handle_action_response(ActionResponse::Accepted {
            op_id: retry_op,
            rev: 2,
        });
        assert!(!app.state.trusted_hashes.contains(&(
            "ws.alpha".to_owned(),
            "aaaabbbbccccddddeeeeffff0000111122223333444455556666777788889999".to_owned(),
        )));

        let f_second = app.render_frame(1280.0, 900.0, 1.0);
        assert!(f_second.security_dialog_open);
        let texts_second: Vec<String> = f_second
            .scene
            .commands
            .iter()
            .filter_map(|c| match c {
                DrawCommand::Text { text, .. } => Some(text.clone()),
                _ => None,
            })
            .collect();
        assert!(!texts_second.iter().any(|t| t == "1 of 1"));
        assert!(
            texts_second
                .iter()
                .any(|t| t == "Plugin changed. Trust the new version?")
        );
        assert!(texts_second.iter().any(|t| t == "Adds"));
        assert!(texts_second.iter().any(|t| t == "Network egress"));

        let esc_intents = app.dispatch_ui_event(UiEvent::KeyDown {
            mod_primary: false,
            ctrl: false,
            alt: false,
            shift: false,
            key: "Escape".to_owned(),
            repeat: false,
        });
        assert!(esc_intents.is_empty());
        assert!(!app.dialogs.is_open());

        let f_closed = app.render_frame(1280.0, 900.0, 1.0);
        assert!(!f_closed.security_dialog_open);
        let restored_anchor = f_closed
            .scene
            .dom_anchors
            .iter()
            .find(|a| matches!(a.kind, DomAnchorKind::SurfaceIframe { .. }));
        assert_eq!(restored_anchor.map(|a| a.visible), Some(true));
    }

    #[test]
    fn phase1_spec_b_sandbox_denial_elevation_variants_and_failure_card() {
        use vf_gpui::scene::DrawCommand;
        use vf_harness_proto::tree::{Branch, Node, SessionMeta};
        use vf_harness_proto::view::ViewSpec;

        let card_btn: ViewSpec = serde_json::from_value(json!({
            "version": 1,
            "slot": {"slot": "tool_card_actions", "name": "custom_tool"},
            "local": {},
            "root": {"kind": "button", "label": "PluginCustomAction", "action": {"kind": "copy", "text_expr": "\"x\""}}
        }))
        .unwrap_or_else(|e| panic!("bad spec: {e}"));

        let mut app = VfWebApp::new(ThemeMode::Dark, false);
        app.set_now_ms(1000);
        app.load_snapshot(SessionSnapshot {
            session: SessionMeta {
                uid: "s1".to_owned(),
                workspace_root: "/repo".to_owned(),
                title: "Sandbox tests".to_owned(),
                active_branch: "main".to_owned(),
                created_ms: 1,
                archived: false,
            },
            branches: vec![Branch {
                session_uid: "s1".to_owned(),
                id: "main".to_owned(),
                name: "main".to_owned(),
                head_node_id: Some(4),
                rev: 1,
                updated_ms: 1,
            }],
            nodes: vec![
                Node {
                    id: 1,
                    session_uid: "s1".to_owned(),
                    parent_id: None,
                    gen_id: Some(1),
                    kind: NodeKind::ToolCall,
                    call_node_id: None,
                    call_id: Some("c1".to_owned()),
                    body: String::new(),
                    meta: Some(json!({
                        "tool": "custom_tool",
                        "class": "generic",
                        "status": "error",
                        "ui_details": {
                            "command": "npm run build",
                            "sandbox": {
                                "kind": "policy_denied",
                                "policy": { "mode": "workspace-write", "writable_roots": ["/repo"], "network": "off" },
                                "denials": [{
                                    "backend": "seatbelt",
                                    "denied_op": "write",
                                    "access": "write",
                                    "target_hint": "/Users/dev/out/dist.js",
                                    "exit_code": 1,
                                    "stderr_excerpt": "sandbox-exec: deny(1) file-write-data"
                                }],
                                "grant": {
                                    "adds": [{ "kind": "write_path", "path": "/Users/dev/out/dist.js" }],
                                    "fingerprint": "grant-write-1"
                                }
                            }
                        }
                    })),
                    blobs: Vec::new(),
                    created_ms: 100,
                },
                Node {
                    id: 2,
                    session_uid: "s1".to_owned(),
                    parent_id: Some(1),
                    gen_id: Some(2),
                    kind: NodeKind::ToolCall,
                    call_node_id: None,
                    call_id: Some("c2".to_owned()),
                    body: String::new(),
                    meta: Some(json!({
                        "tool": "custom_tool",
                        "class": "generic",
                        "status": "error",
                        "ui_details": {
                            "command": "cat ~/.ssh/id_ed25519",
                            "sandbox": {
                                "kind": "policy_denied",
                                "policy": { "mode": "read-only", "writable_roots": [], "network": "off" },
                                "denials": [{
                                    "backend": "seatbelt",
                                    "denied_op": "read",
                                    "access": "read",
                                    "target_hint": "~/.ssh/id_ed25519",
                                    "protected": true,
                                    "stderr_excerpt": "deny(1) file-read-data"
                                }],
                                "grant": {
                                    "adds": [{ "kind": "protected_read", "path": "~/.ssh/id_ed25519" }],
                                    "fingerprint": "grant-read-2"
                                }
                            }
                        }
                    })),
                    blobs: Vec::new(),
                    created_ms: 200,
                },
                Node {
                    id: 3,
                    session_uid: "s1".to_owned(),
                    parent_id: Some(2),
                    gen_id: Some(3),
                    kind: NodeKind::ToolCall,
                    call_node_id: None,
                    call_id: Some("c3".to_owned()),
                    body: String::new(),
                    meta: Some(json!({
                        "tool": "custom_tool",
                        "class": "generic",
                        "status": "error",
                        "ui_details": {
                            "sandbox": {
                                "kind": "policy_denied",
                                "policy": { "mode": "read-only", "writable_roots": [], "network": "off" },
                                "denials": [{
                                    "backend": "landlock-seccomp",
                                    "denied_op": "unknown",
                                    "stderr_excerpt": "EPERM"
                                }],
                                "grant": null
                            }
                        }
                    })),
                    blobs: Vec::new(),
                    created_ms: 300,
                },
                Node {
                    id: 4,
                    session_uid: "s1".to_owned(),
                    parent_id: Some(3),
                    gen_id: Some(4),
                    kind: NodeKind::ToolCall,
                    call_node_id: None,
                    call_id: Some("c4".to_owned()),
                    body: String::new(),
                    meta: Some(json!({
                        "tool": "custom_tool",
                        "class": "generic",
                        "status": "error",
                        "ui_details": {
                            "policy": {
                                "mode": "workspace-write",
                                "workspace_root": "/repo"
                            },
                            "sandbox": {
                                "kind": "sandbox_failure",
                                "error": "unavailable",
                                "message": "seatbelt helper missing",
                                "backend": "unavailable"
                            }
                        }
                    })),
                    blobs: Vec::new(),
                    created_ms: 400,
                },
            ],
            execs: Vec::new(),
            last_seq: 4,
            view_revision: 1,
            plugins: vec![crate::state::PluginRegistration {
                plugin_id: "card.p".to_owned(),
                content_hash: "c111222".to_owned(),
                origin: vf_harness_proto::ext::Origin::UserGlobal,
                views: vec![vf_harness_proto::view::PluginView {
                    id: "card-btn".to_owned(),
                    title: "Test view".to_owned(),
                    spec: card_btn,
                }],
                ..Default::default()
            }],
            models: Vec::new(),
        });

        let f = app.render_frame(1280.0, 1800.0, 1.0);
        let texts: Vec<String> = f
            .scene
            .commands
            .iter()
            .filter_map(|c| match c {
                DrawCommand::Text { text, .. } => Some(text.clone()),
                _ => None,
            })
            .collect();
        assert!(
            texts
                .iter()
                .any(|t| t == "The sandbox refused 1 operation.")
        );
        assert!(texts.iter().any(|t| t == "write"));
        assert!(texts.iter().any(|t| t == "protected"));
        assert!(
            texts
                .iter()
                .any(|t| t == "The sandbox could not start, so the command did not run.")
        );
        assert_eq!(
            texts.iter().filter(|t| *t == "PluginCustomAction").count(),
            3
        );
        assert!(
            f.scene
                .hit_regions
                .iter()
                .any(|r| r.action == "sandbox:open_elevation" && r.payload == "1")
        );
        assert!(
            f.scene
                .hit_regions
                .iter()
                .any(|r| r.action == "sandbox:open_elevation" && r.payload == "2")
        );
        assert!(
            !f.scene
                .hit_regions
                .iter()
                .any(|r| r.action == "sandbox:open_elevation" && r.payload == "3")
        );
        assert!(
            !f.scene
                .hit_regions
                .iter()
                .any(|r| r.action == "sandbox:open_elevation" && r.payload == "4")
        );
        assert!(f.scene.hit_regions.iter().any(|r| r.id == "sandbox:retry:4"
            && r.action == "parallel:run_here"
            && r.payload == "4"));

        let Some(diag_hit_4) = f
            .scene
            .hit_regions
            .iter()
            .find(|r| r.id == "sandbox:diag:4")
            .cloned()
        else {
            panic!("missing View diagnostics on card 4");
        };
        let _ = app.dispatch_ui_event(UiEvent::PointerDown {
            x: diag_hit_4.rect.x + 2.0,
            y: diag_hit_4.rect.y + 2.0,
        });
        let f_diag = app.render_frame(1280.0, 1800.0, 1.0);
        assert!(f_diag.scene.commands.iter().any(|c| {
            matches!(c, DrawCommand::Text { text, .. } if text.contains("seatbelt helper missing"))
        }));
        assert!(
            f_diag.scene.commands.iter().any(|c| {
                matches!(c, DrawCommand::Text { text, .. } if text.contains("policy:"))
            })
        );

        let Some(open_read_elev) = f
            .scene
            .hit_regions
            .iter()
            .find(|r| r.action == "sandbox:open_elevation" && r.payload == "2")
            .cloned()
        else {
            panic!("missing elevation button on card 2");
        };
        let click_intents = app.dispatch_ui_event(UiEvent::PointerDown {
            x: open_read_elev.rect.x + 2.0,
            y: open_read_elev.rect.y + 2.0,
        });
        assert!(
            click_intents.is_empty(),
            "Allow once... must only open confirmation modal"
        );
        assert!(app.dialogs.is_open());

        app.set_now_ms(1600);
        let still_arming = app.dispatch_ui_event(UiEvent::KeyDown {
            mod_primary: true,
            ctrl: false,
            alt: false,
            shift: false,
            key: "Enter".to_owned(),
            repeat: false,
        });
        assert!(
            still_arming.is_empty(),
            "protected read must arm for 1500 ms"
        );

        app.set_now_ms(2600);
        let unchecked = app.dispatch_ui_event(UiEvent::KeyDown {
            mod_primary: true,
            ctrl: false,
            alt: false,
            shift: false,
            key: "Enter".to_owned(),
            repeat: false,
        });
        assert!(
            unchecked.is_empty(),
            "protected read requires confirmation checkbox"
        );

        let modal_frame = app.render_frame(1280.0, 900.0, 1.0);
        let Some(chk_hit) = modal_frame
            .scene
            .hit_regions
            .iter()
            .find(|r| r.action == "dialog:toggle_checkbox")
            .cloned()
        else {
            panic!("missing protected read confirmation checkbox");
        };
        let _ = app.dispatch_ui_event(UiEvent::PointerDown {
            x: chk_hit.rect.x + 2.0,
            y: chk_hit.rect.y + 2.0,
        });

        let allow_intents = app.dispatch_ui_event(UiEvent::KeyDown {
            mod_primary: true,
            ctrl: false,
            alt: false,
            shift: false,
            key: "Enter".to_owned(),
            repeat: false,
        });
        assert!(matches!(
            allow_intents.first(),
            Some(ClientIntent::SandboxAllowOnce {
                call_node_id: 2,
                grant,
                ..
            }) if grant.fingerprint == "grant-read-2"
        ));

        app.focus_node(Some(4));
        app.set_now_ms(4000);
        let (fail_handled, fail_intents) = app.route_key_down_with_repeat(
            true,
            false,
            false,
            false,
            "Enter".to_owned(),
            false,
            "s1",
            "main",
        );
        assert!(!fail_handled);
        assert!(fail_intents.is_empty());
    }

    #[test]
    fn provider_sandbox_receipts_show_backend_and_outcome() {
        use crate::state::{SandboxBackendKind, SandboxFailureKind};
        use vf_gpui::scene::DrawCommand;

        for (wire, backend) in [
            ("container", SandboxBackendKind::Container),
            ("ssh", SandboxBackendKind::Ssh),
            ("vm", SandboxBackendKind::Vm),
        ] {
            for (sandbox, title) in [
                (
                    json!({
                        "kind": "policy_denied", "policy": {"mode": "read-only"},
                        "denials": [{"backend": wire, "denied_op": "unknown", "exit_code": 126,
                            "stderr_excerpt": "provider refused the call"}],
                        "grant": null,
                    }),
                    "(#) Blocked by sandbox",
                ),
                (
                    json!({
                        "kind": "sandbox_failure", "error": "runner_crashed", "backend": wire,
                        "message": "provider connection closed",
                    }),
                    "(x) Sandbox failed",
                ),
                (
                    json!({
                        "kind": "sandbox_failure", "error": "unavailable", "backend": wire,
                        "message": "provider unavailable",
                    }),
                    "(x) Sandbox failed",
                ),
            ] {
                let mut app = VfWebApp::new(ThemeMode::Dark, false);
                let snap = serde_json::from_value(json!({
                    "addr": {"session": "sandbox", "branch": "main"}, "head": 2, "rev": 1,
                    "nodes": [{"id": 1, "session_uid": "sandbox", "kind": "tool_call", "gen_id": 1,
                        "body": "", "created_ms": 0, "meta": {"tool": "bash", "args": {"command": "draft"}}, "blobs": []},
                      {"id": 2, "session_uid": "sandbox", "kind": "tool_result", "parent_id": 1,
                        "call_node_id": 1, "body": "provider reply", "created_ms": 1, "blobs": [],
                        "meta": {"tool": "bash", "is_error": true, "final_args": {"command": "resolved"},
                            "ui_details": {"sandbox": sandbox, "plugins": {"repo.hook": {"sandbox": "decoration"}}}}}],
                })).unwrap_or_else(|err| panic!("provider snapshot: {err}"));
                app.load_path_snapshot(snap);
                let overlay = app
                    .state
                    .execs
                    .get(&1)
                    .unwrap_or_else(|| panic!("provider receipt missing"));
                match overlay.sandbox_details.as_ref() {
                    Some(SandboxUiDetails::PolicyDenied { denials, grant, .. }) => {
                        assert_eq!(denials.first().map(|entry| entry.backend), Some(backend));
                        assert!(grant.is_none());
                    }
                    Some(SandboxUiDetails::SandboxFailure {
                        backend: actual, ..
                    }) => assert_eq!(*actual, backend),
                    None => panic!("provider receipt did not decode"),
                }
                assert_eq!(
                    overlay.record.final_args,
                    Some(json!({"command": "resolved"}))
                );
                let crashed = matches!(
                    overlay.sandbox_details,
                    Some(SandboxUiDetails::SandboxFailure {
                        error: SandboxFailureKind::RunnerCrashed,
                        ..
                    })
                );
                app.state.sandbox_details_open.insert(1);
                let frame = app.render_frame(1280.0, 900.0, 1.0);
                let text: Vec<_> = frame
                    .scene
                    .commands
                    .iter()
                    .filter_map(|cmd| match cmd {
                        DrawCommand::Text { text, .. } => Some(text.as_str()),
                        _ => None,
                    })
                    .collect();
                assert!(text.contains(&title), "{wire} {title}");
                assert!(
                    text.iter()
                        .any(|line| line.contains(backend.display_name()))
                );
                assert!(!text.iter().any(|line| line.contains("Landlock ABI")));
                if crashed {
                    assert!(
                        text.iter()
                            .any(|line| line.contains("could not report the command outcome"))
                    );
                    assert!(
                        text.iter()
                            .any(|line| line.contains("verify its effects before retrying"))
                    );
                }
                assert!(
                    !frame
                        .scene
                        .hit_regions
                        .iter()
                        .any(|hit| hit.action == "sandbox:open_elevation")
                );
            }
        }
    }

    #[test]
    fn phase1_spec_c_ring0_capsule_popover_and_reload_strip() {
        use crate::state::PluginRegistration;
        use vf_gpui::anchor::DomAnchorKind;
        use vf_gpui::boundary::{
            PluginHealthState, ReloadReport, ReloadStageStatus, ReloadStageStep,
        };
        use vf_gpui::scene::DrawCommand;
        use vf_harness_proto::events::{ServerEvent, ServerEventEnvelope};
        use vf_harness_proto::ext::Origin;
        use vf_harness_proto::tree::{Branch, SessionMeta};
        use vf_harness_proto::view::ViewSpec;

        let surface_spec: ViewSpec = serde_json::from_value(json!({
            "version": 1,
            "slot": {"slot": "sidebar_right"},
            "local": {},
            "root": {"kind": "surface", "surface_id": "panel", "entrypoint": "/plugins/ok.p/surfaces/panel.html"}
        }))
        .unwrap_or_else(|e| panic!("bad spec: {e}"));

        let mut app = VfWebApp::new(ThemeMode::Dark, false);
        app.set_now_ms(1000);
        app.load_snapshot(SessionSnapshot {
            session: SessionMeta {
                uid: "s1".to_owned(),
                workspace_root: "/repo".to_owned(),
                title: "Ring0 Health".to_owned(),
                active_branch: "main".to_owned(),
                created_ms: 1,
                archived: false,
            },
            branches: vec![Branch {
                session_uid: "s1".to_owned(),
                id: "main".to_owned(),
                name: "main".to_owned(),
                head_node_id: None,
                rev: 1,
                updated_ms: 1,
            }],
            nodes: Vec::new(),
            execs: Vec::new(),
            last_seq: 1,
            view_revision: 1,
            plugins: vec![
                PluginRegistration {
                    plugin_id: "ok.p".to_owned(),
                    content_hash: "1111111aaaa".to_owned(),
                    origin: Origin::UserGlobal,
                    plugin_path: Some("/repo/.vf/plugins/ok.p".to_owned()),
                    views: vec![vf_harness_proto::view::PluginView {
                        id: "surface-spec".to_owned(),
                        title: "Test view".to_owned(),
                        spec: surface_spec,
                    }],
                    ..Default::default()
                },
                PluginRegistration {
                    plugin_id: "rb.p".to_owned(),
                    content_hash: "2222222bbbb".to_owned(),
                    origin: Origin::Project,
                    plugin_path: Some("/repo/.vf/plugins/rb.p".to_owned()),
                    reload_report: Some(ReloadReport {
                        target_hash: "3333333cccc".to_owned(),
                        failed_stage_index: 2,
                        failed_stage_name: "Handshake".to_owned(),
                        agent_initiated: true,
                        steps: vec![
                            ReloadStageStep {
                                name: "Validate".to_owned(),
                                status: ReloadStageStatus::Passed,
                                code: None,
                                message: None,
                                pointer: None,
                            },
                            ReloadStageStep {
                                name: "Handshake".to_owned(),
                                status: ReloadStageStatus::Failed,
                                code: Some("timeout".to_owned()),
                                message: Some("RPC init timed out".to_owned()),
                                pointer: None,
                            },
                            ReloadStageStep {
                                name: "Self test".to_owned(),
                                status: ReloadStageStatus::NotReached,
                                code: None,
                                message: None,
                                pointer: None,
                            },
                            ReloadStageStep {
                                name: "Swap".to_owned(),
                                status: ReloadStageStatus::NotReached,
                                code: None,
                                message: None,
                                pointer: None,
                            },
                        ],
                    }),
                    ..Default::default()
                },
            ],
            models: Vec::new(),
        });
        app.panels_state
            .active
            .insert("sidebar.right".to_owned(), "ok.p/surface-spec".to_owned());

        let f = app.render_frame(1280.0, 800.0, 1.0);
        let with_strip_h = app.last_transcript_viewport_h;
        let texts: Vec<String> = f
            .scene
            .commands
            .iter()
            .filter_map(|c| match c {
                DrawCommand::Text { text, .. } => Some(text.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(
            app.state.boundary.highest_state(),
            Some(PluginHealthState::RolledBack)
        );
        assert!(texts.iter().any(|t| t == "(!) 1 rolled back"));
        assert!(texts.iter().any(|t| t == "! rb.p reload failed"));
        assert!(
            texts
                .iter()
                .any(|t| t == " at stage 2 of 4 (Handshake). Still running 2222222.")
        );
        assert!(texts.iter().any(|t| t == "started by the agent"));
        assert!(with_strip_h <= 800.0 - 28.0 - 24.0 - 32.0);

        let Some(capsule) = f
            .scene
            .hit_regions
            .iter()
            .find(|r| r.id == "ring0:health_capsule")
            .cloned()
        else {
            panic!("missing single health capsule");
        };
        assert!(capsule.rect.w <= 136.0);

        let Some(details_hit) = f
            .scene
            .hit_regions
            .iter()
            .find(|r| r.action == "reload:toggle_details")
            .cloned()
        else {
            panic!("missing reload:toggle_details");
        };
        let _ = app.dispatch_ui_event(UiEvent::PointerDown {
            x: details_hit.rect.x + 2.0,
            y: details_hit.rect.y + 2.0,
        });
        let f_details = app.render_frame(1280.0, 800.0, 1.0);
        assert!(
            f_details.scene.commands.iter().any(|c| {
                matches!(c, DrawCommand::Text { text, .. } if text.contains("Validate"))
            })
        );
        assert!(f_details.scene.commands.iter().any(|c| {
            matches!(c, DrawCommand::Text { text, .. } if text.contains("Handshake"))
        }));

        let _ = app.dispatch_ui_event(UiEvent::PointerDown {
            x: capsule.rect.x + 2.0,
            y: capsule.rect.y + 2.0,
        });
        let f_pop = app.render_frame(1280.0, 800.0, 1.0);
        assert!(app.health_popover_open);
        assert!(!f_pop.security_dialog_open);
        let iframe_anchor = f_pop
            .scene
            .dom_anchors
            .iter()
            .find(|a| matches!(a.kind, DomAnchorKind::SurfaceIframe { .. }));
        assert_eq!(iframe_anchor.map(|a| a.visible), Some(true));
        assert_eq!(iframe_anchor.map(|a| a.inert), Some(true));
        assert!(
            !f_pop
                .scene
                .hit_regions
                .iter()
                .any(|r| r.action.contains("open_folder"))
        );

        if let Some(bg_hit) = f_pop
            .scene
            .hit_regions
            .iter()
            .find(|r| !r.action.starts_with("health_pop:") && !r.action.starts_with("ring0:"))
            .cloned()
        {
            let outside_intents = app.dispatch_ui_event(UiEvent::PointerDown {
                x: bg_hit.rect.x + 2.0,
                y: bg_hit.rect.y + 2.0,
            });
            assert!(!app.health_popover_open);
            assert!(outside_intents.is_empty());
        } else {
            app.health_popover_open = false;
        }

        app.ingest_server_event(ServerEventEnvelope {
            seq: 2,
            event: ServerEvent::DocPatch {
                session_uid: "s1".to_owned(),
                scope: "plugin_reload".to_owned(),
                plugin_id: "rb.p".to_owned(),
                branch_id: None,
                key: None,
                value: json!({
                    "status": "succeeded",
                    "content_hash": "3333333cccc",
                }),
            },
        });
        app.set_now_ms(2000);
        let f_ok = app.render_frame(1280.0, 800.0, 1.0);
        assert!(f_ok.scene.commands.iter().any(|c| {
            matches!(c, DrawCommand::Text { text, .. } if text == "(v) rb.p reloaded. Now running 3333333.")
        }));

        app.set_now_ms(5500);
        let f_collapsed = app.render_frame(1280.0, 800.0, 1.0);
        assert!(!f_collapsed.scene.commands.iter().any(|c| {
            matches!(c, DrawCommand::Text { text, .. } if text == "(v) rb.p reloaded. Now running 3333333.")
        }));
        assert!((app.last_transcript_viewport_h - (with_strip_h + 32.0)).abs() < 0.5);
    }

    #[test]
    fn failed_prompt_restores_draft_attachments_and_reuses_op_id_until_acked() {
        use vf_harness_proto::events::ServerEvent;
        use vf_harness_proto::tree::SessionAddr;

        let mut app = VfWebApp::new(ThemeMode::Dark, false);
        app.state.set_op_prefix("test-inst");
        app.load_path_snapshot(PathSnapshot {
            addr: SessionAddr {
                session: "s1".to_owned(),
                branch: "main".to_owned(),
            },
            head: Some(1),
            rev: 1,
            view_revision: 1,
            last_seq: 1,
            nodes: Vec::new(),
            run: None,
            approvals: Vec::new(),
            plugins: Vec::new(),
            branches: Vec::new(),
            stage_layout: vf_harness_proto::layout::StageLayoutRef::default(),
            file_rollback_files: Vec::new(),
            usage: None,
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
        let Some(ClientIntent::SendMessage {
            op_id: first_op,
            head_node_id: first_head,
            text,
            attachment_blobs,
            ..
        }) = first_intents.first().cloned()
        else {
            panic!("expected SendMessage intent, got {first_intents:?}");
        };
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

        app.handle_prompt_response(&first_op, false, true, Some("Request failed"));
        let restored = app.composer.draft_for("s1", "main");
        assert_eq!(restored.text, "send with image");
        assert_eq!(restored.attachments.len(), 1);
        assert_eq!(restored.retry_op_id.as_deref(), Some(first_op.as_str()));
        assert_eq!(restored.retry_head_node_id, Some(Some(1)));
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
        let Some(ClientIntent::SendMessage {
            op_id: retry_op,
            head_node_id: retry_head,
            text: retry_text,
            attachment_blobs: retry_blobs,
            ..
        }) = retry_intents.first().cloned()
        else {
            panic!("expected retry SendMessage intent, got {retry_intents:?}");
        };
        assert_eq!(retry_op, first_op);
        assert_eq!(retry_head, Some(1));
        assert_eq!(retry_text, "send with image");
        assert_eq!(retry_blobs.len(), 1);

        app.handle_prompt_response(&retry_op, true, false, None);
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
        let Some(ClientIntent::SendMessage {
            op_id: third_op,
            head_node_id: third_head,
            ..
        }) = third_intents.first().cloned()
        else {
            panic!("expected third SendMessage intent");
        };
        assert_ne!(third_op, first_op);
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
        app.handle_prompt_response(&third_op, false, false, Some("branch head is Some(12)"));
        let after_409 = app.composer.draft_for("s1", "main");
        assert_eq!(after_409.text, "conflict retry");
        assert_eq!(after_409.attachments.len(), 1);
        assert_eq!(after_409.retry_op_id, None);
        assert_eq!(after_409.retry_head_node_id, None);

        let fourth_intents = app.dispatch_ui_event(UiEvent::ComposerKeyDown {
            key: "Enter".to_owned(),
            shift: false,
            key_code: 13,
            is_composing: false,
        });
        let Some(ClientIntent::SendMessage {
            op_id: fourth_op,
            head_node_id: fourth_head,
            attachment_blobs: fourth_blobs,
            ..
        }) = fourth_intents.first().cloned()
        else {
            panic!("expected fourth SendMessage intent");
        };
        assert_ne!(fourth_op, third_op);
        assert_eq!(fourth_head, Some(12));
        assert_eq!(fourth_blobs.len(), 1);
    }

    #[test]
    fn safe_mode_navigation_preserves_session_and_branch_across_triggers() {
        use vf_harness_proto::tree::SessionAddr;

        let mut app = VfWebApp::new(ThemeMode::Dark, false);
        app.load_path_snapshot(PathSnapshot {
            addr: SessionAddr {
                session: "s-keep".to_owned(),
                branch: "feat/ui".to_owned(),
            },
            head: None,
            rev: 1,
            view_revision: 1,
            last_seq: 1,
            nodes: Vec::new(),
            run: None,
            approvals: Vec::new(),
            plugins: Vec::new(),
            branches: Vec::new(),
            stage_layout: vf_harness_proto::layout::StageLayoutRef::default(),
            file_rollback_files: Vec::new(),
            usage: None,
        });

        let frame = app.render_frame(1280.0, 800.0, 1.0);
        let Some(safe_hit) = frame
            .scene
            .hit_regions
            .iter()
            .find(|r| r.action == "ring0:toggle_safe_mode")
            .cloned()
        else {
            panic!("missing ring0:toggle_safe_mode hit region");
        };
        let btn_intents = app.dispatch_ui_event(UiEvent::PointerDown {
            x: safe_hit.rect.x + 2.0,
            y: safe_hit.rect.y + 2.0,
        });
        assert_eq!(
            btn_intents,
            vec![ClientIntent::NavigateUrl {
                url: "/?session=s-keep&branch=feat%2Fui&safe=1".to_owned()
            }]
        );

        app.dispatch_ui_event(UiEvent::ComposerInput {
            text: "/safe".to_owned(),
        });
        let slash_intents = app.dispatch_ui_event(UiEvent::ComposerKeyDown {
            key: "Enter".to_owned(),
            shift: false,
            key_code: 13,
            is_composing: false,
        });
        assert_eq!(
            slash_intents,
            vec![ClientIntent::NavigateUrl {
                url: "/?session=s-keep&branch=feat%2Fui".to_owned()
            }]
        );

        let key_intents = app.dispatch_ui_event(UiEvent::KeyDown {
            mod_primary: true,
            ctrl: false,
            alt: true,
            shift: false,
            key: "s".to_owned(),
            repeat: false,
        });
        assert_eq!(
            key_intents,
            vec![ClientIntent::NavigateUrl {
                url: "/?session=s-keep&branch=feat%2Fui&safe=1".to_owned()
            }]
        );
    }

    #[test]
    fn plugin_trust_tombstone_closes_pending_trust_dialog_and_clears_capsule() {
        use crate::state::{PluginRegistration, PluginTier};
        use vf_harness_proto::events::ServerEvent;
        use vf_harness_proto::ext::Origin;
        use vf_harness_proto::tree::SessionAddr;

        let mut app = VfWebApp::new(ThemeMode::Dark, false);
        let view_json = json!({"id": "bar", "title": "Bar", "spec": {
            "version": 1,
            "slot": { "slot": "topbar_items" },
            "local": {},
            "root": { "kind": "text", "value": "Widget" }
        }});
        app.load_path_snapshot(PathSnapshot {
            addr: SessionAddr {
                session: "s-trust".to_owned(),
                branch: "main".to_owned(),
            },
            head: None,
            rev: 1,
            view_revision: 1,
            last_seq: 1,
            nodes: Vec::new(),
            run: None,
            approvals: Vec::new(),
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
            stage_layout: vf_harness_proto::layout::StageLayoutRef::default(),
            file_rollback_files: Vec::new(),
            usage: None,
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
            approvals: Vec::new(),
            plugins: vec![PluginRegistration {
                plugin_id: "ws.untrusted".to_owned(),
                content_hash: "deadbeef1234".to_owned(),
                origin: Origin::Project,
                tier: PluginTier::C1,
                needs_trust: true,
                ..PluginRegistration::default()
            }],
            branches: Vec::new(),
            stage_layout: vf_harness_proto::layout::StageLayoutRef::default(),
            file_rollback_files: Vec::new(),
            usage: None,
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

    fn key(app: &mut VfWebApp, mod_primary: bool, alt: bool, k: &str) -> Vec<ClientIntent> {
        app.route_key_down(mod_primary, false, alt, false, k.to_owned(), "s2", "main")
            .1
    }

    #[test]
    fn path_snapshot_restores_branches_usage_and_composer_stays_single_across_layouts() {
        let mut app = phase_two_app();
        assert_eq!(app.state.branches.len(), 2);
        assert_eq!(app.state.usage, Some((1200, Some(8000))));
        assert_eq!(
            app.state.branches.get("try-b").map(|b| b.name.as_str()),
            Some("try b")
        );

        let _ = key(&mut app, true, true, "g");
        assert!(app.gallery.is_some());
        let _ = key(&mut app, false, false, "ArrowRight");
        let _ = key(&mut app, false, false, "Enter");
        assert!(app.gallery.is_none());
        assert_eq!(
            app.preview.as_ref().map(|p| p.title.as_str()),
            Some("Split compare")
        );
        let frame = app.render_frame(1600.0, 900.0, 1.0);
        let composers = frame
            .scene
            .dom_anchors
            .iter()
            .filter(|a| matches!(a.kind, DomAnchorKind::ComposerTextarea))
            .count();
        assert_eq!(composers, 1);
        assert!(frame.intents.iter().any(|i| matches!(
            i,
            ClientIntent::FetchCompareSnapshot { branch_id, .. } if branch_id == "try-b"
        )));
        assert!(frame.scene.commands.iter().any(|c| matches!(
            c,
            vf_gpui::scene::DrawCommand::Text { text, .. } if text.starts_with("[=] Previewing Split compare")
        )));

        app.dispatch_ui_event(UiEvent::ComposerComposition { active: true });
        assert!(key(&mut app, true, false, "Enter").is_empty());
        let intents = app.dispatch_ui_event(UiEvent::ComposerComposition { active: false });
        let op = intents.iter().find_map(|i| match i {
            ClientIntent::SetStageLayout { op_id, layout, .. } => {
                assert_eq!(
                    *layout,
                    StageLayoutRef::Builtin {
                        template_id: BuiltinStageLayout::SplitCompare
                    }
                );
                Some(op_id.clone())
            }
            _ => None,
        });
        let op = op.unwrap_or_else(|| panic!("apply was not sent"));
        assert!(app.preview.as_ref().is_some_and(PreviewState::is_saving));
        app.handle_stage_layout_response(&op, false, r#"{"code":"io","message":"disk"}"#);
        assert!(app.preview.as_ref().is_some_and(|p| p.failed));
        let retry = app.dispatch_ui_event(UiEvent::KeyDown {
            mod_primary: true,
            ctrl: false,
            alt: false,
            shift: false,
            key: "Enter".to_owned(),
            repeat: false,
        });
        let op = retry
            .iter()
            .find_map(|i| match i {
                ClientIntent::SetStageLayout { op_id, .. } => Some(op_id.clone()),
                _ => None,
            })
            .unwrap_or_else(|| panic!("retry was not sent"));
        app.handle_stage_layout_response(
            &op,
            true,
            r#"{"source":"builtin","template_id":"split_compare"}"#,
        );
        assert!(app.preview.is_none());
        assert_eq!(
            app.state.stage_layout_saved,
            StageLayoutRef::Builtin {
                template_id: BuiltinStageLayout::SplitCompare
            }
        );

        let reset = key(&mut app, true, true, "0");
        assert!(reset.iter().any(|i| matches!(
            i,
            ClientIntent::SetStageLayout { layout, .. } if *layout == StageLayoutRef::default()
        )));
        assert_eq!(app.state.stage_layout_saved, StageLayoutRef::default());
        assert_eq!(
            app.undo_toast.as_ref().map(|t| t.text.as_str()),
            Some("Stage layout reset to Default.")
        );
    }

    #[test]
    fn workbench_moves_tree_into_the_stage_and_folds_the_inspector_on_a_narrow_stage() {
        let mut app = phase_two_app();
        app.state.stage_layout_saved = StageLayoutRef::Builtin {
            template_id: BuiltinStageLayout::Workbench,
        };
        let _ = app.render_frame(1900.0, 900.0, 1.0);
        assert!(app.panel_tabs_for("sidebar.right").is_empty());
        assert!(
            app.last_stage_solve
                .as_ref()
                .is_some_and(|s| s.folded.is_empty() && s.host(HostSlot::TreeNav).is_some())
        );
        let _ = app.render_frame(1200.0, 900.0, 1.0);
        assert_eq!(
            app.last_stage_solve.as_ref().map(StageSolve::folded_names),
            Some(vec!["inspector".to_owned()])
        );
        assert!(app.transition.is_some());
        app.handle_hit_action("stage:tab", "inspector", &mut Vec::new());
        let frame = app.render_frame(1200.0, 900.0, 1.0);
        assert!(
            !frame
                .scene
                .dom_anchors
                .iter()
                .any(|a| matches!(a.kind, DomAnchorKind::ComposerTextarea))
        );
        assert!(frame.scene.commands.iter().any(|c| matches!(
            c,
            vf_gpui::scene::DrawCommand::Text { text, .. } if text == "Select a tool call to inspect it."
        )));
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
}
