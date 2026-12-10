use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use vf_gpui::boundary::PluginHealthState;
use vf_gpui::input::{
    CursorKind, HostAction, KeyChord, KeyContext, KeyRouteResult, KeyRouter, ReservedAction, hit_test,
};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, SceneBuilder, SceneFrame};
use vf_gpui::text::{CachedTextMeasurer, TextMeasurer, TypeStep, truncate_middle, type_metrics};
use vf_gpui::theme::{ThemeMode, ThemeTokenStore};
use vf_gpui::virtual_list::{VirtualItemMetrics, VirtualListState};
use vf_harness_proto::events::{
    ActionRequest, ActionResponse, ApprovalDecision, RunPhase, ServerEventEnvelope,
};
use vf_harness_proto::expr::{EvalBudget, EvalContext, eval_expr};
use vf_harness_proto::tree::NodeKind;
use vf_harness_proto::view::{Tone, ViewAction};

use crate::composer::{
    AttachmentUploadState, ComposerKeyOutcome, ComposerState, DraftAttachment, render_composer,
};
use crate::dialogs::{
    ElevationRequest, QueuedSecurityDialog, SecurityDialogQueue, TrustApplyState,
    handle_dialog_key, render_security_dialog, trigger_approve_action, trigger_safe_action,
};
use crate::ring0::{render_health_popover, render_reload_strip, render_ring0_bar};
use crate::state::{
    AttachmentBlobRef, ClientIntent, ClientState, PathSnapshot, SandboxDecisionState,
    SandboxUiDetails, SessionSnapshot, ToastMessage, abbreviate_home, grant_allows_elevation,
};
use crate::transcript::{CardFocusItem, render_transcript};
use crate::tree_nav::{TreeNavState, render_tree_nav};
use crate::view_renderer::{ViewButtonAction, ViewRenderEnv, merge_local_defaults, render_view_spec};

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
    pub now_ms: u64,
    pub reduced_motion: bool,
    pub popover_scroll_y: f32,
    pub popover_max_scroll_y: f32,
    pub capsule_hovered: bool,
    pub capsule_pulse_until_ms: Option<u64>,
    pub last_capsule_severity: Option<PluginHealthState>,
    pub live_announcement: Option<String>,
    last_frame: Option<SceneFrame>,
    last_actions: Vec<ViewButtonAction>,
    last_viewport: (f32, f32, f32),
    current_cursor: CursorKind,
    last_transcript_metrics: Vec<VirtualItemMetrics>,
    last_transcript_viewport_h: f32,
}

impl VfWebApp {
    pub fn new(mode: ThemeMode, safe_mode: bool) -> Self {
        Self {
            theme: ThemeTokenStore::from_embedded(),
            mode,
            state: ClientState::new(safe_mode),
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
            now_ms: 0,
            reduced_motion: false,
            popover_scroll_y: 0.0,
            popover_max_scroll_y: 0.0,
            capsule_hovered: false,
            capsule_pulse_until_ms: None,
            last_capsule_severity: None,
            live_announcement: None,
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
        if !snap.models.is_empty() {
            self.composer.available_models = snap.models.clone();
            if let Some(first) = snap.models.first() {
                self.composer.selected_model = first.clone();
            }
        }
        self.state.load_snapshot(snap);
        self.tree_nav.selected_node_id = self.state.active_branch().and_then(|b| b.head_node_id);
        self.dialogs = SecurityDialogQueue::new();
        self.state
            .prompted_trust_keys
            .retain(|key| self.state.trusted_hashes.contains(key));
        self.last_capsule_severity = self.state.boundary.highest_state();
        self.capsule_pulse_until_ms = None;
        self.enqueue_pending_trust_if_idle();
    }

    pub fn load_path_snapshot(&mut self, snap: PathSnapshot) {
        self.state.load_path_snapshot(snap);
        self.tree_nav.selected_node_id = self.state.active_branch().and_then(|b| b.head_node_id);
        self.dialogs = SecurityDialogQueue::new();
        self.state
            .prompted_trust_keys
            .retain(|key| self.state.trusted_hashes.contains(key));
        self.last_capsule_severity = self.state.boundary.highest_state();
        self.capsule_pulse_until_ms = None;
        self.enqueue_pending_trust_if_idle();
    }

    pub fn ingest_server_event(&mut self, env: ServerEventEnvelope) {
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
        self.state.apply_server_event(env);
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
            self.enqueue_pending_trust_if_idle();
        }
        self.sync_health_cues();
    }

    fn enqueue_pending_trust_if_idle(&mut self) {
        let sid = self
            .state
            .session
            .as_ref()
            .map_or("", |s| s.uid.as_str());
        let bid = self.state.active_branch_id().unwrap_or("main");
        let draft = self.composer.draft_for(sid, bid);
        let composer_busy = self.composer.focused && !draft.text.trim().is_empty();
        let run_active = self
            .state
            .active_runs
            .values()
            .any(|r| r.phase == RunPhase::Running);
        if !composer_busy && !run_active {
            let pending: Vec<_> = self.state.pending_trust_requests.values().cloned().collect();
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
        self.composer.fail_pending_send(op_id, retry_same_op);
        let err_text = message
            .map(str::trim)
            .filter(|m| !m.is_empty())
            .unwrap_or("Request failed")
            .to_owned();
        self.state.toast = Some(ToastMessage {
            text: err_text,
            tone: Tone::Danger,
        });
    }

    fn set_focused_node(&mut self, node_id: Option<i64>) {
        if self.focused_node_id != node_id {
            self.focused_node_id = node_id;
            self.card_focus_item = None;
            self.focused_card_at_ms = node_id
                .filter(|id| self.state.execs.contains_key(id))
                .map(|id| (id, self.now_ms));
        }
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
                        format!("{} isolated after {} failures", rec.plugin_id, rec.strikes.max(3))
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

    /// Renders a full frame at `(viewport_w, viewport_h, dpr)` and retains hit regions.
    pub fn render_frame(&mut self, viewport_w: f32, viewport_h: f32, dpr: f32) -> RenderedAppFrame {
        let vw = viewport_w.max(320.0);
        let vh = viewport_h.max(240.0);
        self.last_viewport = (vw, vh, dpr);

        let geom = self.theme.geometry().clone();
        let u = geom.space_unit;
        let bar_h = geom.ring0_bar_height;
        let status_h = 24.0;
        let bottom_h = if self.panels.panel_bottom {
            geom.panel_bottom_height.clamp(120.0, (0.6 * (vh - bar_h)).max(120.0))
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

        let left_docked = self.panels.sidebar_left && vw >= 860.0;
        let right_docked = self.panels.sidebar_right && vw >= 1180.0;
        let security_dialog_open = self.dialogs.is_open() || self.approval_dialog_open;
        let popover_open = self.health_popover_open && !security_dialog_open;
        let popover_inert = !security_dialog_open
            && (popover_open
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

        scene.fill_rect(
            Rect::new(0.0, 0.0, vw, vh),
            self.theme.color(self.mode, "background"),
            0.0,
        );

        if left_docked {
            self.render_sidebar_left(
                Rect::new(0.0, body_y, left_w, body_h),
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
            self.render_sidebar_right(
                right_rect,
                security_dialog_open,
                popover_inert,
                &mut actions,
                &mut scene,
            );
        }

        if bottom_h > 0.0 {
            let panel_rect = Rect::new(0.0, body_y + body_h, vw, bottom_h);
            self.render_bottom_panel(
                panel_rect,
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
            self.render_sidebar_left(
                Rect::new(0.0, bar_h, geom.sidebar_left_width.min(vw * 0.8), vh - bar_h),
                security_dialog_open,
                popover_inert,
                &mut actions,
                &mut scene,
            );
        } else if !right_docked && self.panels.drawer_right_open {
            let dw = geom.sidebar_right_width.min(vw * 0.85);
            scene.fill_rect(
                Rect::new(0.0, bar_h, vw, vh - bar_h),
                self.theme.color(self.mode, "overlay"),
                0.0,
            );
            self.render_sidebar_right(
                Rect::new(vw - dw, bar_h, dw, vh - bar_h),
                security_dialog_open,
                popover_inert,
                &mut actions,
                &mut scene,
            );
        }

        if let Some(toast) = &self.state.toast {
            let xs = type_metrics(geom.text_base, TypeStep::Xs);
            let tw = (self.measurer.measure_width(&toast.text, xs.size, false) + 6.0 * u).min(vw - 32.0);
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
        let rec_w = self.measurer.measure_width("Recovery", ring0_tm.size, false) + 3.0 * u;
        let safe_lbl = if self.state.safe_mode {
            "SAFE MODE [on]"
        } else {
            "Safe mode [off]"
        };
        let safe_w = self.measurer.measure_width(safe_lbl, ring0_tm.size, false) + 3.0 * u;
        let capsule_right_x = vw - 2.0 * u - rec_w - 2.0 * u - safe_w - 3.0 * u;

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

        if self.dialogs.is_open() {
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

        let frame = scene.finish();
        self.last_frame = Some(frame.clone());
        self.last_actions = actions;

        let session_uid = self
            .state
            .session
            .as_ref()
            .map_or("", |s| s.uid.as_str());
        let branch_id = self.state.active_branch_id().unwrap_or("main");
        let draft = self.composer.draft_for(session_uid, branch_id);
        let base_tm = type_metrics(geom.text_base, TypeStep::Base);
        let title = self
            .state
            .session
            .as_ref()
            .map_or_else(|| "VF Harness".to_owned(), |s| s.title.clone());
        let next_timer_ms = self.compute_next_timer_ms();

        RenderedAppFrame {
            scene: frame,
            composer_text: draft.text,
            composer_placeholder: "Ask, or type / for commands".to_owned(),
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
        }
    }

    fn compute_next_timer_ms(&self) -> Option<u64> {
        let mut next = self.dialogs.next_timer_ms(self.now_ms, self.reduced_motion);
        if let Some((_, _, shown_at)) = self.state.reload_success {
            let exp = shown_at.saturating_add(3000);
            if self.now_ms < exp {
                let d = exp.saturating_sub(self.now_ms);
                next = Some(next.map_or(d, |c| c.min(d)));
            }
        }
        if let Some(until) = self.capsule_pulse_until_ms
            && self.now_ms < until
            && !self.reduced_motion
        {
            let d = until.saturating_sub(self.now_ms).min(50);
            next = Some(next.map_or(d, |c| c.min(d)));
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
        let branch_id = self
            .state
            .active_branch_id()
            .unwrap_or("main")
            .to_owned();

        match event {
            UiEvent::PointerMove { x, y } => {
                let hit = self
                    .last_frame
                    .as_ref()
                    .and_then(|frame| hit_test(&frame.hit_regions, x, y));
                let cursor = hit.map_or(CursorKind::Default, |r| r.cursor);
                self.capsule_hovered = hit.is_some_and(|r| r.id == "ring0:health_capsule");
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
                    self.health_popover_open = false;
                    self.state.popover_overflow_plugin = None;
                }
            }
            UiEvent::Wheel { x: _, y: _, delta_y } => {
                if let Some(active) = self.dialogs.active.as_mut() {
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
            }
            UiEvent::ComposerComposition { active } => {
                self.composer.is_composing = active;
            }
            UiEvent::ComposerKeyDown {
                key,
                shift,
                key_code,
                is_composing,
            } => {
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
                        if let Some(intent) = self.submit_composer(&session_uid, &branch_id) {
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
                        Some(p) if shift => p.checked_sub(1).unwrap_or(items.len().saturating_sub(1)),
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
                        if let Some(ov) = self.state.execs.get(&cid)
                            && ov.needs_approval
                            && let Some(approval) = ov.pending_approval.clone()
                        {
                            intents.push(ClientIntent::ResolveApproval {
                                approval,
                                decision: ApprovalDecision::Deny,
                            });
                            return (true, intents);
                        }
                    }
                    Some(CardFocusItem::AllowOnce) => {
                        if self.card_focused_for_500ms(cid)
                            && let Some(ov) = self.state.execs.get(&cid)
                            && ov.needs_approval
                            && let Some(approval) = ov.pending_approval.clone()
                        {
                            intents.push(ClientIntent::ResolveApproval {
                                approval,
                                decision: ApprovalDecision::Allow,
                            });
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
                if ov.needs_approval
                    && let Some(approval) = ov.pending_approval.clone()
                {
                    intents.push(ClientIntent::ResolveApproval {
                        approval,
                        decision: ApprovalDecision::Allow,
                    });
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
                self.panels.sidebar_right = !self.panels.sidebar_right;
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
            KeyRouteResult::Plugin(_) => true,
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
            let awaiting = ov.needs_approval && ov.pending_approval.is_some();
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
        let next_id = match self.focused_node_id.and_then(|cur| user_ids.iter().position(|&id| id == cur)) {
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

    fn handle_hit_action(
        &mut self,
        action: &str,
        payload: &str,
        intents: &mut Vec<ClientIntent>,
    ) {
        let session_uid = self
            .state
            .session
            .as_ref()
            .map(|s| s.uid.clone())
            .unwrap_or_default();
        let branch_id = self
            .state
            .active_branch_id()
            .unwrap_or("main")
            .to_owned();

        if self.dialogs.is_open()
            && !action.starts_with("dialog:")
            && !action.starts_with("ring0:")
        {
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
                    && let Some(SandboxUiDetails::PolicyDenied { policy, denials, .. }) =
                        &ov.sandbox_details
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
                        cur_idx.checked_sub(1).unwrap_or_else(|| siblings.len().saturating_sub(1))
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
                        if let Some(intent) = self.state.move_active_head(nid) {
                            intents.push(intent);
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
                if let Ok(cid) = payload.parse::<i64>() {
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
                if let Ok(cid) = payload.parse::<i64>() {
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
                if let Ok(cid) = payload.parse::<i64>() {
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
                if let Ok(cid) = payload.parse::<i64>()
                    && let Some(ov) = self.state.execs.get(&cid)
                    && ov.needs_approval
                    && let Some(approval) = ov.pending_approval.clone()
                {
                    intents.push(ClientIntent::ResolveApproval {
                        approval,
                        decision: if action == "exec:approve" {
                            ApprovalDecision::Allow
                        } else {
                            ApprovalDecision::Deny
                        },
                    });
                }
            }
            "composer:send" => {
                if let Some(intent) = self.submit_composer(&session_uid, &branch_id) {
                    intents.push(intent);
                }
            }
            "composer:stop" => {
                if let Some(intent) = self.stop_active_run(&session_uid, &branch_id) {
                    intents.push(intent);
                }
            }
            "composer:run_slash" => {
                self.execute_slash_command(payload, &session_uid, &branch_id, intents);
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
                if !self.state.popover_expanded_details.insert(payload.to_owned()) {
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
            "ring0:disable_plugin" => {
                self.state.boundary.set_disabled(payload, true);
                self.state.popover_overflow_plugin = None;
                intents.push(ClientIntent::TogglePluginDisabled {
                    plugin_id: payload.to_owned(),
                    disabled: true,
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
                    let text = if let Some(rep) = &rec.reload_report {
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
                if let Some(path) = self
                    .state
                    .boundary
                    .records()
                    .into_iter()
                    .find(|r| r.plugin_id == payload)
                    .and_then(|r| r.plugin_path.clone())
                    .or_else(|| {
                        self.state
                            .plugin_registrations
                            .get(payload)
                            .and_then(|r| r.plugin_path.clone().or_else(|| r.manifest_path.clone()))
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

    fn submit_composer(&mut self, session_uid: &str, branch_id: &str) -> Option<ClientIntent> {
        let offline = matches!(
            self.state.connection,
            crate::state::ConnectionStatus::Reconnecting { .. }
                | crate::state::ConnectionStatus::LoadError { .. }
        );
        if !self.composer.can_send(session_uid, branch_id, offline) {
            return None;
        }
        let draft = self.composer.draft_for(session_uid, branch_id);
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
        if run.phase != RunPhase::Running {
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
        if self.last_viewport.0 < 1180.0 {
            self.panels.drawer_right_open = true;
        } else {
            self.panels.sidebar_right = true;
        }
    }

    fn render_sidebar_left(
        &mut self,
        bounds: Rect,
        security_dialog_open: bool,
        popover_inert: bool,
        actions: &mut Vec<ViewButtonAction>,
        scene: &mut SceneBuilder,
    ) {
        let geom = self.theme.geometry();
        let u = geom.space_unit;
        let sm = type_metrics(geom.text_base, TypeStep::Sm);
        let xs = type_metrics(geom.text_base, TypeStep::Xs);

        scene.fill_rect(bounds, self.theme.color(self.mode, "sidebar"), 0.0);
        scene.line(
            bounds.x + bounds.w - 1.0,
            bounds.y,
            bounds.x + bounds.w - 1.0,
            bounds.y + bounds.h,
            self.theme.color(self.mode, "sidebar-border"),
            1.0,
        );
        scene.text(
            bounds.x + 3.0 * u,
            bounds.y + 10.0,
            "Sessions",
            self.theme.color(self.mode, "sidebar-foreground"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Semibold,
            false,
            Some((bounds.w - 6.0 * u).max(0.0)),
        );
        if let Some(s) = &self.state.session {
            let row = Rect::new(bounds.x + 2.0 * u, bounds.y + 34.0, (bounds.w - 4.0 * u).max(0.0), 28.0);
            scene.fill_rect(row, self.theme.color(self.mode, "sidebar-accent"), geom.radius_sm());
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
            bounds.y + 76.0,
            "Branches",
            self.theme.color(self.mode, "muted-foreground"),
            xs.size,
            xs.line_height,
            false,
            FontWeight::Medium,
            false,
            Some((bounds.w - 6.0 * u).max(0.0)),
        );
        let mut by = bounds.y + 98.0;
        let active_id = self.state.active_branch_id().unwrap_or("");
        for (bid, b) in &self.state.branches {
            let row = Rect::new(bounds.x + 2.0 * u, by, (bounds.w - 4.0 * u).max(0.0), 24.0);
            let is_active = bid == active_id;
            if is_active {
                scene.fill_rect(row, self.theme.color(self.mode, "sidebar-accent"), geom.radius_sm());
            }
            scene.text(
                row.x + 2.0 * u,
                row.y + 3.0,
                format!("[b] {}", truncate_middle(&b.name, 22)),
                self.theme.color(
                    self.mode,
                    if is_active { "sidebar-accent-foreground" } else { "sidebar-foreground" },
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

        self.render_plugin_slot(
            "sidebar.left",
            Rect::new(
                bounds.x + 2.0 * u,
                by + 12.0,
                (bounds.w - 4.0 * u).max(0.0),
                (bounds.y + bounds.h - by - 16.0).max(0.0),
            ),
            security_dialog_open,
            popover_inert,
            actions,
            scene,
        );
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
        let topbar = Rect::new(bounds.x, bounds.y, bounds.w, topbar_h);
        scene.line(
            topbar.x,
            topbar.y + topbar_h - 1.0,
            topbar.x + topbar.w,
            topbar.y + topbar_h - 1.0,
            self.theme.color(self.mode, "border"),
            1.0,
        );
        let active_name = self
            .state
            .active_branch()
            .map_or("main", |b| b.name.as_str());
        scene.text(
            topbar.x + 4.0 * u,
            topbar.y + 7.0,
            format!("Branch: {active_name}"),
            self.theme.color(self.mode, "muted-foreground"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(220.0),
        );

        self.render_plugin_slot(
            "topbar.items",
            Rect::new(topbar.x + 240.0, topbar.y + 4.0, (topbar.w - 248.0).max(0.0), 24.0),
            security_dialog_open,
            popover_inert,
            actions,
            scene,
        );

        let reload_strip_h = render_reload_strip(
            &self.state,
            Rect::new(bounds.x, bounds.y + topbar_h, bounds.w, 160.0),
            self.now_ms,
            &self.theme,
            self.mode,
            &self.measurer,
            scene,
        );

        let session_uid = self
            .state
            .session
            .as_ref()
            .map_or("", |s| s.uid.as_str());
        let branch_id = self.state.active_branch_id().unwrap_or("main");
        let col_w = (bounds.w - 8.0 * u).clamp(240.0, 860.0);
        let col_x = bounds.x + ((bounds.w - col_w) * 0.5).max(0.0);

        let dock_entries_count = if self.state.safe_mode {
            0
        } else {
            self.state
                .plugin_views
                .get("composer.dock")
                .map_or(0, |v| v.len().min(3))
        };
        let dock_h = if dock_entries_count > 0 {
            (dock_entries_count as f32) * 32.0
        } else {
            0.0
        };

        let comp_h = self.composer.total_height(
            session_uid,
            branch_id,
            bounds.h,
            col_w - 6.0 * u,
            &self.measurer,
            geom.text_base,
        );
        let bottom_margin = 3.0 * u;
        let top_content_y = bounds.y + topbar_h + reload_strip_h;
        let comp_y = (bounds.y + bounds.h - bottom_margin - comp_h).max(top_content_y + 40.0);
        let transcript_h = (comp_y - dock_h - top_content_y - u).max(40.0);

        let transcript_rect = Rect::new(bounds.x, top_content_y, bounds.w, transcript_h);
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
        self.last_transcript_metrics = metrics;
        self.last_transcript_viewport_h = list_h;

        if dock_h > 0.0 {
            self.render_plugin_slot(
                "composer.dock",
                Rect::new(col_x, comp_y - dock_h - u, col_w, dock_h),
                security_dialog_open,
                popover_inert,
                actions,
                scene,
            );
        }

        let offline = matches!(
            self.state.connection,
            crate::state::ConnectionStatus::Reconnecting { .. }
                | crate::state::ConnectionStatus::LoadError { .. }
        );
        let comp_rect = Rect::new(col_x, comp_y, col_w, comp_h);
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

    fn render_sidebar_right(
        &mut self,
        bounds: Rect,
        security_dialog_open: bool,
        popover_inert: bool,
        actions: &mut Vec<ViewButtonAction>,
        scene: &mut SceneBuilder,
    ) {
        let has_plugin = !self.state.safe_mode
            && self
                .state
                .plugin_views
                .get("sidebar.right")
                .is_some_and(|v| !v.is_empty());
        if !has_plugin {
            render_tree_nav(
                &self.state,
                &self.tree_nav,
                bounds,
                &self.theme,
                self.mode,
                &self.measurer,
                scene,
            );
            return;
        }
        let tree_h = (bounds.h * 0.45)
            .max(120.0)
            .min((bounds.h - 200.0).max(0.0));
        render_tree_nav(
            &self.state,
            &self.tree_nav,
            Rect::new(bounds.x, bounds.y, bounds.w, tree_h),
            &self.theme,
            self.mode,
            &self.measurer,
            scene,
        );
        let slot_box = Rect::new(
            bounds.x,
            bounds.y + tree_h,
            bounds.w,
            (bounds.h - tree_h).max(0.0),
        );
        scene.fill_rect(slot_box, self.theme.color(self.mode, "sidebar"), 0.0);
        scene.line(
            slot_box.x,
            slot_box.y,
            slot_box.x,
            slot_box.y + slot_box.h,
            self.theme.color(self.mode, "sidebar-border"),
            1.0,
        );
        scene.line(
            slot_box.x,
            slot_box.y,
            slot_box.x + slot_box.w,
            slot_box.y,
            self.theme.color(self.mode, "sidebar-border"),
            1.0,
        );
        self.render_plugin_slot(
            "sidebar.right",
            slot_box.inset(8.0, 8.0),
            security_dialog_open,
            popover_inert,
            actions,
            scene,
        );
    }

    fn render_bottom_panel(
        &mut self,
        bounds: Rect,
        security_dialog_open: bool,
        popover_inert: bool,
        actions: &mut Vec<ViewButtonAction>,
        scene: &mut SceneBuilder,
    ) {
        scene.fill_rect(bounds, self.theme.color(self.mode, "card"), 0.0);
        scene.line(
            bounds.x,
            bounds.y,
            bounds.x + bounds.w,
            bounds.y,
            self.theme.color(self.mode, "border"),
            1.0,
        );
        self.render_plugin_slot(
            "panel.bottom",
            bounds.inset(8.0, 8.0),
            security_dialog_open,
            popover_inert,
            actions,
            scene,
        );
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
            Rect::new(bounds.x + 290.0, bounds.y + 2.0, (bounds.w - 300.0).max(0.0), 20.0),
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
        let u = self.theme.geometry().space_unit;
        let xs = type_metrics(self.theme.geometry().text_base, TypeStep::Xs);
        let mut y = bounds.y;
        for (idx, reg) in entries.iter().enumerate() {
            if self.state.boundary.is_blocked(&reg.plugin_id, &reg.content_hash) {
                continue;
            }
            let inst = format!("slot:{slot_key}:{idx}");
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
                    .record_slot_failure(&reg.plugin_id, &reg.content_hash, diag.clone());
                let strip = Rect::new(bounds.x, y, bounds.w, 24.0_f32.min(slot_rect.h));
                scene.fill_rect(strip, self.theme.color(self.mode, "card"), 0.0);
                scene.fill_rect(
                    Rect::new(strip.x, strip.y, 2.0, strip.h),
                    self.theme.color(self.mode, "status-warning"),
                    0.0,
                );
                scene.text(
                    strip.x + 2.0 * u,
                    strip.y + 4.0,
                    format!("! {} slot failed ({})", reg.plugin_id, diag.code),
                    self.theme.color(self.mode, "status-warning"),
                    xs.size,
                    xs.line_height,
                    false,
                    FontWeight::Medium,
                    false,
                    Some((strip.w - 4.0 * u).max(0.0)),
                );
            }
            y += 32.0;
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

#[cfg(test)]
mod tests {
    use super::*;
    use vf_gpui::anchor::DomAnchorKind;
    use vf_harness_proto::tree::{Branch, Node, SessionMeta};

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
                views: vec![top_btn],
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
                views: vec![broken_dock],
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
            .find(|r| r.action == "exec:approve" && r.payload == "10")
            .cloned()
        else {
            panic!("missing exec:approve hit region");
        };
        let Some(deny_region) = frame
            .scene
            .hit_regions
            .iter()
            .find(|r| r.action == "exec:deny" && r.payload == "10")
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
        use vf_harness_proto::events::{ApprovalDecision, ApprovalId, ServerEvent, ServerEventEnvelope};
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
            .find(|r| r.action == "exec:approve" && r.payload == "10")
            .cloned()
        else {
            panic!("missing Allow once hit region in Raw mode");
        };
        let Some(deny) = frame_raw
            .scene
            .hit_regions
            .iter()
            .find(|r| r.action == "exec:deny" && r.payload == "10")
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
        assert!(early_key.is_empty(), "500ms focus guard must block early Mod+Enter");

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
                    content_hash: "1111222233334444555566667777888899990000aaaabbbbccccddddeeeeffff".to_owned(),
                    origin: Origin::UserGlobal,
                    disabled: false,
                    views: vec![surface_spec.clone()],
                    ..PluginRegistration::default()
                },
                PluginRegistration {
                    plugin_id: "ws.alpha".to_owned(),
                    content_hash: "aaaabbbbccccddddeeeeffff0000111122223333444455556666777788889999".to_owned(),
                    origin: Origin::Project,
                    tier: PluginTier::C1,
                    capabilities: vec!["L1".to_owned(), "L2".to_owned()],
                    permissions: perms.clone(),
                    needs_trust: true,
                    ..PluginRegistration::default()
                },
                PluginRegistration {
                    plugin_id: "ws.beta".to_owned(),
                    content_hash: "ffff0000111122223333444455556666777788889999aaaabbbbccccddddeeee".to_owned(),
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
        app.load_snapshot(make_snap());
        assert!(!app.dialogs.is_open());
        assert_eq!(app.state.boundary.highest_state(), Some(PluginHealthState::NeedsTrust));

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
        assert!(f_applying.scene.commands.iter().any(|c| {
            matches!(c, DrawCommand::Text { text, .. } if text == "Trusting")
        }));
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
        assert!(f_err.scene.commands.iter().any(|c| {
            matches!(c, DrawCommand::Text { text, .. } if text == "Retry")
        }));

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
        assert!(f_reapply.scene.commands.iter().any(|c| {
            matches!(c, DrawCommand::Text { text, .. } if text == "Trusting")
        }));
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
        assert!(texts_second.iter().any(|t| t == "Plugin changed. Trust the new version?"));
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
                views: vec![card_btn],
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
        assert!(texts.iter().any(|t| t == "The sandbox refused 1 operation."));
        assert!(texts.iter().any(|t| t == "write"));
        assert!(texts.iter().any(|t| t == "protected"));
        assert!(texts.iter().any(|t| t == "The sandbox could not start, so the command did not run."));
        assert_eq!(
            texts.iter().filter(|t| *t == "PluginCustomAction").count(),
            3
        );
        assert!(f
            .scene
            .hit_regions
            .iter()
            .any(|r| r.action == "sandbox:open_elevation" && r.payload == "1"));
        assert!(f
            .scene
            .hit_regions
            .iter()
            .any(|r| r.action == "sandbox:open_elevation" && r.payload == "2"));
        assert!(!f
            .scene
            .hit_regions
            .iter()
            .any(|r| r.action == "sandbox:open_elevation" && r.payload == "3"));
        assert!(!f
            .scene
            .hit_regions
            .iter()
            .any(|r| r.action == "sandbox:open_elevation" && r.payload == "4"));
        assert!(f
            .scene
            .hit_regions
            .iter()
            .any(|r| r.id == "sandbox:retry:4" && r.action == "parallel:run_here" && r.payload == "4"));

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
        assert!(f_diag.scene.commands.iter().any(|c| {
            matches!(c, DrawCommand::Text { text, .. } if text.contains("policy:"))
        }));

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
        assert!(click_intents.is_empty(), "Allow once... must only open confirmation modal");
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
        assert!(still_arming.is_empty(), "protected read must arm for 1500 ms");

        app.set_now_ms(2600);
        let unchecked = app.dispatch_ui_event(UiEvent::KeyDown {
            mod_primary: true,
            ctrl: false,
            alt: false,
            shift: false,
            key: "Enter".to_owned(),
            repeat: false,
        });
        assert!(unchecked.is_empty(), "protected read requires confirmation checkbox");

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
    fn phase1_spec_c_ring0_capsule_popover_and_reload_strip() {
        use crate::state::PluginRegistration;
        use vf_gpui::anchor::DomAnchorKind;
        use vf_gpui::boundary::{PluginHealthState, ReloadReport, ReloadStageStatus, ReloadStageStep};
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
                    views: vec![surface_spec],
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
        assert_eq!(app.state.boundary.highest_state(), Some(PluginHealthState::RolledBack));
        assert!(texts.iter().any(|t| t == "(!) 1 rolled back"));
        assert!(texts.iter().any(|t| t == "! rb.p reload failed"));
        assert!(texts.iter().any(|t| t == " at stage 2 of 4 (Handshake). Still running 2222222."));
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
        assert!(f_details.scene.commands.iter().any(|c| {
            matches!(c, DrawCommand::Text { text, .. } if text.contains("Validate"))
        }));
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
        assert!(!f_pop
            .scene
            .hit_regions
            .iter()
            .any(|r| r.action.contains("open_folder")));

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
            last_seq: 1,
            nodes: Vec::new(),
            run: None,
            approvals: Vec::new(),
            plugins: Vec::new(),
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
            last_seq: 1,
            nodes: Vec::new(),
            run: None,
            approvals: Vec::new(),
            plugins: Vec::new(),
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
        let view_json = json!({
            "version": 1,
            "slot": { "slot": "topbar_items" },
            "local": {},
            "root": { "kind": "text", "value": "Widget" }
        });
        app.load_path_snapshot(PathSnapshot {
            addr: SessionAddr {
                session: "s-trust".to_owned(),
                branch: "main".to_owned(),
            },
            head: None,
            rev: 1,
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
        };

        let mut app = VfWebApp::new(ThemeMode::Dark, false);
        app.load_path_snapshot(make_snap("main"));
        assert!(app.dialogs.is_open());

        app.load_path_snapshot(make_snap("alt"));
        assert!(app.dialogs.is_open());
    }
}
